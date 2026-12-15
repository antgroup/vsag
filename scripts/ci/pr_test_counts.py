#!/usr/bin/env python3
"""Collect and validate real PR CI test-case counts (PASS / SKIP / TOTAL)."""

import argparse
import json
import pathlib
import re
import sys
import xml.etree.ElementTree as ET

SCHEMA_VERSION = 1
MAX_FAILED_CASES = 20
MAX_CASE_NAME_LEN = 160
SHA_RE = re.compile(r"^[0-9a-f]{40}$")

CATCH2_ALL_PASSED_RE = re.compile(
    r"All tests passed \(\d+ assertions? in (\d+) test cases?\)"
)
CATCH2_NO_TESTS_RE = re.compile(r"^No tests ran\s*$", re.MULTILINE)
CATCH2_SUMMARY_RE = re.compile(r"^test cases:\s*(\d+)\s*\|(.+)$", re.MULTILINE)
CATCH2_COUNT_ITEM_RE = re.compile(r"(\d+)\s+(passed|failed as expected|failed|skipped)\b")
CATCH2_DIAG_HEADER_RE = re.compile(
    r"^-{40,}\n([^\n]+)\n(?:(?!-{40,}$)[^\n]+\n)*-{40,}\n[^\n]+:\d+\n\.{40,}",
    re.MULTILINE,
)
CATCH2_BLOCK_END_RE = re.compile(
    r"^(?:={40,}|test cases:|All tests passed|No tests ran)",
    re.MULTILINE,
)
CATCH2_BLOCK_FAILURE_RE = re.compile(
    r"(?:^[^\n]*:\d+:\s+FAILED:\s*$"
    r"|^FAILED:\s*$"
    r"|^FATAL ERROR:"
    r"|due to a fatal error condition"
    r"|due to unexpected exception)",
    re.MULTILINE,
)

UNITTEST_RAN_RE = re.compile(r"^Ran (\d+) tests? in [0-9.]+s\s*$", re.MULTILINE)
UNITTEST_STATUS_RE = re.compile(
    r"^(OK|FAILED|NO TESTS RAN)(?:\s*\(([^)]*)\))?\s*$",
    re.MULTILINE,
)
UNITTEST_FAIL_CASE_RE = re.compile(r"^(?:FAIL|ERROR):\s+([^\n]+)$", re.MULTILINE)
UNITTEST_FAIL_BASE_RE = re.compile(r"^(?:FAIL|ERROR):\s+(\S+(?:\s+\([^)\n]*\))?)", re.MULTILINE)
UNITTEST_FIXTURE_ERROR_RE = re.compile(
    r"^(?:FAIL|ERROR):\s+(?:(?:setUp|tearDown)(?:Class|Module)\s+\([^)\n]+\)|[^\n]+\(unittest\.loader\._FailedTest(?:\.[^)\n]+)?\))\s*$",
    re.MULTILINE,
)
UNITTEST_V1_TOKENS_RE = re.compile(r"^[.sFExu]+$")
UNITTEST_V2_LINE_RE = re.compile(
    r"^.+?\s+\.\.\.\s+(ok|skipped(?:\s+.*)?|FAIL|ERROR|expected failure|unexpected success)\s*$"
)
UNITTEST_V2_BARE_SKIP_RE = re.compile(r"^skipped(?:\s+.*)?$")
UNITTEST_EXIT_RE = re.compile(r"^__VSAG_UNITTEST_EXIT__=(\d+)\s*$")
CATCH2_FATAL_RE = re.compile(r"due to a fatal error condition|FATAL ERROR:", re.IGNORECASE)

NODE_TESTS_RE = re.compile(r"^\s*[ℹ#]\s*tests\s+(\d+)\s*$", re.MULTILINE)
NODE_PASS_RE = re.compile(r"^\s*[ℹ#]\s*pass\s+(\d+)\s*$", re.MULTILINE)
NODE_FAIL_RE = re.compile(r"^\s*[ℹ#]\s*fail\s+(\d+)\s*$", re.MULTILINE)
NODE_CANCELLED_RE = re.compile(r"^\s*[ℹ#]\s*cancelled\s+(\d+)\s*$", re.MULTILINE)
NODE_SKIPPED_RE = re.compile(r"^\s*[ℹ#]\s*skipped\s+(\d+)\s*$", re.MULTILINE)
NODE_TODO_RE = re.compile(r"^\s*[ℹ#]\s*todo\s+(\d+)\s*$", re.MULTILINE)
NODE_SPEC_FAIL_CASE_RE = re.compile(
    r"^\s*✖\s+(?!failing tests:\s*$)(.+?)(?:\s+\([0-9.]+(?:ms|s)\))?\s*$",
    re.MULTILINE,
)
NODE_TAP_FAIL_CASE_RE = re.compile(r"^\s*not ok\s+\d+\s+-\s+([^\n]+?)\s*$", re.MULTILINE)
NODE_TAP_DIRECTIVE_RE = re.compile(r"\s+#\s+(?:TODO|SKIP)(?:\s|$)", re.IGNORECASE)

CTEST_ENTRY_RE = re.compile(r"^(\d+)/(\d+)\s+Testing:\s*(.+?)\s*$", re.MULTILINE)
CTEST_OUTPUT_START_RE = re.compile(r"^Output:\n-{10,}\n", re.MULTILINE)
CTEST_VERDICT_RE = re.compile(
    r"^(Test Passed\.|Test Failed\.|Test Skipped\.|Test Not Run\.)$",
    re.MULTILINE,
)


def _clean_case_names(names):
    cleaned = []
    seen = set()
    for raw in names:
        text = " ".join(str(raw).split()).strip()
        if not text:
            continue
        if len(text) > MAX_CASE_NAME_LEN:
            text = text[: MAX_CASE_NAME_LEN - 3] + "..."
        if text not in seen:
            seen.add(text)
            cleaned.append(text)
            if len(cleaned) >= MAX_FAILED_CASES:
                break
    return cleaned


def _validate_identity(head_sha, run_id, run_attempt):
    if not SHA_RE.match(head_sha or ""):
        raise ValueError(f"Invalid 40-char lowercase head_sha: {head_sha!r}")
    if not str(run_id or "").isdigit() or int(run_id) <= 0:
        raise ValueError(f"Invalid positive run_id: {run_id!r}")
    if not str(run_attempt or "").isdigit() or int(run_attempt) <= 0:
        raise ValueError(f"Invalid positive run_attempt: {run_attempt!r}")


def build_suite_report(
    *,
    head_sha,
    run_id,
    run_attempt,
    suite,
    job,
    route,
    status,
    counts_available,
    passed=None,
    skipped=None,
    failed=None,
    total=None,
    failed_cases=None,
    note="",
):
    _validate_identity(head_sha, run_id, run_attempt)
    if counts_available:
        vals = (passed, skipped, failed, total)
        if any(type(v) is not int or v < 0 for v in vals) or (passed + skipped + failed != total):
            counts_available = False
            passed = skipped = failed = total = None
            note = note or "Parsed counts failed consistency check."
    else:
        passed = skipped = failed = total = None
    return {
        "schema_version": SCHEMA_VERSION,
        "kind": "suite",
        "head_sha": head_sha,
        "run_id": str(run_id),
        "run_attempt": str(run_attempt),
        "suite": str(suite),
        "job": str(job),
        "route": str(route),
        "status": str(status),
        "counts_available": bool(counts_available),
        "passed": passed,
        "skipped": skipped,
        "failed": failed,
        "total": total,
        "failed_cases": _clean_case_names(failed_cases or []),
        "note": str(note or "")[:300],
    }


def write_json(path, payload):
    target = pathlib.Path(path)
    target.parent.mkdir(parents=True, exist_ok=True)
    target.write_text(json.dumps(payload, indent=2, sort_keys=True) + "\n", encoding="utf-8")


def _extract_catch2_failed_cases(text):
    """Extract failing Catch2 case names while excluding WARN/SKIP/expected-failure headers."""
    matches = list(CATCH2_DIAG_HEADER_RE.finditer(text))
    failed = []
    for idx, match in enumerate(matches):
        body_start = match.end()
        body_end = matches[idx + 1].start() if idx + 1 < len(matches) else len(text)
        body = text[body_start:body_end]
        end_m = CATCH2_BLOCK_END_RE.search(body)
        if end_m:
            body = body[: end_m.start()]
        if CATCH2_BLOCK_FAILURE_RE.search(body):
            failed.append(match.group(1))
    return failed


def parse_catch2_text(text, *, abort_on_failure=False):
    """Parse one or more Catch2 console runs from text.

    Returns dict(available, passed, skipped, failed, total, runs, failed_cases, note).
    """
    text = text.replace("\r\n", "\n")
    failed_cases = _extract_catch2_failed_cases(text)
    passed = skipped = failed = total = runs = 0

    if CATCH2_FATAL_RE.search(text):
        return {
            "available": False,
            "passed": None,
            "skipped": None,
            "failed": None,
            "total": None,
            "runs": 0,
            "failed_cases": _clean_case_names(failed_cases),
            "note": "Catch2 fatal error condition (crash); summary covers only reached cases.",
        }

    for m in CATCH2_ALL_PASSED_RE.finditer(text):
        n = int(m.group(1))
        passed += n
        total += n
        runs += 1

    for _ in CATCH2_NO_TESTS_RE.finditer(text):
        runs += 1

    for m in CATCH2_SUMMARY_RE.finditer(text):
        run_total = int(m.group(1))
        tail = m.group(2)
        run_p = run_f = run_s = 0
        for count_str, label in CATCH2_COUNT_ITEM_RE.findall(tail):
            count = int(count_str)
            if label in ("passed", "failed as expected"):
                run_p += count
            elif label == "failed":
                run_f += count
            elif label == "skipped":
                run_s += count
        if run_p + run_f + run_s != run_total:
            return {
                "available": False,
                "passed": None,
                "skipped": None,
                "failed": None,
                "total": None,
                "runs": runs,
                "failed_cases": _clean_case_names(failed_cases),
                "note": "Catch2 summary counts did not sum to total.",
            }
        passed += run_p
        failed += run_f
        skipped += run_s
        total += run_total
        runs += 1

    if runs == 0:
        return {
            "available": False,
            "passed": None,
            "skipped": None,
            "failed": None,
            "total": None,
            "runs": 0,
            "failed_cases": _clean_case_names(failed_cases),
            "note": "No Catch2 summary footer found.",
        }

    if abort_on_failure and failed > 0:
        return {
            "available": False,
            "passed": None,
            "skipped": None,
            "failed": None,
            "total": None,
            "runs": runs,
            "failed_cases": _clean_case_names(failed_cases),
            "note": "Catch2 aborted on first failure (-a); remaining cases were not executed.",
        }

    return {
        "available": True,
        "passed": passed,
        "skipped": skipped,
        "failed": failed,
        "total": total,
        "runs": runs,
        "failed_cases": _clean_case_names(failed_cases),
        "note": "",
    }


def _verify_unittest_skip_run(run_body, run_total, run_p, run_s, run_f):
    """Verify 1-to-1 per-method skip accounting when a unittest run reports skipped > 0.

    Python unittest increments testsRun per method but records each skipped subTest
    separately, so `Ran N tests` + `OK (skipped=K)` can overcount skips and undercount
    passes unless the progress output proves one outcome per test method.
    """
    if run_s <= 0:
        return True
    pre = re.split(r"^={40,}\s*$", run_body, maxsplit=1, flags=re.MULTILINE)[0]
    lines = [ln.strip() for ln in pre.splitlines() if ln.strip()]
    while lines and re.fullmatch(r"-{40,}", lines[-1]):
        lines.pop()
    if not lines:
        return False

    if all(UNITTEST_V1_TOKENS_RE.match(ln) for ln in lines):
        tokens = "".join(lines)
        return (
            len(tokens) == run_total
            and tokens.count("s") == run_s
            and (tokens.count("F") + tokens.count("E") + tokens.count("u")) == run_f
            and (tokens.count(".") + tokens.count("x")) == run_p
        )

    v2_p = v2_s = v2_f = v2_total = 0
    for ln in lines:
        if UNITTEST_V2_BARE_SKIP_RE.match(ln):
            return False
        m = UNITTEST_V2_LINE_RE.match(ln)
        if not m:
            return False
        outcome = m.group(1)
        v2_total += 1
        if outcome.startswith("skipped"):
            v2_s += 1
        elif outcome in ("FAIL", "ERROR", "unexpected success"):
            v2_f += 1
        else:
            v2_p += 1
    return v2_total == run_total and v2_s == run_s and v2_f == run_f and v2_p == run_p


def _parse_unittest_footer_pair(ran_m, status_m):
    """Parse a single (Ran N tests, OK/FAILED/NO TESTS RAN) footer pair.

    Returns (ok, passed, skipped, failed, total, verdict, error_note).
    """
    run_total = int(ran_m.group(1))
    verdict = status_m.group(1)
    details = status_m.group(2) or ""
    if verdict == "NO TESTS RAN":
        if run_total != 0:
            return False, 0, 0, 0, 0, verdict, "Inconsistent NO TESTS RAN unittest block."
        return True, 0, 0, 0, 0, verdict, ""
    kv = {}
    for part in details.split(","):
        part = part.strip()
        if "=" in part:
            k, v = part.split("=", 1)
            try:
                kv[k.strip()] = int(v.strip())
            except ValueError:
                return False, 0, 0, 0, 0, verdict, f"Unparseable unittest detail: {part}"
    run_f = kv.get("failures", 0) + kv.get("errors", 0) + kv.get("unexpected successes", 0)
    run_s = kv.get("skipped", 0)
    if verdict == "FAILED" and run_f == 0:
        return False, 0, 0, 0, 0, verdict, "FAILED unittest block reported zero failures/errors."
    run_p = run_total - run_f - run_s
    if run_p < 0:
        return False, 0, 0, 0, 0, verdict, "unittest failure+skip counts exceeded total."
    return True, run_p, run_s, run_f, run_total, verdict, ""


def parse_unittest_invocation_text(text):
    """Parse a single top-level unittest invocation log ending with __VSAG_UNITTEST_EXIT__=<rc>.

    Ignores nested subprocess unittest footers emitted mid-run and validates only the
    outer process's final footer against its recorded exit code.
    """
    normalized = text.replace("\r\n", "\n")
    lines = normalized.splitlines()
    while lines and not lines[-1].strip():
        lines.pop()
    if not lines:
        return {
            "available": False,
            "passed": None,
            "skipped": None,
            "failed": None,
            "total": None,
            "runs": 0,
            "failed_cases": [],
            "note": "Empty unittest invocation log.",
        }
    exit_m = UNITTEST_EXIT_RE.match(lines[-1])
    if not exit_m:
        return {
            "available": False,
            "passed": None,
            "skipped": None,
            "failed": None,
            "total": None,
            "runs": 0,
            "failed_cases": _clean_case_names(UNITTEST_FAIL_CASE_RE.findall(normalized)),
            "note": "Missing top-level unittest exit marker.",
        }
    exit_code = int(exit_m.group(1))
    body = "\n".join(lines[:-1])
    ran_matches = list(UNITTEST_RAN_RE.finditer(body))
    status_matches = list(UNITTEST_STATUS_RE.finditer(body))
    if not ran_matches or not status_matches:
        return {
            "available": False,
            "passed": None,
            "skipped": None,
            "failed": None,
            "total": None,
            "runs": 0,
            "failed_cases": _clean_case_names(UNITTEST_FAIL_CASE_RE.findall(body)),
            "note": "Missing unittest summary footer in invocation log.",
        }

    ran_m = ran_matches[-1]
    status_m = status_matches[-1]
    if (
        status_m.start() <= ran_m.end()
        or body[ran_m.end():status_m.start()].strip()
        or body[status_m.end():].strip()
    ):
        return {
            "available": False,
            "passed": None,
            "skipped": None,
            "failed": None,
            "total": None,
            "runs": 0,
            "failed_cases": _clean_case_names(UNITTEST_FAIL_CASE_RE.findall(body)),
            "note": "Trailing output after last unittest footer; outer run did not finish cleanly.",
        }

    ok, run_p, run_s, run_f, run_total, verdict, err = _parse_unittest_footer_pair(ran_m, status_m)
    prev_status_end = status_matches[-2].end() if len(status_matches) >= 2 else 0
    outer_tail = body[prev_status_end:ran_m.start()]
    outer_failed_cases = UNITTEST_FAIL_CASE_RE.findall(outer_tail) if verdict == "FAILED" else []

    if not ok:
        return {
            "available": False,
            "passed": None,
            "skipped": None,
            "failed": None,
            "total": None,
            "runs": 1,
            "failed_cases": _clean_case_names(outer_failed_cases),
            "note": err,
        }
    if (
        (verdict == "OK" and exit_code != 0)
        or (verdict == "FAILED" and exit_code == 0)
        or (verdict == "NO TESTS RAN" and exit_code not in (0, 5))
    ):
        return {
            "available": False,
            "passed": None,
            "skipped": None,
            "failed": None,
            "total": None,
            "runs": 1,
            "failed_cases": _clean_case_names(outer_failed_cases),
            "note": f"unittest footer ({verdict}) disagreed with exit code {exit_code}.",
        }
    if verdict == "FAILED":
        if UNITTEST_FIXTURE_ERROR_RE.search(outer_tail):
            return {
                "available": False,
                "passed": None,
                "skipped": None,
                "failed": None,
                "total": None,
                "runs": 1,
                "failed_cases": _clean_case_names(outer_failed_cases),
                "note": "unittest reported fixture/loader error; executed case counts are unavailable.",
            }
        bases = [m.group(1) for m in UNITTEST_FAIL_BASE_RE.finditer(outer_tail)]
        if len(bases) != len(set(bases)):
            return {
                "available": False,
                "passed": None,
                "skipped": None,
                "failed": None,
                "total": None,
                "runs": 1,
                "failed_cases": _clean_case_names(outer_failed_cases),
                "note": "unittest reported multiple failures for one test (subTest); case counts are ambiguous.",
            }

    if not _verify_unittest_skip_run(outer_tail, run_total, run_p, run_s, run_f):
        return {
            "available": False,
            "passed": None,
            "skipped": None,
            "failed": None,
            "total": None,
            "runs": 1,
            "failed_cases": _clean_case_names(outer_failed_cases),
            "note": "unittest skip summary is ambiguous (possible skipped subTests).",
        }

    return {
        "available": True,
        "passed": run_p,
        "skipped": run_s,
        "failed": run_f,
        "total": run_total,
        "runs": 1,
        "failed_cases": _clean_case_names(outer_failed_cases),
        "note": "",
    }


def parse_unittest_text(text):
    """Parse one or more Python unittest runs from console output."""
    text = text.replace("\r\n", "\n")
    ran_matches = list(UNITTEST_RAN_RE.finditer(text))
    status_matches = list(UNITTEST_STATUS_RE.finditer(text))
    failed_cases = UNITTEST_FAIL_CASE_RE.findall(text)

    if not ran_matches or len(ran_matches) != len(status_matches):
        return {
            "available": False,
            "passed": None,
            "skipped": None,
            "failed": None,
            "total": None,
            "runs": len(ran_matches),
            "failed_cases": _clean_case_names(failed_cases),
            "note": f"Unmatched unittest Ran/status blocks ({len(ran_matches)} vs {len(status_matches)}).",
        }

    bases = [m.group(1) for m in UNITTEST_FAIL_BASE_RE.finditer(text)]
    if len(bases) != len(set(bases)):
        return {
            "available": False,
            "passed": None,
            "skipped": None,
            "failed": None,
            "total": None,
            "runs": len(ran_matches),
            "failed_cases": _clean_case_names(failed_cases),
            "note": "unittest reported multiple failures for one test (subTest); case counts are ambiguous.",
        }

    passed = skipped = failed = total = 0
    prev_end = 0
    for ran_m, status_m in zip(ran_matches, status_matches):
        run_body = text[prev_end:ran_m.start()]
        prev_end = status_m.end()
        ok, run_p, run_s, run_f, run_total, _verdict, err = _parse_unittest_footer_pair(
            ran_m, status_m
        )
        if not ok:
            return {
                "available": False,
                "passed": None,
                "skipped": None,
                "failed": None,
                "total": None,
                "runs": len(ran_matches),
                "failed_cases": _clean_case_names(failed_cases),
                "note": err,
            }
        if _verdict == "FAILED" and UNITTEST_FIXTURE_ERROR_RE.search(run_body):
            return {
                "available": False,
                "passed": None,
                "skipped": None,
                "failed": None,
                "total": None,
                "runs": len(ran_matches),
                "failed_cases": _clean_case_names(failed_cases),
                "note": "unittest reported fixture/loader error; executed case counts are unavailable.",
            }
        if not _verify_unittest_skip_run(run_body, run_total, run_p, run_s, run_f):
            return {
                "available": False,
                "passed": None,
                "skipped": None,
                "failed": None,
                "total": None,
                "runs": len(ran_matches),
                "failed_cases": _clean_case_names(failed_cases),
                "note": "unittest skip summary is ambiguous (possible skipped subTests).",
            }
        passed += run_p
        failed += run_f
        skipped += run_s
        total += run_total

    return {
        "available": True,
        "passed": passed,
        "skipped": skipped,
        "failed": failed,
        "total": total,
        "runs": len(ran_matches),
        "failed_cases": _clean_case_names(failed_cases),
        "note": "",
    }


def parse_node_test_text(text):
    """Parse one or more `node --test` summary blocks."""
    tests_m = [int(m.group(1)) for m in NODE_TESTS_RE.finditer(text)]
    pass_m = [int(m.group(1)) for m in NODE_PASS_RE.finditer(text)]
    fail_m = [int(m.group(1)) for m in NODE_FAIL_RE.finditer(text)]
    cancel_m = [int(m.group(1)) for m in NODE_CANCELLED_RE.finditer(text)]
    skip_m = [int(m.group(1)) for m in NODE_SKIPPED_RE.finditer(text)]
    todo_m = [int(m.group(1)) for m in NODE_TODO_RE.finditer(text)]
    failed_cases = list(NODE_SPEC_FAIL_CASE_RE.findall(text))
    for raw_name in NODE_TAP_FAIL_CASE_RE.findall(text):
        if NODE_TAP_DIRECTIVE_RE.search(raw_name):
            continue
        failed_cases.append(raw_name)

    lengths = {len(tests_m), len(pass_m), len(fail_m), len(cancel_m), len(skip_m), len(todo_m)}
    if len(lengths) != 1 or not tests_m:
        return {
            "available": False,
            "passed": None,
            "skipped": None,
            "failed": None,
            "total": None,
            "runs": len(tests_m),
            "failed_cases": _clean_case_names(failed_cases),
            "note": "Missing or incomplete node --test summary block.",
        }

    passed = sum(pass_m)
    failed = sum(fail_m) + sum(cancel_m)
    skipped = sum(skip_m) + sum(todo_m)
    total = sum(tests_m)
    if passed + failed + skipped != total:
        return {
            "available": False,
            "passed": None,
            "skipped": None,
            "failed": None,
            "total": None,
            "runs": len(tests_m),
            "failed_cases": _clean_case_names(failed_cases),
            "note": "node --test summary counts did not sum to total.",
        }

    return {
        "available": True,
        "passed": passed,
        "skipped": skipped,
        "failed": failed,
        "total": total,
        "runs": len(tests_m),
        "failed_cases": _clean_case_names(failed_cases),
        "note": "",
    }


def parse_ctest_last_test_log(
    text,
    *,
    expected_tests=0,
    standalone_tests=None,
    catch2_abort_on_failure=False,
):
    """Parse CTest LastTest.log combining Catch2 entries and named standalone tests."""
    normalized = text.replace("\r\n", "\n")
    matches = list(CTEST_ENTRY_RE.finditer(normalized))
    if not matches:
        return {
            "available": False,
            "passed": None,
            "skipped": None,
            "failed": None,
            "total": None,
            "runs": 0,
            "failed_cases": [],
            "note": "No CTest entries found in LastTest.log.",
        }

    standalone = {str(name).strip() for name in (standalone_tests or ()) if str(name).strip()}
    passed = skipped = failed = total = 0
    failed_cases = []
    notes = []
    available = True
    declared_totals = set()

    for idx, match in enumerate(matches):
        declared_totals.add(int(match.group(2)))
        test_name = match.group(3).strip()
        block_start = match.end()
        block_end = matches[idx + 1].start() if idx + 1 < len(matches) else len(normalized)
        block = normalized[block_start:block_end]

        out_m = CTEST_OUTPUT_START_RE.search(block)
        end_idx = block.rfind("<end of output>")
        if not out_m or end_idx < out_m.end():
            available = False
            notes.append(f"Incomplete CTest block for {test_name}.")
            continue

        output_text = block[out_m.end():end_idx]
        trailer = block[end_idx + len("<end of output>"):]
        verdict_m = CTEST_VERDICT_RE.search(trailer)
        if not verdict_m:
            available = False
            notes.append(f"Missing CTest verdict for {test_name}.")
            continue
        verdict = verdict_m.group(1)

        c2 = parse_catch2_text(output_text, abort_on_failure=catch2_abort_on_failure)
        if test_name in standalone and not (c2["available"] and c2["runs"] == 1):
            if verdict == "Test Passed.":
                passed += 1
                total += 1
            elif verdict == "Test Skipped.":
                skipped += 1
                total += 1
            elif verdict == "Test Failed.":
                failed += 1
                total += 1
                failed_cases.append(test_name)
            else:
                available = False
                failed_cases.append(test_name)
                notes.append(f"CTest standalone entry {test_name} did not run ({verdict}).")
            continue

        failed_cases.extend(c2["failed_cases"])
        if not c2["available"] or c2["runs"] != 1:
            available = False
            if verdict == "Test Failed." and not c2["failed_cases"]:
                failed_cases.append(test_name)
            detail = c2["note"] or f"expected 1 Catch2 run, got {c2['runs']}"
            notes.append(f"CTest entry {test_name}: {detail}")
            continue
        if (verdict == "Test Failed." and c2["failed"] == 0) or (
            verdict == "Test Passed." and c2["failed"] > 0
        ):
            available = False
            if verdict == "Test Failed." and not c2["failed_cases"]:
                failed_cases.append(test_name)
            notes.append(f"CTest verdict ({verdict}) disagreed with Catch2 counts for {test_name}.")
            continue
        if verdict == "Test Not Run.":
            available = False
            notes.append(f"CTest entry {test_name} did not run.")
            continue

        passed += c2["passed"]
        skipped += c2["skipped"]
        failed += c2["failed"]
        total += c2["total"]

    if expected_tests > 0 and len(matches) != expected_tests:
        available = False
        notes.append(f"Executed {len(matches)}/{expected_tests} CTest entries.")
    if any(dt != len(matches) for dt in declared_totals):
        available = False
        notes.append(
            f"CTest executed {len(matches)} entries vs declared total {sorted(declared_totals)}."
        )

    return {
        "available": available,
        "passed": passed if available else None,
        "skipped": skipped if available else None,
        "failed": failed if available else None,
        "total": total if available else None,
        "runs": len(matches),
        "failed_cases": _clean_case_names(failed_cases),
        "note": "; ".join(n for n in notes if n),
    }


def collect_team_shards(
    plan_path,
    results_dir,
    *,
    head_sha,
    run_id,
    run_attempt,
    status,
    repository_id=None,
    test_sha=None,
    image=None,
):
    """Aggregate exact Catch2 XML case counts and numbered examples from Team shard results."""
    plan_file = pathlib.Path(plan_path)
    res_dir = pathlib.Path(results_dir)
    if not plan_file.is_file() or not res_dir.is_dir():
        return build_suite_report(
            head_sha=head_sha,
            run_id=run_id,
            run_attempt=run_attempt,
            suite="team-shards",
            job="Team / Team Test shards",
            route="team",
            status=status,
            counts_available=False,
            note="Team test plan or shard results directory missing.",
        )

    try:
        plan = json.loads(plan_file.read_text(encoding="utf-8"))
        plan_digest = plan.get("digest")
        plan_ctx = plan["inventory"].get("context")
        expected_tests = {t["id"]: t for t in plan["inventory"]["tests"]}
        expected_examples = list(plan["inventory"].get("examples", []))
        expected_shard_count = len(plan["shards"])
    except (OSError, ValueError, KeyError, TypeError) as err:
        return build_suite_report(
            head_sha=head_sha,
            run_id=run_id,
            run_attempt=run_attempt,
            suite="team-shards",
            job="Team / Team Test shards",
            route="team",
            status=status,
            counts_available=False,
            note=f"Invalid Team plan JSON: {err}",
        )

    if not isinstance(plan_ctx, dict):
        return build_suite_report(
            head_sha=head_sha,
            run_id=run_id,
            run_attempt=run_attempt,
            suite="team-shards",
            job="Team / Team Test shards",
            route="team",
            status=status,
            counts_available=False,
            note="Team plan missing inventory.context.",
        )
    expected_ctx_fields = {
        "head_sha": head_sha,
        "run_id": str(run_id),
        "run_attempt": str(run_attempt),
    }
    if repository_id is not None:
        expected_ctx_fields["repository_id"] = str(repository_id)
    if test_sha is not None:
        expected_ctx_fields["test_sha"] = str(test_sha)
    if image is not None:
        expected_ctx_fields["image"] = str(image)
    for key, expected_val in expected_ctx_fields.items():
        if str(plan_ctx.get(key) or "") != expected_val:
            return build_suite_report(
                head_sha=head_sha,
                run_id=run_id,
                run_attempt=run_attempt,
                suite="team-shards",
                job="Team / Team Test shards",
                route="team",
                status=status,
                counts_available=False,
                note=f"Team plan context mismatch for {key}.",
            )

    observed_tests = {}
    observed_examples = {}
    seen_shards = set()
    failed_cases = []
    notes = []

    for result_file in sorted(res_dir.rglob("result.json")):
        try:
            result = json.loads(result_file.read_text(encoding="utf-8"))
        except (OSError, ValueError) as err:
            notes.append(f"Unreadable shard result {result_file.name}: {err}")
            continue
        if result.get("plan_digest") != plan_digest or result.get("context") != plan_ctx:
            notes.append(f"Plan digest or context mismatch in {result_file}")
            continue
        extras_file = result_file.parent.parent / "extras.json"
        if extras_file.is_file():
            try:
                extras = json.loads(extras_file.read_text(encoding="utf-8"))
            except (OSError, ValueError) as err:
                notes.append(f"Unreadable shard extras {extras_file.name}: {err}")
                continue
            if (
                str(extras.get("run_id") or "") != str(run_id)
                or str(extras.get("run_attempt") or "") != str(run_attempt)
                or (test_sha is not None and str(extras.get("test_sha") or "") != str(test_sha))
            ):
                notes.append(f"Shard extras context mismatch in {extras_file}")
                continue
        shard_idx = result.get("shard")
        if type(shard_idx) is int:
            if shard_idx in seen_shards:
                notes.append(f"Duplicate shard result for shard {shard_idx}")
            seen_shards.add(shard_idx)
        for batch in result.get("batches", []):
            for case in batch.get("tests", []):
                cid = case.get("id")
                if not cid:
                    notes.append(f"Missing case id in shard {shard_idx}")
                    continue
                if cid in observed_tests:
                    notes.append(f"Duplicate Team case id {cid}")
                    if case.get("success") is False:
                        failed_cases.append(case.get("name") or cid)
                    continue
                if cid not in expected_tests:
                    notes.append(f"Unexpected Team case id {cid}")
                    continue
                observed_tests[cid] = case
            if batch.get("status") not in ("passed", "failed"):
                notes.append(f"Shard {shard_idx} batch {batch.get('index')} status={batch.get('status')}")
        for ex in result.get("examples", []):
            binary = ex.get("binary")
            if not binary:
                continue
            if binary in observed_examples:
                notes.append(f"Duplicate Team example {binary}")
                if ex.get("status") != "passed":
                    failed_cases.append(binary)
                continue
            observed_examples[binary] = ex

    passed = skipped = failed = 0
    missing_tests = 0
    invalid_tests = 0
    for cid, meta in expected_tests.items():
        case = observed_tests.get(cid)
        if case is None:
            missing_tests += 1
            continue
        success = case.get("success")
        skips = case.get("skips")
        if type(success) is not bool or type(skips) is not int or skips < 0:
            invalid_tests += 1
            continue
        if success and skips == 0:
            passed += 1
        elif success and skips > 0:
            skipped += 1
        else:
            failed += 1
            failed_cases.append(case.get("name") or meta.get("name") or cid)

    missing_examples = 0
    for ex_meta in expected_examples:
        binary = ex_meta["binary"] if isinstance(ex_meta, dict) else str(ex_meta)
        ex = observed_examples.get(binary)
        if ex is None:
            missing_examples += 1
            continue
        ex_status = ex.get("status")
        if ex_status == "cancelled":
            missing_examples += 1
            continue
        if ex_status == "passed":
            passed += 1
        elif ex_status in {"failed", "timeout"}:
            failed += 1
            failed_cases.append(binary)
        else:
            # Unstarted ("launch_error") or unrecognized statuses cannot certify
            # executed-case totals; fail closed while surfacing the binary name.
            missing_examples += 1
            failed_cases.append(binary)

    complete = (
        len(seen_shards) == expected_shard_count
        and missing_tests == 0
        and invalid_tests == 0
        and missing_examples == 0
        and not notes
    )
    if not complete:
        reasons = list(notes)
        if len(seen_shards) != expected_shard_count:
            reasons.append(f"shards={len(seen_shards)}/{expected_shard_count}")
        if missing_tests:
            reasons.append(f"missing_tests={missing_tests}")
        if invalid_tests:
            reasons.append(f"invalid_tests={invalid_tests}")
        if missing_examples:
            reasons.append(f"missing_examples={missing_examples}")
        return build_suite_report(
            head_sha=head_sha,
            run_id=run_id,
            run_attempt=run_attempt,
            suite="team-shards",
            job="Team / Team Test shards",
            route="team",
            status=status,
            counts_available=False,
            failed_cases=failed_cases,
            note="Incomplete Team shard results: " + ", ".join(reasons),
        )

    total = passed + skipped + failed
    derived_status = "failed" if (failed > 0 or status != "passed") else "passed"
    return build_suite_report(
        head_sha=head_sha,
        run_id=run_id,
        run_attempt=run_attempt,
        suite="team-shards",
        job="Team / Team Test shards",
        route="team",
        status=derived_status,
        counts_available=True,
        passed=passed,
        skipped=skipped,
        failed=failed,
        total=total,
        failed_cases=failed_cases,
    )


def _inspect_junit_xml(xml_path):
    """Return (failed_cases, has_collection_error, xml_readable)."""
    path = pathlib.Path(xml_path)
    if not path.is_file():
        return [], False, False
    try:
        root = ET.parse(path).getroot()
    except (OSError, ET.ParseError):
        return [], False, False
    failed = []
    has_collection_error = False
    for case in root.iter("testcase"):
        err_el = case.find("error")
        fail_el = case.find("failure")
        if err_el is not None or fail_el is not None:
            cls = case.attrib.get("classname", "")
            name = case.attrib.get("name", "")
            failed.append(f"{cls}::{name}" if cls else name)
        if err_el is not None:
            msg = f"{err_el.attrib.get('message', '')} {err_el.text or ''}".lower()
            if "collection" in msg or not case.attrib.get("classname"):
                has_collection_error = True
    return failed, has_collection_error, True


def collect_python_json(
    json_paths,
    *,
    head_sha,
    run_id,
    run_attempt,
    suite,
    job,
    status,
    expected_source_sha=None,
):
    """Convert scripts/ci/python_ci.py results.json file(s) into a standard suite report."""
    passed = skipped = failed = total = 0
    failed_cases = []
    source_sha_target = expected_source_sha or head_sha
    if not json_paths:
        return build_suite_report(
            head_sha=head_sha,
            run_id=run_id,
            run_attempt=run_attempt,
            suite=suite,
            job=job,
            route="community",
            status=status,
            counts_available=False,
            note="No Python results.json paths supplied.",
        )

    for raw_path in json_paths:
        path = pathlib.Path(raw_path)
        if not path.is_file():
            return build_suite_report(
                head_sha=head_sha,
                run_id=run_id,
                run_attempt=run_attempt,
                suite=suite,
                job=job,
                route="community",
                status=status,
                counts_available=False,
                failed_cases=failed_cases,
                note=f"Missing Python report: {path.name}",
            )
        try:
            data = json.loads(path.read_text(encoding="utf-8"))
        except (OSError, ValueError) as err:
            return build_suite_report(
                head_sha=head_sha,
                run_id=run_id,
                run_attempt=run_attempt,
                suite=suite,
                job=job,
                route="community",
                status=status,
                counts_available=False,
                failed_cases=failed_cases,
                note=f"Unreadable Python report {path.name}: {err}",
            )
        if data.get("source_sha") != source_sha_target:
            return build_suite_report(
                head_sha=head_sha,
                run_id=run_id,
                run_attempt=run_attempt,
                suite=suite,
                job=job,
                route="community",
                status=status,
                counts_available=False,
                note=f"Python report source_sha mismatch ({data.get('source_sha')}).",
            )
        p = data.get("passed")
        s = data.get("skipped")
        f = data.get("failed")
        c = data.get("collected")
        junit_failures, has_collection_error, _xml_ok = _inspect_junit_xml(path.with_suffix(".xml"))
        failed_cases.extend(junit_failures)
        if data.get("error"):
            return build_suite_report(
                head_sha=head_sha,
                run_id=run_id,
                run_attempt=run_attempt,
                suite=suite,
                job=job,
                route="community",
                status=status,
                counts_available=False,
                failed_cases=failed_cases,
                note=str(data.get("error")),
            )
        exit_code = data.get("pytest_exit_code")
        if exit_code is not None and (type(exit_code) is not int or exit_code not in (0, 1)):
            return build_suite_report(
                head_sha=head_sha,
                run_id=run_id,
                run_attempt=run_attempt,
                suite=suite,
                job=job,
                route="community",
                status=status,
                counts_available=False,
                failed_cases=failed_cases,
                note=f"pytest did not complete normally (exit_code={exit_code}) in {path.name}.",
            )
        if exit_code is None and data.get("status") != "passed":
            return build_suite_report(
                head_sha=head_sha,
                run_id=run_id,
                run_attempt=run_attempt,
                suite=suite,
                job=job,
                route="community",
                status=status,
                counts_available=False,
                failed_cases=failed_cases,
                note=f"Missing pytest_exit_code for non-passing report {path.name}.",
            )
        if has_collection_error:
            return build_suite_report(
                head_sha=head_sha,
                run_id=run_id,
                run_attempt=run_attempt,
                suite=suite,
                job=job,
                route="community",
                status=status,
                counts_available=False,
                failed_cases=failed_cases,
                note=f"pytest collection error detected in {path.with_suffix('.xml').name}.",
            )
        if any(type(v) is not int or v < 0 for v in (p, s, f, c)) or (p + s + f != c):
            err_msg = data.get("error") or f"Incomplete pytest counts in {path.name}"
            return build_suite_report(
                head_sha=head_sha,
                run_id=run_id,
                run_attempt=run_attempt,
                suite=suite,
                job=job,
                route="community",
                status=status,
                counts_available=False,
                failed_cases=failed_cases,
                note=str(err_msg),
            )
        passed += p
        skipped += s
        failed += f
        total += c

    derived_status = "failed" if (failed > 0 or status != "passed") else "passed"
    return build_suite_report(
        head_sha=head_sha,
        run_id=run_id,
        run_attempt=run_attempt,
        suite=suite,
        job=job,
        route="community",
        status=derived_status,
        counts_available=True,
        passed=passed,
        skipped=skipped,
        failed=failed,
        total=total,
        failed_cases=failed_cases,
    )


def collect_logs(
    *,
    head_sha,
    run_id,
    run_attempt,
    suite,
    job,
    route,
    status,
    unittest_logs=None,
    unittest_dir=None,
    expected_unittest_runs=0,
    node_logs=None,
    expected_node_runs=0,
    catch2_logs=None,
    expected_catch2_runs=0,
    catch2_abort_on_failure=False,
    catch2_abort_logs=None,
    expected_catch2_abort_runs=0,
    ctest_last_test_logs=None,
    ctest_expected_tests=0,
    ctest_standalone_tests=None,
):
    """Aggregate parsed counts from specified unittest, node --test, and Catch2 log files."""
    passed = skipped = failed = total = 0
    failed_cases = []
    notes = []
    available = True

    def _read_concat(paths, label):
        nonlocal available
        chunks = []
        for raw_p in paths or []:
            p = pathlib.Path(raw_p)
            if not p.is_file():
                available = False
                notes.append(f"Missing {label} log: {p.name}")
                continue
            chunks.append(p.read_text(encoding="utf-8", errors="replace"))
        return "\n".join(chunks)

    if unittest_dir:
        ut_root = pathlib.Path(unittest_dir)
        log_files = sorted(ut_root.glob("*.log")) if ut_root.is_dir() else []
        if not ut_root.is_dir() or not log_files:
            available = False
            notes.append(f"Missing unittest invocation logs in {ut_root.name}.")
        else:
            for log_file in log_files:
                res = parse_unittest_invocation_text(
                    log_file.read_text(encoding="utf-8", errors="replace")
                )
                failed_cases.extend(res["failed_cases"])
                if not res["available"]:
                    available = False
                    notes.append(f"{log_file.name}: {res['note']}")
                else:
                    passed += res["passed"]
                    skipped += res["skipped"]
                    failed += res["failed"]
                    total += res["total"]
            if expected_unittest_runs > 0 and len(log_files) != expected_unittest_runs:
                available = False
                notes.append(
                    f"Executed {len(log_files)}/{expected_unittest_runs} top-level unittest invocations."
                )
    elif unittest_logs or expected_unittest_runs > 0:
        text = _read_concat(unittest_logs, "unittest")
        res = parse_unittest_text(text)
        failed_cases.extend(res["failed_cases"])
        if not res["available"]:
            available = False
            notes.append(res["note"])
        elif expected_unittest_runs > 0 and res["runs"] != expected_unittest_runs:
            available = False
            notes.append(f"Executed {res['runs']}/{expected_unittest_runs} unittest runs.")
        else:
            passed += res["passed"]
            skipped += res["skipped"]
            failed += res["failed"]
            total += res["total"]

    if node_logs or expected_node_runs > 0:
        text = _read_concat(node_logs, "node")
        res = parse_node_test_text(text)
        failed_cases.extend(res["failed_cases"])
        if not res["available"]:
            available = False
            notes.append(res["note"])
        elif expected_node_runs > 0 and res["runs"] != expected_node_runs:
            available = False
            notes.append(f"Executed {res['runs']}/{expected_node_runs} node --test runs.")
        else:
            passed += res["passed"]
            skipped += res["skipped"]
            failed += res["failed"]
            total += res["total"]

    if catch2_abort_logs or expected_catch2_abort_runs > 0:
        text = _read_concat(catch2_abort_logs, "catch2-abort")
        res = parse_catch2_text(text, abort_on_failure=True)
        failed_cases.extend(res["failed_cases"])
        if not res["available"]:
            available = False
            notes.append(res["note"])
        elif expected_catch2_abort_runs > 0 and res["runs"] != expected_catch2_abort_runs:
            available = False
            notes.append(f"Executed {res['runs']}/{expected_catch2_abort_runs} Catch2 (-a) runs.")
        else:
            passed += res["passed"]
            skipped += res["skipped"]
            failed += res["failed"]
            total += res["total"]

    if catch2_logs or expected_catch2_runs > 0:
        text = _read_concat(catch2_logs, "catch2")
        res = parse_catch2_text(text, abort_on_failure=catch2_abort_on_failure)
        failed_cases.extend(res["failed_cases"])
        if not res["available"]:
            available = False
            notes.append(res["note"])
        elif expected_catch2_runs > 0 and res["runs"] != expected_catch2_runs:
            available = False
            notes.append(f"Executed {res['runs']}/{expected_catch2_runs} Catch2 runs.")
        else:
            passed += res["passed"]
            skipped += res["skipped"]
            failed += res["failed"]
            total += res["total"]

    if ctest_last_test_logs or ctest_expected_tests > 0:
        text = _read_concat(ctest_last_test_logs, "ctest")
        res = parse_ctest_last_test_log(
            text,
            expected_tests=ctest_expected_tests,
            standalone_tests=ctest_standalone_tests,
            catch2_abort_on_failure=catch2_abort_on_failure,
        )
        failed_cases.extend(res["failed_cases"])
        if not res["available"]:
            available = False
            notes.append(res["note"])
        else:
            passed += res["passed"]
            skipped += res["skipped"]
            failed += res["failed"]
            total += res["total"]

    if status not in ("passed", "failed"):
        available = False
        notes.append(f"Job status={status}")

    derived_status = "failed" if (status != "passed" or (available and failed > 0)) else "passed"
    return build_suite_report(
        head_sha=head_sha,
        run_id=run_id,
        run_attempt=run_attempt,
        suite=suite,
        job=job,
        route=route,
        status=derived_status,
        counts_available=available,
        passed=passed if available else None,
        skipped=skipped if available else None,
        failed=failed if available else None,
        total=total if available else None,
        failed_cases=failed_cases,
        note="; ".join(n for n in notes if n),
    )


def build_manifest(
    *,
    head_sha,
    run_id,
    run_attempt,
    scope,
    expected_suites,
    failed_jobs,
    manifest_complete=True,
):
    _validate_identity(head_sha, run_id, run_attempt)
    if type(manifest_complete) is not bool:
        raise ValueError("manifest_complete must be a bool")
    return {
        "schema_version": SCHEMA_VERSION,
        "kind": "manifest",
        "head_sha": head_sha,
        "run_id": str(run_id),
        "run_attempt": str(run_attempt),
        "scope": str(scope),
        "manifest_complete": manifest_complete,
        "expected_suites": [s for s in expected_suites if s],
        "failed_jobs": [j for j in failed_jobs if j],
    }


def _add_common_args(parser):
    parser.add_argument("--head-sha", required=True)
    parser.add_argument("--run-id", required=True)
    parser.add_argument("--run-attempt", required=True)
    parser.add_argument("--output", required=True)


def main(argv=None):
    parser = argparse.ArgumentParser(description="PR CI real test-count reporter")
    sub = parser.add_subparsers(dest="cmd", required=True)

    p_team = sub.add_parser("from-team-shards")
    _add_common_args(p_team)
    p_team.add_argument("--plan", required=True)
    p_team.add_argument("--results-dir", required=True)
    p_team.add_argument("--status", default="passed")
    p_team.add_argument("--repository-id", default=None)
    p_team.add_argument("--test-sha", default=None)
    p_team.add_argument("--image", default=None)

    p_py = sub.add_parser("from-python-json")
    _add_common_args(p_py)
    p_py.add_argument("--suite", required=True)
    p_py.add_argument("--job", required=True)
    p_py.add_argument("--status", default="passed")
    p_py.add_argument("--expected-source-sha", default=None)
    p_py.add_argument("--json", dest="jsons", action="append", default=[])

    p_logs = sub.add_parser("parse-logs")
    _add_common_args(p_logs)
    p_logs.add_argument("--suite", required=True)
    p_logs.add_argument("--job", required=True)
    p_logs.add_argument("--route", required=True)
    p_logs.add_argument("--status", default="passed")
    p_logs.add_argument("--unittest-log", action="append", default=[])
    p_logs.add_argument("--unittest-dir", default=None)
    p_logs.add_argument("--expected-unittest-runs", type=int, default=0)
    p_logs.add_argument("--node-log", action="append", default=[])
    p_logs.add_argument("--expected-node-runs", type=int, default=0)
    p_logs.add_argument("--catch2-log", action="append", default=[])
    p_logs.add_argument("--expected-catch2-runs", type=int, default=0)
    p_logs.add_argument("--catch2-abort-on-failure", action="store_true")
    p_logs.add_argument("--catch2-abort-log", action="append", default=[])
    p_logs.add_argument("--expected-catch2-abort-runs", type=int, default=0)
    p_logs.add_argument("--ctest-last-test-log", action="append", default=[])
    p_logs.add_argument("--ctest-expected-tests", type=int, default=0)
    p_logs.add_argument("--ctest-standalone-test", action="append", default=[])

    p_direct = sub.add_parser("write-suite")
    _add_common_args(p_direct)
    p_direct.add_argument("--suite", required=True)
    p_direct.add_argument("--job", required=True)
    p_direct.add_argument("--route", required=True)
    p_direct.add_argument("--status", required=True)
    p_direct.add_argument("--available", choices=("true", "false"), required=True)
    p_direct.add_argument("--passed", type=int, default=None)
    p_direct.add_argument("--skipped", type=int, default=None)
    p_direct.add_argument("--failed", type=int, default=None)
    p_direct.add_argument("--total", type=int, default=None)
    p_direct.add_argument("--failed-case", action="append", default=[])
    p_direct.add_argument("--note", default="")

    p_manifest = sub.add_parser("write-manifest")
    _add_common_args(p_manifest)
    p_manifest.add_argument("--scope", required=True)
    p_manifest.add_argument("--expect-suite", action="append", default=[])
    p_manifest.add_argument("--failed-job", action="append", default=[])
    p_manifest.add_argument("--manifest-complete", choices=("true", "false"), default="true")

    args = parser.parse_args(argv)
    if args.cmd == "from-team-shards":
        payload = collect_team_shards(
            args.plan,
            args.results_dir,
            head_sha=args.head_sha,
            run_id=args.run_id,
            run_attempt=args.run_attempt,
            status=args.status,
            repository_id=args.repository_id,
            test_sha=args.test_sha,
            image=args.image,
        )
    elif args.cmd == "from-python-json":
        payload = collect_python_json(
            args.jsons,
            head_sha=args.head_sha,
            run_id=args.run_id,
            run_attempt=args.run_attempt,
            suite=args.suite,
            job=args.job,
            status=args.status,
            expected_source_sha=args.expected_source_sha,
        )
    elif args.cmd == "parse-logs":
        payload = collect_logs(
            head_sha=args.head_sha,
            run_id=args.run_id,
            run_attempt=args.run_attempt,
            suite=args.suite,
            job=args.job,
            route=args.route,
            status=args.status,
            unittest_logs=args.unittest_log,
            unittest_dir=args.unittest_dir,
            expected_unittest_runs=args.expected_unittest_runs,
            node_logs=args.node_log,
            expected_node_runs=args.expected_node_runs,
            catch2_logs=args.catch2_log,
            expected_catch2_runs=args.expected_catch2_runs,
            catch2_abort_on_failure=args.catch2_abort_on_failure,
            catch2_abort_logs=args.catch2_abort_log,
            expected_catch2_abort_runs=args.expected_catch2_abort_runs,
            ctest_last_test_logs=args.ctest_last_test_log,
            ctest_expected_tests=args.ctest_expected_tests,
            ctest_standalone_tests=args.ctest_standalone_test,
        )
    elif args.cmd == "write-suite":
        payload = build_suite_report(
            head_sha=args.head_sha,
            run_id=args.run_id,
            run_attempt=args.run_attempt,
            suite=args.suite,
            job=args.job,
            route=args.route,
            status=args.status,
            counts_available=(args.available == "true"),
            passed=args.passed,
            skipped=args.skipped,
            failed=args.failed,
            total=args.total,
            failed_cases=args.failed_case,
            note=args.note,
        )
    elif args.cmd == "write-manifest":
        payload = build_manifest(
            head_sha=args.head_sha,
            run_id=args.run_id,
            run_attempt=args.run_attempt,
            scope=args.scope,
            expected_suites=args.expect_suite,
            failed_jobs=args.failed_job,
            manifest_complete=(args.manifest_complete == "true"),
        )
    else:
        raise ValueError(f"Unknown command: {args.cmd}")

    write_json(args.output, payload)
    return 0


if __name__ == "__main__":
    sys.exit(main())
