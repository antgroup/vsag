#!/usr/bin/env python3
"""Verify the release HGraph concurrency JUnit report."""
import argparse
import json
import xml.etree.ElementTree as ET

EXPECTED_CASES = ("(Daily) HGraph Concurrent Add",
                  "(Daily) HGraph Concurrent Add Search Remove")
BLOCKING_TAGS = ("failure", "error", "skipped")
BLOCKING_RESULTS = ("fail", "failed", "skipped")


def check_report(path, expected=EXPECTED_CASES):
    expected = tuple(expected)
    try:
        root = ET.parse(path).getroot()
    except (OSError, ET.ParseError) as error:
        raise ValueError(f"Cannot read concurrency report {path}: {error}")
    cases = [element for element in root.iter() if element.tag == "testcase"]
    if not cases:
        raise ValueError("Concurrency report contains no test cases")
    names = [case.get("name", "") for case in cases]
    missing = [name for name in expected if name not in names]
    if missing:
        raise ValueError("Concurrency report is missing cases: " + ", ".join(missing))
    unexpected = sorted(set(names) - set(expected))
    if unexpected:
        raise ValueError("Concurrency report has unexpected cases: " + ", ".join(unexpected))
    repeated = sorted({name for name in names if names.count(name) > 1})
    if repeated:
        raise ValueError("Concurrency report repeats cases: " + ", ".join(repeated))
    for case in cases:
        name = case.get("name", "")
        if case.get("result") in BLOCKING_RESULTS:
            raise ValueError(f"Concurrency case did not pass: {name}")
        if any(child.tag in BLOCKING_TAGS for child in list(case)):
            raise ValueError(f"Concurrency case did not pass: {name}")
    # Catch2 reports assertion totals in these suite attributes, so only the zero checks are
    # meaningful; the exact case inventory above is the authoritative case count.
    for suite in (element for element in root.iter() if element.tag == "testsuite"):
        for attribute in ("failures", "errors", "skipped"):
            value = suite.get(attribute)
            if value is None:
                continue
            try:
                count = int(value)
            except ValueError:
                raise ValueError(f"Invalid '{attribute}' count in concurrency report")
            if count != 0:
                raise ValueError(f"Concurrency report has {attribute}: {count}")
    return {"ok": True, "cases": list(expected)}


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("report")
    parser.add_argument("--expected", action="append", dest="expected")
    args = parser.parse_args(argv)
    try:
        summary = check_report(args.report, tuple(args.expected or EXPECTED_CASES))
    except ValueError as error:
        print(json.dumps({"ok": False, "error": str(error)}, sort_keys=True))
        return 1
    print(json.dumps(summary, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
