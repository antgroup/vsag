#!/usr/bin/env python3
"""Execute a frozen Daily plan, with exact Catch2 result reconciliation."""
from __future__ import annotations
import argparse
import datetime as dt
import math
from collections import Counter
from concurrent.futures import ThreadPoolExecutor, as_completed
import hashlib
import json
import os
from pathlib import Path
import platform
import re
import signal
import subprocess
import sys
import threading
import xml.etree.ElementTree as ET

import daily_parameters as params
import daily_plan as dp
import team_test_shards as shards


def test_source(root, test):
    source = test["source_file"].replace("\\", "/")
    relative = "tests/" + source.rsplit("/tests/", 1)[-1] if "/tests/" in source else ("src/" + source.rsplit("/src/", 1)[-1] if "/src/" in source else source)
    path = (root / relative).resolve()
    if root not in path.parents or not path.is_file():
        raise dp.PlanError("Source for inventory is missing: " + relative)
    return path


REQUIRED_AVX512_CPU_FLAGS = frozenset({
    "sse4_1", "avx", "avx2", "fma", "popcnt",
    "avx512f", "avx512dq", "avx512bw", "avx512vl", "avx512cd",
})
REQUIRED_DARWIN_AVX512_FEATURES = frozenset({
    "SSE4.1", "AVX1.0", "AVX2", "FMA", "POPCNT",
    "AVX512F", "AVX512DQ", "AVX512BW", "AVX512VL", "AVX512CD",
})
NON_X86_MACHINES = frozenset({
    "aarch64", "arm64", "arm", "armv7l", "armv8l", "ppc64le", "s390x", "riscv64",
})


def parse_cmake_bool(raw, *, allow_empty_false=False):
    value = raw.strip().upper()
    if value in ("ON", "TRUE", "1", "YES", "Y"):
        return True
    if value in ("OFF", "FALSE", "0", "NO", "N") or (allow_empty_false and value == ""):
        return False
    return None


def parse_linux_avx512_flags(cpuinfo_text):
    matches = re.findall(r"^flags\s*:\s*(.*)$", cpuinfo_text, re.MULTILINE)
    if not matches:
        return None
    per_cpu = [line.split() for line in matches]
    if any(not tokens for tokens in per_cpu):
        return None
    return all(REQUIRED_AVX512_CPU_FLAGS.issubset(tokens) for tokens in per_cpu)


def parse_darwin_avx512_features(features_text):
    tokens = {token.upper() for token in features_text.split() if token}
    if not tokens:
        return None
    return REQUIRED_DARWIN_AVX512_FEATURES.issubset(tokens)


def detect_host_capabilities(system=None, machine=None, cpuinfo_path=Path("/proc/cpuinfo")):
    host_os = platform.system() if system is None else system
    host_machine = platform.machine() if machine is None else machine
    host_linux = (host_os == "Linux") if host_os else None
    machine_lower = (host_machine or "").lower()
    host_avx512 = None
    if machine_lower in NON_X86_MACHINES:
        host_avx512 = False
    elif machine_lower in ("x86_64", "amd64"):
        if host_os == "Linux":
            try:
                host_avx512 = parse_linux_avx512_flags(Path(cpuinfo_path).read_text(errors="replace"))
            except OSError:
                host_avx512 = None
        elif host_os == "Darwin":
            try:
                base = subprocess.run(
                    ["sysctl", "-n", "machdep.cpu.features"],
                    capture_output=True, text=True, timeout=5, check=False)
                if base.returncode == 0 and base.stdout.strip():
                    combined = base.stdout
                    leaf7 = subprocess.run(
                        ["sysctl", "-n", "machdep.cpu.leaf7_features"],
                        capture_output=True, text=True, timeout=5, check=False)
                    if leaf7.returncode == 0:
                        combined = combined + "\n" + leaf7.stdout
                    host_avx512 = parse_darwin_avx512_features(combined)
            except (OSError, subprocess.SubprocessError):
                host_avx512 = None
    return {"os": host_os or None, "machine": host_machine or None,
            "linux": host_linux, "avx512": host_avx512}


def capability_inventory(binary, tests, host_capabilities=None):
    """Exclude only exact tests unsupported by deterministic build or platform capabilities.

    Volatile per-runner x86 CPU ISA flags (such as AVX-512) are intentionally
    kept out of the shared parent plan so sharded lanes share an identical
    parent digest; those are checked per-shard at execution time. Missing build
    or platform metadata never authorizes an exclusion, and any unexpected
    runtime SKIP fails reconciliation.
    """
    cache = binary.parent.parent / "CMakeCache.txt"
    flags = {}
    simd_flags = {}
    seen_simd_keys = set()
    evidence = {"cache_sha256": None, "flags": flags}
    if cache.is_file():
        contents = cache.read_bytes()
        text = contents.decode()
        evidence["cache_sha256"] = hashlib.sha256(contents).hexdigest()
        seen_build_keys = set()
        for key, value in re.findall(r"^(ENABLE_ASAN|ENABLE_CUDA):BOOL=([^\r\n]*)$",
                                     text, re.MULTILINE):
            if key in seen_build_keys:
                raise dp.PlanError("Duplicate build capability: " + key)
            seen_build_keys.add(key)
            parsed = parse_cmake_bool(value, allow_empty_false=False)
            if parsed is not None:
                flags[key] = parsed
        for key, value in re.findall(
                r"^(DISABLE_(?:SSE|AVX|AVX2|AVX512)_FORCE):BOOL=([^\r\n]*)$",
                text, re.MULTILINE):
            if key in seen_simd_keys:
                raise dp.PlanError("Duplicate build capability: " + key)
            seen_simd_keys.add(key)
            parsed = parse_cmake_bool(value, allow_empty_false=False)
            if parsed is not None:
                simd_flags[key] = parsed
        for key, value in re.findall(
                r"^(COMPILER_(?:SSE|AVX|AVX2|AVX512)_SUPPORTED):INTERNAL=([^\r\n]*)$",
                text, re.MULTILINE):
            if key in seen_simd_keys:
                raise dp.PlanError("Duplicate build capability: " + key)
            seen_simd_keys.add(key)
            parsed = parse_cmake_bool(value, allow_empty_false=True)
            if parsed is not None:
                simd_flags[key] = parsed
        disable_keys = ("DISABLE_SSE_FORCE", "DISABLE_AVX_FORCE",
                        "DISABLE_AVX2_FORCE", "DISABLE_AVX512_FORCE")
        compiler_keys = ("COMPILER_SSE_SUPPORTED", "COMPILER_AVX_SUPPORTED",
                         "COMPILER_AVX2_SUPPORTED", "COMPILER_AVX512_SUPPORTED")
        if (any(simd_flags.get(key) is True for key in disable_keys)
                or any(simd_flags.get(key) is False for key in compiler_keys)):
            flags["ENABLE_AVX512"] = False
        elif (all(simd_flags.get(key) is False for key in disable_keys)
              and all(simd_flags.get(key) is True for key in compiler_keys)):
            flags["ENABLE_AVX512"] = True
    host = detect_host_capabilities() if host_capabilities is None else host_capabilities
    platform_evidence = {"os": host.get("os"), "machine": host.get("machine"),
                         "linux": host.get("linux")}
    capabilities = {**flags, "HOST_LINUX": platform_evidence["linux"]}
    rules = [
        ("Kmeans bounds the resident pass by a named budget only",
         "src/impl/cluster/kmeans_cluster_test.cpp", "ENABLE_CUDA", False,
         "CUDA disabled in this build; GPU resident-budget behavior is not validated"),
        ("DefaultAllocator Reallocate Failure Keeps Tracking",
         "src/impl/allocator/default_allocator_test.cpp", "ENABLE_ASAN", True,
         "ASan aborts allocation-failure probes; this case remains selected in non-ASan builds"),
        ("RaBitQ unpacks eight bit planes into exact bytes and their sum",
         "src/simd/rabitq_simd_test.cpp", "ENABLE_AVX512", False,
         "AVX-512 disabled or unsupported in this build; AVX-512 eight-plane unpack kernel is not validated"),
        ("Optimistic reverse edge linking via VSAG_OPTIMISTIC_EDGE",
         "src/impl/pruning_strategy_test.cpp", "HOST_LINUX", False,
         "Non-Linux host lacks /proc/self/exe; optimistic reverse-edge subprocess test is not validated"),
    ]
    selected, excluded = [], []
    for test in tests:
        source = test["source_file"].replace("\\", "/")
        match = next((r for r in rules if test["name"] == r[0]
                      and (source == r[1] or source.endswith("/" + r[1]))
                      and capabilities.get(r[2]) is r[3]), None)
        if match:
            excluded.append({"test": test, "reason": match[4],
                             "capability": match[2], "value": match[3]})
        else:
            selected.append(test)
    if {t["name"].lower() for t in selected} & {e["test"]["name"].lower() for e in excluded}:
        raise dp.PlanError("Capability exclusion splits a case-insensitive Catch2 group")
    return selected, {"build_capabilities": evidence,
                      "platform_capabilities": platform_evidence,
                      "exclusions": excluded}


def inventory_timeout(deadline, maximum=120):
    if deadline is None:
        return maximum
    remaining = (deadline - dt.datetime.now(dt.timezone.utc)).total_seconds()
    if remaining <= 0:
        raise dp.PlanError("Job/attempt execution window exhausted during inventory")
    return min(maximum, remaining)


def discover_inventory(binary, output, seed, cancelled, deadline=None):
    tests = shards.listing(binary, "~[.]", seed, output / "inventory", inventory_timeout(deadline), cancelled)
    for test in tests:
        test["binary"] = binary.name
        test["id"] = shards.stable_id(binary.name, test)
    named_inventory = [dict(test) for test in tests]
    tests, inventory = capability_inventory(binary, tests)
    inventory["named_cases"] = named_inventory
    return tests, inventory


def inventory_units(binary, root, profile, output, seed, cancelled, deadline=None):
    tests, inventory = discover_inventory(binary, output, seed, cancelled, deadline)
    core, extension = [], []
    for group in shards.case_groups(tests):
        inventory_timeout(deadline)
        base = {"tests": group, "owner": dp.group_owner(group, profile), "binary": str(binary),
                "seed": seed, "env": {}, "contract": "All original assertions and SECTION branches"}
        key = dp.digest([[t["name"], str(test_source(root, t).relative_to(root))]
                         for t in group])
        # Coverage remains exhaustive on its existing supported test set.
        if profile == "unit-coverage":
            if any("[daily]" in t["tags"].lower() for t in group):
                continue
            core.append({**base, "key": key, "mode": "core"})
        elif len(group) == 1 and test_source(root, group[0]).relative_to(root).as_posix() in params.PARAMETER_SOURCES:
            test = group[0]
            source = test_source(root, test)
            axes, choices = params.configurations(
                source.read_text(), test["source_line"],
                source_file=str(source.relative_to(root)), case_name=test["name"])
            for i, choice in enumerate(choices):
                unit = {**base, "key": dp.digest([key, axes, choice]), "axes": axes,
                        "configuration": choice, "mode": "core" if i == 0 else "rotation",
                        "env": {"VSAG_DAILY_CHOICES": json.dumps(params.runtime_choices(axes, choice))}}
                (core if i == 0 else extension).append(unit)
        elif len(group) == 1 and group[0]["name"].startswith("(Daily) HGraph "):
            directory = output / ("enumerate-" + key[:16])
            directory.mkdir(parents=True)
            (directory / "tmp").mkdir()
            manifest = directory / "groups.json"
            command = ["env", "VSAG_DAILY_ENUMERATE=" + str(manifest), str(binary),
                       shards.exact_filter([group[0]["name"]]), "--rng-seed", str(seed)]
            state = shards.execute(command, directory, directory / "tmp",
                                   directory / "enumeration.log", inventory_timeout(deadline), cancelled)
            if state["exit_code"] != 4 or not manifest.is_file():
                raise dp.PlanError("HGraph inventory failed: " + group[0]["name"])
            configurations = dp.load(manifest)
            if not configurations or len({dp.digest(c) for c in configurations}) != len(configurations):
                raise dp.PlanError("Empty/duplicate HGraph configuration inventory")
            def hgraph_unit(configuration):
                return {**base, "key": dp.digest([key, configuration]),
                        "mode": "rotation", "configuration": configuration,
                        "env": {"VSAG_DAILY_HGRAPH": json.dumps(configuration)}}

            for configuration in configurations:
                parts = configuration.pop("execution_parts", None)
                unit = hgraph_unit(configuration)
                if parts is not None:
                    if not parts:
                        raise dp.PlanError("Empty HGraph execution parts")
                    unit["execution_parts"] = [hgraph_unit(part) for part in parts]
                extension.append(unit)
        else:
            # Non-adapted tests are indivisible exhaustive groups; never silently sample them.
            target = extension if all("[daily]" in t["tags"].lower() for t in group) else core
            target.append({**base, "key": key, "mode": "rotation" if target is extension else "core"})
    if not tests:
        raise dp.PlanError("Empty binary inventory")
    return core, extension, inventory


def execution_events(logfile, report):
    events = Path(logfile).read_text(errors="replace")
    if Path(report).is_file():
        # Catch2 XML captures streams in OverallResult/StdOut and StdErr.
        tree = ET.parse(report).getroot()
        events += "\n" + "\n".join(node.text or "" for node in tree.iter()
                                  if node.tag in ("StdOut", "StdErr"))
    return events


def phase_diagnostics(path):
    """Keep completed events and the active phase even after an interrupted XML report."""
    if not path.is_file():
        return {}
    try:
        lines = path.read_text(errors="replace").splitlines()
    except OSError as exc:
        return {"phase_trace": path.name, "phase_trace_error": "Cannot read phase trace: " + str(exc)}
    events, active, error = [], [], None
    for line in lines:
        try:
            event = json.loads(line)
            if not isinstance(event, dict) or event.get("event") not in ("start", "end") or not isinstance(event.get("phase"), str):
                raise ValueError("invalid phase event")
            events.append(event)
            if event["event"] == "start":
                active.append(event)
            elif active and active[-1]["phase"] == event["phase"]:
                active.pop()
        except (ValueError, TypeError) as exc:
            error = "Incomplete or malformed phase trace: " + str(exc)
            break
    result = {"phase_trace": path.name, "phase_events": len(events),
              "active_phases": active, "last_phase_event": events[-1] if events else None}
    if error:
        result["phase_trace_error"] = error
    return result


def timeout_has_test_failure(report, log):
    # A terminated Catch2 process may leave a partial XML report. Keep failures
    # written before termination and ignore Catch2's synthetic SIGTERM assertion.
    xml = report.read_text(errors="replace") if report.is_file() else ""
    sanitizer = r"(?:ERROR: (?:Address|Leak|Thread|Memory)Sanitizer|AddressSanitizer:DEADLYSIGNAL|:\d+:\d+: runtime error:)"
    if re.search(sanitizer, log.read_text(errors="replace")) or re.search(sanitizer, xml):
        return True
    termination = "SIGTERM - Termination request signal"
    parser = ET.XMLPullParser(events=("start", "end"))
    parser.feed(xml)
    incomplete_failure = False
    try:
        for event, element in parser.read_events():
            if element.tag in ("Failure", "Exception"):
                return True
            if element.tag == "Expression" and element.get("success") == "false":
                if event == "start":
                    incomplete_failure = True
                else:
                    fatal = element.find("FatalErrorCondition")
                    if fatal is None or (fatal.text or "").strip() != termination:
                        return True
                    incomplete_failure = False
            if (event == "end" and element.tag == "FatalErrorCondition"
                    and (element.text or "").strip() != termination):
                return True
    except ET.ParseError:
        pass  # The last element can be incomplete after a process-group kill.
    return incomplete_failure


def run_unit(unit, number, output, timeout, cancelled, deadline=None):
    directory = output / ("case-%05d" % number)
    directory.mkdir()
    cwd, temporary = directory / "cwd", directory / "tmp"
    cwd.mkdir()
    temporary.mkdir()
    binary = Path(unit["binary"])
    record = {"key": unit["key"], "status": "failed", "seconds": 0, "directory": directory.name}
    try:
        listing_timeout = 120
        timeout_scope = "case"
        if deadline is not None:
            remaining = (deadline - dt.datetime.now(dt.timezone.utc)).total_seconds()
            if remaining <= 0:
                record.update(status="budget_exhausted", error="Execution window exhausted")
                dp.write(directory / "result.json", record)
                return record
            listing_timeout = min(120, max(1, math.floor(remaining)))
        selected = shards.listing(binary, shards.exact_filter([t["name"] for t in unit["tests"]]),
                                  unit["seed"], directory / "selection", listing_timeout, cancelled)
        if Counter(map(shards.case_identity, selected)) != Counter(map(shards.case_identity, unit["tests"])):
            raise dp.PlanError("Exact filter did not select the expected tests")
        if deadline is not None:
            remaining = (deadline - dt.datetime.now(dt.timezone.utc)).total_seconds()
            if remaining <= 0:
                raise dp.PlanError("Execution window exhausted during test listing")
            if remaining <= timeout:
                timeout_scope = "window"
                timeout = max(1, math.floor(remaining))
        report = directory / "report.xml"
        command = ["env", "VSAG_DAILY_EVENTS=1", "VSAG_TEST_SEED=" + str(unit["seed"]),
                   "VSAG_DAILY_PHASE_FILE=" + str(directory / "phases.jsonl")]
        command += [k + "=" + v for k, v in sorted(unit["env"].items())]
        command += [str(binary), shards.exact_filter([t["name"] for t in unit["tests"]]),
                    "--reporter", "xml", "--out", str(report), "--durations", "yes",
                    "--order", "lex", "--rng-seed", str(unit["seed"])]
        log = directory / "output.log"
        record.update(shards.execute(command, cwd, temporary, log, timeout, cancelled))
        if record["status"] == "timeout":
            record["timeout_scope"] = timeout_scope
            if unit.get("mode") == "rotation" and timeout_scope == "case" and timeout_has_test_failure(report, log):
                record["error"] = "Test failure recorded before timeout"
        if record["status"] not in ("timeout", "cancelled", "launch_error"):
            executed, passed, _ = shards.parse_execution_xml(report, unit["tests"])
            record["tests"] = executed
            if any(test["skips"] for test in executed):
                record["status"] = "skipped"
            elif not passed or record["exit_code"] != 0:
                record["status"] = "failed"
            else:
                record["status"] = "passed"
        if record["status"] not in ("timeout", "cancelled", "launch_error"):
            # Log executed generator choices and SECTIONs in the XML, not just top-level names.
            events = execution_events(directory / "output.log", report)
            record["choices_seen"] = sorted(set(line for line in events.splitlines()
                                                 if line.startswith("DAILY_CHOICE ")))
            if unit.get("axes"):
                expected_choices = json.loads(unit["env"]["VSAG_DAILY_CHOICES"])
                if not record["choices_seen"]:
                    raise dp.PlanError("No evidence that the planned generator adapter executed")
                for event in record["choices_seen"]:
                    _, line, index = event.split()
                    if expected_choices.get(line) != int(index):
                        raise dp.PlanError("Executed generator choice differs from plan")
            if "VSAG_DAILY_HGRAPH" in unit["env"]:
                actual = [json.loads(line[len("DAILY_HGRAPH "):]) for line in events.splitlines()
                          if line.startswith("DAILY_HGRAPH ")]
                if not actual or any(value != json.loads(unit["env"]["VSAG_DAILY_HGRAPH"]) for value in actual):
                    raise dp.PlanError("Executed HGraph configuration differs from plan")
    except (dp.PlanError, shards.ShardError, OSError, ValueError, ET.ParseError) as error:
        record["error"] = str(error)
        record["status"] = "failed"
    record.update(phase_diagnostics(directory / "phases.jsonl"))
    dp.write(directory / "result.json", record)
    print(json.dumps({"case": unit["tests"][0]["name"], "key": unit["key"],
                      "status": record["status"], "seconds": record["seconds"]}), flush=True)
    return record


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--context", required=True)
    p.add_argument("--root", default=".")
    p.add_argument("--binary", required=True)
    p.add_argument("--lane", required=True)
    p.add_argument("--environment", required=True, help="Platform, compiler/image, sanitizer and ISA")
    p.add_argument("--profile", choices=["functional", "unit", "unit-coverage", "concurrent", "simd"], required=True)
    p.add_argument("--output", required=True)
    p.add_argument("--workers", type=int, default=2)
    p.add_argument("--timeout", type=int, default=dp.policy()["case_timeout_seconds"])
    p.add_argument("--plan-only", action="store_true")
    p.add_argument("--shard-index", type=int, default=0)
    p.add_argument("--shard-count", type=int, default=1)
    p.add_argument("--core-only", action="store_true")
    args = p.parse_args()
    if args.workers < 1 or args.timeout < 1:
        raise dp.PlanError("Workers and timeout must be positive")
    ctx = dp.validate_context(dp.load(args.context))
    root = Path(args.root).resolve()
    binary = Path(args.binary).resolve()
    if not binary.is_file():
        raise dp.PlanError("Test binary is missing")
    binary.chmod(binary.stat().st_mode | 0o100)
    output = Path(args.output).resolve()
    if output.exists():
        raise dp.PlanError("Use a fresh output directory; do not mix attempts")
    output.mkdir(parents=True)
    cancel = threading.Event()
    for sig in (signal.SIGTERM, signal.SIGINT):
        signal.signal(sig, lambda *_: cancel.set())
    seed = int(dp.digest([ctx["week"], "daily-seed-v1"])[:8], 16) or 1
    window_path = Path(args.context).with_name("window.json")
    deadline = dp.execution_deadline(ctx, dp.load(window_path) if window_path.exists() else None)
    try:
        core, extension, inventory = inventory_units(binary, root, args.profile, output, seed, cancel, deadline)
    except (dp.PlanError, shards.ShardError) as error:
        dp.write(output / "inventory-error.json", {"status": "failed", "error": str(error)})
        raise
    if args.profile == "concurrent":
        core = [u for u in core if any("[concurrent]" in t["tags"].lower() for t in u["tests"])]
        extension = [u for u in extension if any("[concurrent]" in t["tags"].lower() for t in u["tests"])]
    plan = dp.build_plan(ctx, args.environment, core, extension, inventory=inventory, core_only=args.core_only,
                         full_coverage=args.profile == "unit-coverage", profile=args.profile)
    if args.shard_count != 1 or args.shard_index != 0:
        plan = dp.shard_plan(plan, args.shard_index, args.shard_count)
    dp.write(output / "plan.json", plan)
    if args.plan_only:
        return 0
    host_capabilities = detect_host_capabilities()
    records = []
    runnable = []
    for i, unit in enumerate(plan["selected"]):
        exclusion = dp.match_runtime_capability_exclusion(unit, host_capabilities)
        if exclusion is not None:
            record = {"key": unit["key"], "status": "capability_excluded",
                      "seconds": 0.0, "tests": [], "exclusion": exclusion}
            records.append(record)
            print(json.dumps({"case": unit["tests"][0]["name"], "key": unit["key"],
                              "status": record["status"], "seconds": 0.0}), flush=True)
        else:
            runnable.append((i, unit))
    with ThreadPoolExecutor(max_workers=args.workers) as pool:
        pending = [pool.submit(run_unit, u, i, output, args.timeout, cancel, deadline)
                   for i, u in runnable]
        for future in as_completed(pending):
            records.append(future.result())
    result = dp.sealed({"schema_version": 1, "kind": "daily-result", "plan": plan,
                        "lane": args.lane, "host_capabilities": host_capabilities,
                        "records": records})
    dp.write(output / "daily-result.json", result)
    units = {u["key"]: u for u in plan["selected"]}
    blocking = False
    for record in records:
        if dp.advisory_rotation_timeout(plan, args.lane, units[record["key"]], record):
            print(f"::warning::Nightly rotation timed out in {args.lane}: {record['key']}")
        elif record["status"] not in ("passed", "capability_excluded"):
            blocking = True
    return int(blocking)


if __name__ == "__main__":
    try:
        sys.exit(main())
    except (dp.PlanError, shards.ShardError, OSError, ValueError, ET.ParseError) as error:
        print("Daily execution failed: " + str(error), file=sys.stderr)
        sys.exit(1)
