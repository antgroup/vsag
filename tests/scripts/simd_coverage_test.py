#!/usr/bin/env python3

import importlib.util
import json
import os
import re
from pathlib import Path
import shutil
import subprocess
import tempfile
import unittest


ROOT = Path(__file__).resolve().parents[2]
SCRIPT = ROOT / "scripts/coverage/compare_simd_coverage.py"
spec = importlib.util.spec_from_file_location("compare_simd", SCRIPT)
coverage = importlib.util.module_from_spec(spec)
spec.loader.exec_module(coverage)
SOURCE = "src/simd/example.cpp"


class ComparisonTest(unittest.TestCase):
    def test_exact_patch_threshold(self):
        lines = {line: line != 5 for line in range(1, 6)}
        result = coverage.compare({SOURCE: lines}, {SOURCE: lines}, {SOURCE: set(lines)})
        self.assertEqual(result["errors"], [])
        self.assertEqual(result["patch"], {"covered": 4, "measured": 5})

    def test_patch_failure_even_when_scoped_total_improves(self):
        result = coverage.compare({SOURCE: {1: False, 2: False}},
                                  {SOURCE: {1: True, 2: False}}, {SOURCE: {2}})
        self.assertEqual(result["errors"], ["SIMD patch coverage is below 80%"])

    def test_non_regression_uses_unrounded_ratios(self):
        before = {line: line < 10000 for line in range(1, 10001)}
        after = dict(before)
        after[10001] = False
        self.assertIn("SIMD scoped line coverage regressed",
                      coverage.compare({SOURCE: before}, {SOURCE: after}, {})["errors"])

    def test_new_file_is_in_denominator_and_patch(self):
        new = "src/simd/new.cpp"
        result = coverage.compare({SOURCE: {1: True}},
                                  {SOURCE: {1: True}, new: {1: False}}, {new: {1}})
        self.assertEqual(len(result["errors"]), 2)
        self.assertEqual(result["new_files"], [new])

    def test_unmeasured_new_file_fails(self):
        result = coverage.compare({SOURCE: {1: True}}, {SOURCE: {1: True}},
                                  {"src/simd/new.h": {1}})
        self.assertIn("Unmeasured changed file", result["errors"][0])

    def test_declaration_only_changed_header_is_not_an_error(self):
        header = "src/simd/declarations.h"
        result = coverage.compare({SOURCE: {1: True}}, {SOURCE: {1: True}},
                                  {header: {1}}, (), [header])
        self.assertEqual(result["errors"], [])
        self.assertEqual(result["declaration_only"], [header])

    def test_executable_code_detection_keeps_the_gate_fail_closed(self):
        declarations = ("#include <cstdint>\n"
                        "#define DECLARE(ns)          \\\n"
                        "    namespace ns {               \\\n"
                        "    void Run(int value);         \\\n"
                        "    }\n"
                        "namespace vsag {\n"
                        "DECLARE(generic)\n"
                        "using RunType = void (*)(int value);\n"
                        "extern RunType Run;\n"
                        "}  // namespace vsag\n")
        self.assertFalse(coverage.defines_executable_code(declarations))
        for definition in ("void Run(int value) {\n    (void)value;\n}\n",
                           "auto Run(int value) const\n    -> int {\n    return value;\n}\n",
                           "void Run(int value)\n{\n    (void)value;\n}\n"):
            with self.subTest(definition=definition):
                self.assertTrue(coverage.defines_executable_code(definition))

    def test_unmeasurable_helper_skips_only_headers_without_code(self):
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            (root / "src/simd").mkdir(parents=True)
            (root / "src/simd/declarations.h").write_text("void Run(int value);\n")
            (root / "src/simd/measured.h").write_text("inline int Run() {\n    return 1;\n}\n")
            (root / "src/simd/missing.cpp").write_text("void Run(int value) {\n    (void)value;\n}\n")
            changes = {"src/simd/declarations.h": {1},
                       "src/simd/measured.h": {1},
                       "src/simd/missing.cpp": {1}}
            self.assertEqual(coverage.unmeasurable_changes(root, changes, {}),
                             {"src/simd/declarations.h"})

    def test_unavailable_step_is_excluded_from_patch_and_totals(self):
        step = "src/simd/avx512.cpp"
        base = {SOURCE: {1: True}, step: {1: False, 2: False}}
        head = {SOURCE: {1: True}, step: {1: False, 2: False}}
        result = coverage.compare(base, head, {step: {1}}, unavailable=[step])
        self.assertEqual(result["errors"], [])
        self.assertEqual(result["isa_unavailable"], [step])
        self.assertEqual(result["patch"], {"covered": 0, "measured": 0})
        self.assertEqual(result["base"], {"covered": 1, "measured": 1})
        self.assertEqual(result["head"], {"covered": 1, "measured": 1})

    def test_unavailable_step_does_not_trip_the_regression_gate(self):
        step = "src/simd/avx512.cpp"
        base = {SOURCE: {1: True}, step: {1: True, 2: True}}
        head = {SOURCE: {1: True}, step: {1: False, 2: False}}
        self.assertIn("SIMD scoped line coverage regressed",
                      coverage.compare(base, head, {})["errors"])
        self.assertEqual(coverage.compare(base, head, {}, unavailable=[step])["errors"], [])

    def test_runner_without_avx512_marks_only_its_steps_unavailable(self):
        with tempfile.TemporaryDirectory() as temp:
            log = Path(temp) / "head.log"
            log.write_text("cpu sse >> dist_support:Y + platform:Y = using:Y\n"
                           "cpu avx >> dist_support:Y + platform:Y = using:Y\n"
                           "cpu avx2 >> dist_support:Y + platform:Y = using:Y\n"
                           "cpu avxvnni >> dist_support:Y + platform:N = using:N\n"
                           "\x1b[0mcpu avx512f >> dist_support:Y + platform:N = using:N\n"
                           "cpu avx512vnni >> dist_support:Y + platform:N = using:N\n"
                           "cpu avx512vpopcntdq >> dist_support:Y + platform:N = using:N\n"
                           "cpu neon >> dist_support:N + platform:N = using:N\n"
                           "cpu neondotprod >> dist_support:N + platform:N = using:N\n"
                           "cpu sve >> dist_support:N + platform:N = using:N\n")
            self.assertEqual(coverage.unavailable_isa_files(log),
                             {"src/simd/amx.cpp", "src/simd/avx512.cpp",
                              "src/simd/avx512_mci_packed_filter.cpp",
                              "src/simd/avx512vpopcntdq.cpp",
                              "src/simd/pipnn_sq8_avx_vnni.cpp",
                              "src/simd/pipnn_sq8_avx512.cpp",
                              "src/simd/pipnn_sq8_avx512_vnni.cpp",
                              "src/simd/d2_avx512_vnni.cpp",
                              "src/simd/neon.cpp", "src/simd/pipnn_sq8_neon.cpp",
                              "src/simd/pipnn_sq8_neon_dotprod.cpp",
                              "src/simd/sve.cpp"})

    def test_packed_filter_steps_follow_their_own_instruction_set(self):
        # Each ISA-specific packed filter step is only measurable where the
        # runner enables the set it is compiled for; a runner without AVX2 must
        # not be asked to cover the AVX2 step either.
        with tempfile.TemporaryDirectory() as temp:
            log = Path(temp) / "head.log"
            log.write_text("cpu sse >> dist_support:Y + platform:Y = using:Y\n"
                           "cpu avx >> dist_support:Y + platform:Y = using:Y\n"
                           "cpu avx2 >> dist_support:Y + platform:Y = using:Y\n"
                           "cpu avx512f >> dist_support:Y + platform:Y = using:Y\n"
                           "cpu avx512dq >> dist_support:Y + platform:Y = using:Y\n"
                           "cpu avx512bw >> dist_support:Y + platform:Y = using:Y\n"
                           "cpu avx512vl >> dist_support:Y + platform:Y = using:Y\n")
            self.assertNotIn("src/simd/avx2_mci_packed_filter.cpp",
                             coverage.unavailable_isa_files(log))
            self.assertNotIn("src/simd/avx512_mci_packed_filter.cpp",
                             coverage.unavailable_isa_files(log))

            # Dropping AVX2 also hides the AVX2 step, but keeps the AVX512 one.
            log.write_text("cpu avx >> dist_support:Y + platform:Y = using:Y\n"
                           "cpu avx2 >> dist_support:Y + platform:N = using:N\n"
                           "cpu avx512f >> dist_support:Y + platform:Y = using:Y\n"
                           "cpu avx512dq >> dist_support:Y + platform:Y = using:Y\n"
                           "cpu avx512bw >> dist_support:Y + platform:Y = using:Y\n"
                           "cpu avx512vl >> dist_support:Y + platform:Y = using:Y\n")
            self.assertIn("src/simd/avx2_mci_packed_filter.cpp",
                          coverage.unavailable_isa_files(log))
            self.assertNotIn("src/simd/avx512_mci_packed_filter.cpp",
                             coverage.unavailable_isa_files(log))

            # The AVX512 step is built with dq/bw/vl as well, so any of them
            # missing makes it unmeasurable.
            for missing in ("avx512dq", "avx512bw", "avx512vl"):
                flags = {key: "Y" for key in ("avx512f", "avx512dq", "avx512bw", "avx512vl")}
                flags[missing] = "N"
                log.write_text("".join(
                    f"cpu {key} >> dist_support:Y + platform:{value} = using:{value}\n"
                    for key, value in flags.items()))
                with self.subTest(missing=missing):
                    self.assertIn("src/simd/avx512_mci_packed_filter.cpp",
                                  coverage.unavailable_isa_files(log))

    def test_registered_isa_steps_exist(self):
        # A stale entry would silently exempt a file that no longer exists.
        for paths in coverage.ISA_IMPLEMENTATIONS.values():
            for path in paths:
                self.assertTrue((ROOT / path).is_file(), path)
        for path in coverage.ISA_REQUIREMENTS:
            self.assertTrue((ROOT / path).is_file(), path)
        for path in ("src/simd/avx2_mci_packed_filter.cpp",
                     "src/simd/avx512_mci_packed_filter.cpp"):
            self.assertIn(path, coverage.ISA_REQUIREMENTS)
            self.assertTrue(any(path in paths
                                for paths in coverage.ISA_IMPLEMENTATIONS.values()))

    def test_runner_with_avx512_without_vnni_gates_only_vnni_steps(self):
        with tempfile.TemporaryDirectory() as temp:
            log = Path(temp) / "head.log"
            log.write_text("cpu sse >> dist_support:Y + platform:Y = using:Y\n"
                           "cpu avx >> dist_support:Y + platform:Y = using:Y\n"
                           "cpu avx2 >> dist_support:Y + platform:Y = using:Y\n"
                           "cpu avxvnni >> dist_support:Y + platform:N = using:N\n"
                           "cpu avx512f >> dist_support:Y + platform:Y = using:Y\n"
                           "cpu avx512dq >> dist_support:Y + platform:Y = using:Y\n"
                           "cpu avx512bw >> dist_support:Y + platform:Y = using:Y\n"
                           "cpu avx512vl >> dist_support:Y + platform:Y = using:Y\n"
                           "cpu avx512vnni >> dist_support:Y + platform:N = using:N\n"
                           "cpu avx512vpopcntdq >> dist_support:Y + platform:N = using:N\n"
                           "cpu neon >> dist_support:N + platform:N = using:N\n"
                           "cpu neondotprod >> dist_support:N + platform:N = using:N\n"
                           "cpu sve >> dist_support:N + platform:N = using:N\n")
            self.assertEqual(coverage.unavailable_isa_files(log),
                             {"src/simd/avx512vpopcntdq.cpp",
                              "src/simd/pipnn_sq8_avx_vnni.cpp",
                              "src/simd/pipnn_sq8_avx512_vnni.cpp",
                              "src/simd/d2_avx512_vnni.cpp",
                              "src/simd/neon.cpp", "src/simd/pipnn_sq8_neon.cpp",
                              "src/simd/pipnn_sq8_neon_dotprod.cpp",
                              "src/simd/sve.cpp"})

    def test_runner_without_amx_marks_the_amx_step_unavailable(self):
        with tempfile.TemporaryDirectory() as temp:
            log = Path(temp) / "head.log"
            log.write_text("cpu avx512f >> dist_support:Y + platform:Y = using:Y\n"
                           "cpu amx >> dist_support:Y + platform:N = using:N\n")
            self.assertIn("src/simd/amx.cpp", coverage.unavailable_isa_files(log))

            # A log that never mentions amx keeps the stricter behaviour.
            log.write_text("cpu avx512f >> dist_support:Y + platform:Y = using:Y\n")
            self.assertNotIn("src/simd/amx.cpp", coverage.unavailable_isa_files(log))

            # The step also needs avx512f, which its kernels are built on.
            log.write_text("cpu avx512f >> dist_support:N + platform:N = using:N\n"
                           "cpu amx >> dist_support:Y + platform:Y = using:Y\n")
            self.assertIn("src/simd/amx.cpp", coverage.unavailable_isa_files(log))

            log.write_text("cpu avx512f >> dist_support:Y + platform:Y = using:Y\n"
                           "cpu amx >> dist_support:Y + platform:Y = using:Y\n")
            self.assertNotIn("src/simd/amx.cpp", coverage.unavailable_isa_files(log))

    def test_runner_with_every_step_enabled_marks_nothing_unavailable(self):
        with tempfile.TemporaryDirectory() as temp:
            log = Path(temp) / "head.log"
            log.write_text("cpu sse >> dist_support:Y + platform:Y = using:Y\n"
                           "cpu avx >> dist_support:Y + platform:Y = using:Y\n"
                           "cpu avx2 >> dist_support:Y + platform:Y = using:Y\n"
                           "cpu avx512f >> dist_support:Y + platform:Y = using:Y\n"
                           "cpu avx512vpopcntdq >> dist_support:Y + platform:Y = using:Y\n")
            self.assertEqual(coverage.unavailable_isa_files(log), set())

    def test_missing_or_bannerless_log_keeps_every_step_gated(self):
        with tempfile.TemporaryDirectory() as temp:
            self.assertEqual(coverage.unavailable_isa_files(Path(temp) / "absent.log"), set())
            blank = Path(temp) / "blank.log"
            blank.write_text("All tests passed\n")
            self.assertEqual(coverage.unavailable_isa_files(blank), set())

    def test_only_actual_deletions_can_disappear(self):
        other = "src/simd/other.cpp"
        base = {SOURCE: {1: True}, other: {1: True}}
        head = {other: {1: True}}
        self.assertTrue(coverage.compare(base, head, {SOURCE: set()})["errors"])
        self.assertFalse(coverage.compare(base, head, {SOURCE: set()}, [SOURCE])["errors"])

    def test_no_measured_patch_is_not_100_percent(self):
        result = coverage.compare({SOURCE: {1: True}}, {SOURCE: {1: True}}, {SOURCE: {2}})
        self.assertEqual(result["patch"], {"covered": 0, "measured": 0})

    def test_unsupported_scope_is_explicit(self):
        result = coverage.compare({SOURCE: {1: True}}, {SOURCE: {1: True}},
                                  {"src/algorithm/new.cpp": {1}})
        self.assertEqual(result["unsupported"], ["src/algorithm/new.cpp"])

    def test_trace_deduplicates_instantiations_and_excludes_other_scopes(self):
        with tempfile.TemporaryDirectory() as temp:
            path = Path(temp) / "trace.info"
            path.write_text(f"SF:{SOURCE}\nDA:1,0\nend_of_record\n"
                            f"SF:{SOURCE}\nDA:1,2\nend_of_record\n"
                            "SF:src/other.cpp\nDA:1,3\nend_of_record\n")
            self.assertEqual(coverage.read_trace(path), {SOURCE: {1: True}})

    def test_missing_empty_and_invalid_traces_fail(self):
        with tempfile.TemporaryDirectory() as temp:
            path = Path(temp) / "trace.info"
            with self.assertRaises(OSError):
                coverage.read_trace(path)
            for content in ("", "SF:/tmp/source.cpp\n", "SF:src/../bad.cpp\n",
                            "DA:1,3\n", f"SF:{SOURCE}\nDA:1,-1\n"):
                path.write_text(content)
                with self.assertRaises(ValueError):
                    coverage.read_trace(path)

    def test_git_diff_new_renamed_deleted_and_spaced_files(self):
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            def git(*args):
                return coverage.git(root, *args).decode().strip()
            git("init", "-q")
            git("config", "user.name", "Test")
            git("config", "user.email", "test@example.com")
            old = root / SOURCE
            old.parent.mkdir(parents=True)
            old.write_text("old\n")
            git("add", ".")
            git("commit", "-qm", "base")
            base = git("rev-parse", "HEAD")
            new = old.with_name("new file.cpp")
            old.rename(new)
            new.write_text("new\nsecond\n")
            git("add", "-A")
            git("commit", "-qm", "head")
            result = coverage.changed_lines(root, base, "HEAD")
            self.assertEqual(result, {SOURCE: set(), "src/simd/new file.cpp": {1, 2}})

    def test_metadata_mismatch_and_missing_baseline_fail_closed(self):
        with tempfile.TemporaryDirectory() as temp:
            reports = Path(temp)
            for metadata in (None, {"sha": "wrong", "profile": coverage.PROFILE}):
                if metadata:
                    (reports / "base.json").write_text(json.dumps(metadata))
                result = subprocess.run(["python3", str(SCRIPT), "--root", str(ROOT),
                                         "--base", "base", "--head", "head", "--reports", temp],
                                        capture_output=True)
                self.assertEqual(result.returncode, 1)
                self.assertIn("No passing coverage result", (reports / "summary.md").read_text())

    def test_cli_writes_a_scoped_result_for_real_git_revisions(self):
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            def git(*args):
                return coverage.git(root, *args).decode().strip()
            git("init", "-q")
            git("config", "user.name", "Test")
            git("config", "user.email", "test@example.com")
            source = root / SOURCE
            source.parent.mkdir(parents=True)
            source.write_text("before\n")
            git("add", ".")
            git("commit", "-qm", "base")
            base = git("rev-parse", "HEAD")
            source.write_text("after\n")
            git("add", ".")
            git("commit", "-qm", "head")
            head = git("rev-parse", "HEAD")
            reports = root / "reports"
            reports.mkdir()
            for role, sha in (("base", base), ("head", head)):
                (reports / f"{role}.json").write_text(json.dumps({"sha": sha, "profile": coverage.PROFILE}))
                (reports / f"{role}.info").write_text(f"SF:{SOURCE}\nDA:1,1\nend_of_record\n")
            result = subprocess.run(["python3", str(SCRIPT), "--root", str(root),
                                     "--base", base, "--head", head, "--reports", str(reports)],
                                    capture_output=True)
            self.assertEqual(result.returncode, 0, result.stderr)
            data = json.loads((reports / "result.json").read_text())
            self.assertEqual(data["patch"], {"covered": 1, "measured": 1})
            self.assertIn("not full-project", (reports / "summary.md").read_text())

    def test_dependency_changes_stop_before_running_base_code(self):
        # OpenBLAS changes must not hide simultaneous shared-source changes.
        for path in ("extern/fmt/fmt.cmake", ".github/actions/prepare-fetchcontent/action.yml"):
            for operation in ("modify", "delete", "add"):
                with self.subTest(path=path, operation=operation), tempfile.TemporaryDirectory() as temp:
                    root = Path(temp)
                    def git(*args):
                        return coverage.git(root, *args).decode().strip()
                    git("init", "-q")
                    git("config", "user.name", "Test")
                    git("config", "user.email", "test@example.com")
                    openblas = root / "extern/openblas/openblas.cmake"
                    openblas.parent.mkdir(parents=True)
                    openblas.write_text("before\n")
                    dependency = root / path
                    dependency.parent.mkdir(parents=True, exist_ok=True)
                    if operation != "add":
                        dependency.write_text("before\n")
                    git("add", ".")
                    git("commit", "-qm", "base")
                    base = git("rev-parse", "HEAD")
                    openblas.write_text("after\n")
                    if operation == "delete":
                        dependency.unlink()
                    else:
                        dependency.write_text("after\n")
                    git("add", "-A")
                    git("commit", "-qm", "head")
                    result = subprocess.run(["bash", str(ROOT / "scripts/coverage/run_simd_coverage.sh"),
                                             base, git("rev-parse", "HEAD")], cwd=root,
                                            capture_output=True, text=True)
                    self.assertEqual(result.returncode, 1)
                    self.assertFalse((root / "simd-base").exists())
                    self.assertIn("dependency definitions differ", result.stderr)
                    self.assertIn("dependency definitions differ", (root / "simd-coverage/summary.md").read_text())

    def test_removed_unreferenced_pybind11_does_not_block_comparison(self):
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            def git(*args):
                return coverage.git(root, *args).decode().strip()
            git("init", "-q")
            git("config", "user.name", "Test")
            git("config", "user.email", "test@example.com")
            pybind = root / "extern/pybind11/pybind11.cmake"
            pybind.parent.mkdir(parents=True)
            pybind.write_text("before\n")
            (root / "extern/other.cmake").write_text("same\n")
            git("add", ".")
            git("commit", "-qm", "base")
            base = git("rev-parse", "HEAD")
            pybind.unlink()
            git("add", "-A")
            git("commit", "-qm", "head")
            head = git("rev-parse", "HEAD")
            run = lambda: subprocess.run(["bash", str(ROOT / "scripts/coverage/run_simd_coverage.sh"),
                                          base, head], cwd=root, capture_output=True)
            run()
            summary = root / "simd-coverage/summary.md"
            self.assertFalse(summary.exists() and "dependency definitions differ" in summary.read_text())
            (root / "extern/other.cmake").write_text("changed\n")
            git("commit", "-qam", "head2")
            head = git("rev-parse", "HEAD")
            self.assertEqual(run().returncode, 1)
            self.assertIn("dependency definitions differ", summary.read_text())

    def test_workflow_triggers_for_build_inputs_but_not_unrelated_paths(self):
        workflow = (ROOT / ".github/workflows/pr-ci-community.yml").read_text()
        patterns = json.loads((ROOT / "scripts/ci/checks_paths.json").read_text())["simd"]

        def triggers(path):
            # The workflow uses literal paths, ** and **/ only. The latter
            # matches zero or more directories, including src/CMakeLists.txt.
            for pattern in patterns:
                expression = re.escape(pattern).replace(r"\*\*/", "(?:.*/)?")
                expression = expression.replace(r"\*\*", ".*")
                if re.fullmatch(expression, path):
                    return True
            return False

        for path in (
            "src/simd/fp32_simd.cpp", "src/simd/fp32_simd_test.cpp",
            "Makefile", "CMakeLists.txt", "cmake/VSAGCompilerConfig.cmake",
            "cmake/VSAGThirdPartyOverride.cmake", "cmake/CheckSIMDCompilerFlag.cmake",
            "cmake/GenerateVersionHeader.cmake", "cmake/vsagConfig.cmake.in",
            "src/CMakeLists.txt", "src/quantization/CMakeLists.txt",
            "src/impl/blas/CMakeLists.txt", "src/version.h.in",
            "tests/CMakeLists.txt", "tests/test_main.cpp",
            "tests/fixtures/CMakeLists.txt", "tests/fixtures/unittest.h",
            "tests/fixtures/framework/CMakeLists.txt",
            "extern/catch2/catch2.cmake", "extern/antlr4/antlr4.cmake",
            ".github/actions/prepare-fetchcontent/action.yml",
            ".github/workflows/pr-ci.yml",
            ".github/workflows/pr-ci-community.yml",
            "scripts/coverage/verify_cpp_coverage.py",
            "tests/scripts/simd_coverage_test.py",
            "tests/scripts/pr_simd_merge_base_test.py",
        ):
            with self.subTest(path=path):
                self.assertTrue(triggers(path))
        for path in (
            "README.md", "docs/docs/en/src/development/testing.md",
            "src/algorithm/hnswlib/hnswalg.cpp", "src/impl/diskann.cpp",
            "tests/test_index.cpp", "python/setup.py", "examples/cpp/CMakeLists.txt",
            "tools/CMakeLists.txt", "scripts/testing/test_parallel_bg.sh",
            ".github/actions/setup-cache/action.yml", ".github/workflows/release.yml",
        ):
            with self.subTest(path=path):
                self.assertFalse(triggers(path))

    def assert_simd_workflow_unprivileged(self, source):
        # Keep the actual trigger/permissions header; only unrelated jobs are
        # excluded because Community legitimately caches other build products.
        header = source.split("\njobs:", 1)[0]
        job = re.search(r"(?ms)^  simd-coverage:\n.*?(?=^  [\w-]+:\n|\Z)", source)
        self.assertIsNotNone(job)
        workflow = header + "\n" + job.group()
        self.assertNotRegex(workflow, r"(?m)^\s*(?:contents|id-token):\s*write\b")
        self.assertNotRegex(workflow, r"(?m)^\s*permissions:\s*write-all\b")
        for forbidden in ("pull_request_target", "workflow_run", "secrets.", "actions/cache",
                          "ccache-action", "codecov-action", "id-token: write"):
            self.assertNotIn(forbidden, workflow)
        for required in ("contents: read", "persist-credentials: false", "timeout-minutes: 90",
                         "github.event.pull_request.head.sha", "github.sha",
                         'rev-parse --verify "${HEAD_SHA}^1"',
                         'rev-parse --verify "${HEAD_SHA}^2"',
                         'git -c safe.directory="$(pwd -P)"'):
            self.assertIn(required, workflow)
    def test_workflow_has_no_privileged_pr_or_cache_upload_path(self):
        workflow = (ROOT / ".github/workflows/pr-ci-community.yml").read_text()
        self.assert_simd_workflow_unprivileged(workflow)
        runner = (ROOT / "scripts/coverage/run_simd_coverage.sh").read_text()
        self.assertIn("COMPILE_JOBS=4", runner)
        self.assertIn("timeout 15m", runner)
        self.assertNotIn("--allow-running-no-tests", runner)

    def test_module_build_preserves_coverage_configuration(self):
        args = ["make", "-n", "COMPILE_JOBS=4", "CMAKE_GENERATOR=Ninja"]
        full = subprocess.check_output(args + ["cov"], cwd=ROOT, text=True).splitlines()
        scoped = subprocess.check_output(
            args + ["-f", "Makefile", "-f", "scripts/coverage/simd_coverage.mk", "cov-simd"],
            cwd=ROOT, text=True).splitlines()
        self.assertEqual(full[0], scoped[0].split(" -DCMAKE_PROJECT_VSAG_INCLUDE=", 1)[0])
        self.assertIn("simd_coverage.cmake", scoped[0])
        self.assertEqual(len(scoped), 2)
        self.assertIn("--target unittests_simd --parallel 4", scoped[1])
        self.assertNotIn("--target", full[1])
        runner = (ROOT / "scripts/coverage/run_simd_coverage.sh").read_text()
        self.assertIn("timeout 15m ./build/tests/unittests_simd '[simd]~[!benchmark]' --rng-seed 424242 --order lex", runner)
        self.assertIn('export CCACHE_DISABLE=1', runner)

    def test_simd_tags_outside_module_remain_in_coverage_target(self):
        outside = set()
        for directory in (ROOT / "src", ROOT / "tests"):
            for source in directory.rglob("*.cpp"):
                relative = source.relative_to(ROOT).as_posix()
                if "[simd]" in source.read_text() and not relative.startswith("src/simd/"):
                    outside.add(relative)
        self.assertEqual(outside, {
            "src/quantization/scalar_quantization/local_scalar_quantizer_test.cpp"})
        overlay = (ROOT / "scripts/coverage/simd_coverage.cmake").read_text()
        for relative in outside:
            self.assertIn(relative, overlay)
        self.assertIn('add_library (vsag_simd_coverage_reference OBJECT "${local_sq_tests}")', overlay)
        self.assertIn('target_link_libraries (vsag_simd_coverage_reference PRIVATE unittest_deps)', overlay)

    def test_cmake_overlay_completes_only_the_scoped_target(self):
        overlay = ROOT / "scripts/coverage/simd_coverage.cmake"
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            (root / "main.cpp").write_text("int main() { return 0; }\n")
            (root / "CMakeLists.txt").write_text(
                "cmake_minimum_required(VERSION 3.19)\nproject(VSAG LANGUAGES CXX)\n"
                "add_executable(unittests_simd main.cpp)\n"
                "add_executable(unittests main.cpp)\n"
                "add_library(unittest_deps INTERFACE)\n"
                "add_library(coverage_config INTERFACE)\n"
                "target_compile_options(coverage_config INTERFACE --coverage)\n"
                "target_link_libraries(unittests_simd PRIVATE coverage_config)\n"
                'file(GENERATE OUTPUT "${CMAKE_BINARY_DIR}/scoped.txt" '
                'CONTENT "$<TARGET_PROPERTY:unittests_simd,SOURCES>")\n'
                'file(GENERATE OUTPUT "${CMAKE_BINARY_DIR}/full.txt" '
                'CONTENT "$<TARGET_PROPERTY:unittests,SOURCES>")\n')
            local_sq = root / "src/quantization/scalar_quantization/local_scalar_quantizer_test.cpp"
            for has_local_sq in (False, True):
                if has_local_sq:
                    local_sq.parent.mkdir(parents=True)
                    local_sq.write_text("// fixture\n")
                build = root / str(has_local_sq)
                result = subprocess.run(
                    ["cmake", "-S", str(root), "-B", str(build),
                     "-DCMAKE_PROJECT_VSAG_INCLUDE=" + str(overlay),
                     "-DCMAKE_EXPORT_COMPILE_COMMANDS=ON"],
                    text=True, capture_output=True)
                self.assertEqual(result.returncode, 0, result.stdout + result.stderr)
                sources = (build / "scoped.txt").read_text().split(";")
                self.assertIn(str(ROOT / "scripts/coverage/simd_coverage_init.cpp"), sources)
                self.assertEqual(any("local_scalar_quantizer_test.cpp.o" in source for source in sources), has_local_sq)
                self.assertEqual((build / "full.txt").read_text(), "main.cpp")
                commands = json.loads((build / "compile_commands.json").read_text())
                if has_local_sq:
                    reference = [row for row in commands if row["file"] == str(local_sq)]
                    self.assertEqual(len(reference), 1)
                    self.assertNotIn("--coverage", reference[0]["command"])

    def test_security_guard_rejects_real_permission_mutations(self):
        source = (ROOT / ".github/workflows/pr-ci-community.yml").read_text()
        mutations = [
            source.replace("  contents: read", "  contents: write", 1),
            source.replace("permissions:\n", "permissions:\n  id-token: write\n", 1),
            source.replace("permissions:\n  contents: read\n  pull-requests: read", "permissions: write-all", 1),
            source.replace("  simd-coverage:\n", "  simd-coverage:\n    permissions:\n      contents: write\n", 1),
            source.replace("  simd-coverage:\n", "  simd-coverage:\n    permissions:\n      id-token: write\n", 1),
        ]
        for index, mutated in enumerate(mutations):
            with self.subTest(mutation=index):
                self.assertNotEqual(mutated, source)
                with self.assertRaises(AssertionError):
                    self.assert_simd_workflow_unprivileged(mutated)

    def test_runner_compares_distinct_revisions_with_container_ownership(self):
        # Exercise real Git/worktrees, metadata, instrumentation verification and
        # comparison. Only the expensive build, test executable and collector are
        # fixtures; this is orchestration coverage, not production C++ coverage.
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            def git(*args):
                return coverage.git(root, *args).decode().strip()
            git("init", "-q")
            git("config", "user.name", "Test")
            git("config", "user.email", "test@example.com")
            scripts = root / "scripts/coverage"
            scripts.mkdir(parents=True)
            for name in ("run_simd_coverage.sh", "compare_simd_coverage.py",
                         "verify_cpp_coverage.py", "simd_coverage.mk", "simd_coverage.cmake", "simd_coverage_init.cpp"):
                shutil.copyfile(ROOT / "scripts/coverage" / name, scripts / name)
            source = root / SOURCE
            source.parent.mkdir(parents=True)
            source.write_text("before\n")
            openblas = root / "extern/openblas/openblas.cmake"
            openblas.parent.mkdir(parents=True)
            openblas.write_text("bundled build before\n")
            (root / "Makefile").write_text("DEBUG_BUILD_DIR=./build/\nVSAG_CMAKE_ARGS=$(EXTRA_DEFINED)\ncov:\n\tpython3 fixture.py\n")
            (root / "fixture.py").write_text(
                "import json\nfrom pathlib import Path\n"
                "root = Path.cwd()\n"
                "assert not (root / 'build').exists()\n"
                "(root / 'build/tests').mkdir(parents=True)\n"
                "binary = root / 'build/tests/unittests_simd'\n"
                "binary.write_text('#!/bin/sh\\ngit rev-parse --verify HEAD\\n')\n"
                "binary.chmod(0o755)\n"
                "(root / 'build/compile_commands.json').write_text(json.dumps([\n"
                f"    {{'file': '{SOURCE}', 'directory': str(root),\n"
                "     'arguments': ['c++', '--coverage']}] ))\n")
            tools = root / "fixture-bin"
            tools.mkdir()
            cmake = tools / "cmake"
            cmake.write_text("#!/bin/sh\ncase \"$*\" in\n"
                             "  *--build*) [ \"$*\" = \"--build ./build/ --target unittests_simd --parallel 4\" ] || exit 91; python3 fixture.py ;;\n"
                             "  *) case \"$*\" in *-DVSAG_USE_SYSTEM_OPENBLAS=ON*) ;; *) exit 92 ;; esac ;;\n"
                             "esac\n")
            cmake.chmod(0o755)
            # The fixture executable exits immediately; validate the production
            # timeout/filter/seed arguments without requiring GNU timeout on macOS.
            timeout = tools / "timeout"
            timeout.write_text("#!/bin/sh\n"
                               "[ \"$*\" = \"15m ./build/tests/unittests_simd [simd]~[!benchmark] --rng-seed 424242 --order lex\" ] || exit 93\n"
                               "shift\nexec \"$@\"\n")
            timeout.chmod(0o755)
            (scripts / "collect_cpp_coverage.sh").write_text(
                "mkdir coverage\n"
                f"printf 'SF:{SOURCE}\\nDA:1,1\\nend_of_record\\n' > coverage/coverage.info\n")
            git("add", ".")
            git("commit", "-qm", "base")
            base = git("rev-parse", "HEAD")
            source.write_text("after\n")
            openblas.write_text("bundled build after\n")
            git("add", ".")
            git("commit", "-qm", "head")
            head = git("rev-parse", "HEAD")
            env = dict(os.environ, PATH=str(tools) + os.pathsep + os.environ["PATH"],
                       GIT_TEST_ASSUME_DIFFERENT_OWNER="1",
                       GIT_CONFIG_COUNT="1", GIT_CONFIG_KEY_0="safe.directory",
                       GIT_CONFIG_VALUE_0="")
            untrusted = subprocess.run(["git", "diff", "--quiet", base, head, "--", "extern"],
                                       cwd=root, env=env, capture_output=True)
            self.assertNotEqual(untrusted.returncode, 0)
            result = subprocess.run(["bash", str(scripts / "run_simd_coverage.sh"), base, head],
                                    cwd=root, env=env, capture_output=True, text=True)
            self.assertEqual(result.returncode, 0, result.stdout + result.stderr)
            data = json.loads((root / "simd-coverage/result.json").read_text())
            self.assertEqual((data["base_sha"], data["head_sha"]), (base, head))
            self.assertEqual(data["patch"], {"covered": 1, "measured": 1})
            for role in ("base", "head"):
                self.assertEqual(data[role], {"covered": 1, "measured": 1})
                self.assertFalse((root / f"simd-{role}").exists())
            invalid = subprocess.run(["bash", str(scripts / "run_simd_coverage.sh"),
                                      "missing-revision", head], cwd=root, env=env,
                                     capture_output=True)
            self.assertNotEqual(invalid.returncode, 0)
            summary = (root / "simd-coverage/summary.md").read_text()
            self.assertIn("repository or revision validation failed", summary)
            self.assertNotIn("dependency definitions differ", summary)


if __name__ == "__main__":
    unittest.main()
