#!/usr/bin/env python3
"""Unit tests for scripts/ci/pr_test_counts.py and compatibility count export."""

import json
import os
import pathlib
import stat
import subprocess
import sys
import tempfile
import unittest

ROOT = pathlib.Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "scripts" / "ci"))
import pr_test_counts as mod  # noqa: E402

HEAD_SHA = "a" * 40
RUN_ID = "123456"
RUN_ATTEMPT = "2"


class PrTestCountsParserTests(unittest.TestCase):
    def test_parse_catch2_all_passed_skipped_and_failed(self):
        text = "\n".join([
            "All tests passed (1024 assertions in 42 test cases)",
            "All tests passed (1 assertion in 1 test case)",
            "No tests ran",
            "test cases: 10 | 7 passed | 1 failed | 2 skipped",
        ])
        res = mod.parse_catch2_text(text)
        self.assertTrue(res["available"])
        self.assertEqual(res["runs"], 4)
        self.assertEqual(res["passed"], 50)
        self.assertEqual(res["failed"], 1)
        self.assertEqual(res["skipped"], 2)
        self.assertEqual(res["total"], 53)

    def test_parse_catch2_abort_on_failure_marks_unavailable_and_extracts_case(self):
        text = "\n".join([
            "-------------------------------------------------------------------------------",
            "HGraph basic search fails",
            "-------------------------------------------------------------------------------",
            "/workspace/src/algorithm/hgraph/hgraph_test.cpp:42",
            "...............................................................................",
            "",
            "/workspace/src/algorithm/hgraph/hgraph_test.cpp:45: FAILED:",
            "  REQUIRE( 1 == 2 )",
            "test cases: 3 | 2 passed | 1 failed",
        ])
        res = mod.parse_catch2_text(text, abort_on_failure=True)
        self.assertFalse(res["available"])
        self.assertIsNone(res["total"])
        self.assertEqual(res["failed_cases"], ["HGraph basic search fails"])

    def test_parse_catch2_multiline_section_failure_header(self):
        text = "\n".join([
            "-------------------------------------------------------------------------------",
            "PruningStrategy basic test",
            "  outer section",
            "    inner section",
            "-------------------------------------------------------------------------------",
            "/workspace/src/impl/pruning_strategy_test.cpp:85",
            "...............................................................................",
            "",
            "/workspace/src/impl/pruning_strategy_test.cpp:91: FAILED:",
            "  REQUIRE( ok )",
            "test cases: 4 | 3 passed | 1 failed",
        ])
        res = mod.parse_catch2_text(text)
        self.assertTrue(res["available"])
        self.assertEqual((res["passed"], res["failed"], res["total"]), (3, 1, 4))
        self.assertEqual(res["failed_cases"], ["PruningStrategy basic test"])

    def test_parse_catch2_excludes_warn_skip_and_mayfail_headers(self):
        text = "\n".join([
            "-------------------------------------------------------------------------------",
            "SINDI memory comparison",
            "-------------------------------------------------------------------------------",
            "/workspace/src/impl/sindi_test.cpp:120",
            "...............................................................................",
            "",
            "/workspace/src/impl/sindi_test.cpp:125: warning:",
            "  memory usage differed slightly",
            "",
            "-------------------------------------------------------------------------------",
            "ASan-only allocator check",
            "-------------------------------------------------------------------------------",
            "/workspace/src/impl/allocator_test.cpp:40",
            "...............................................................................",
            "",
            "/workspace/src/impl/allocator_test.cpp:44: SKIPPED:",
            "  requires ASan",
            "",
            "-------------------------------------------------------------------------------",
            "Expected failure probe",
            "-------------------------------------------------------------------------------",
            "/workspace/src/impl/probe_test.cpp:10",
            "...............................................................................",
            "",
            "/workspace/src/impl/probe_test.cpp:12: FAILED - but was ok:",
            "  REQUIRE( false )",
            "",
            "test cases: 3 | 2 passed | 1 skipped",
        ])
        clean = mod.parse_catch2_text(text)
        self.assertTrue(clean["available"])
        self.assertEqual((clean["passed"], clean["skipped"], clean["failed"], clean["total"]), (2, 1, 0, 3))
        self.assertEqual(clean["failed_cases"], [])

        # When a real failure follows WARN/SKIP blocks, only the real failure is reported.
        mixed = text.replace(
            "test cases: 3 | 2 passed | 1 skipped",
            "\n".join([
                "-------------------------------------------------------------------------------",
                "Real failing case",
                "-------------------------------------------------------------------------------",
                "/workspace/src/impl/real_test.cpp:20",
                "...............................................................................",
                "",
                "/workspace/src/impl/real_test.cpp:25: FAILED:",
                "  REQUIRE( a == b )",
                "test cases: 4 | 2 passed | 1 failed | 1 skipped",
            ]),
        )
        res_mixed = mod.parse_catch2_text(mixed)
        self.assertTrue(res_mixed["available"])
        self.assertEqual(res_mixed["failed_cases"], ["Real failing case"])

    def test_parse_unittest_dir_tracks_top_level_invocations_and_ignores_nested_footers(self):
        with tempfile.TemporaryDirectory() as td:
            ut_dir = pathlib.Path(td) / "ut"
            ut_dir.mkdir()
            # 001.log simulates test_dependency_workflows.py spawning an inner unittest subprocess.
            (ut_dir / "001.log").write_text(
                "\n".join([
                    "....",
                    "----------------------------------------------------------------------",
                    "Ran 20 tests in 0.050s",
                    "",
                    "OK",
                    ".....",
                    "----------------------------------------------------------------------",
                    "Ran 5 tests in 0.120s",
                    "",
                    "OK",
                    "__VSAG_UNITTEST_EXIT__=0",
                ]),
                encoding="utf-8",
            )
            (ut_dir / "002.log").write_text(
                "\n".join([
                    "FAIL: test_bad (tests.scripts.test_demo.Demo)",
                    "----------------------------------------------------------------------",
                    "Ran 3 tests in 0.080s",
                    "",
                    "FAILED (failures=1)",
                    "__VSAG_UNITTEST_EXIT__=1",
                ]),
                encoding="utf-8",
            )
            # Only 2 of 3 top-level invocations ran: despite 3 total Ran footers, must fail closed.
            incomplete = mod.collect_logs(
                head_sha=HEAD_SHA,
                run_id=RUN_ID,
                run_attempt=RUN_ATTEMPT,
                suite="team-checks",
                job="Team / Team Format and Helper Checks",
                route="team",
                status="failed",
                unittest_dir=str(ut_dir),
                expected_unittest_runs=3,
            )
            self.assertFalse(incomplete["counts_available"])
            self.assertIsNone(incomplete["total"])
            self.assertEqual(incomplete["failed_cases"], ["test_bad (tests.scripts.test_demo.Demo)"])

            # When all 3 top-level invocations finish, nested 20-test footer is not double-counted.
            (ut_dir / "003.log").write_text(
                "\n".join([
                    "..s",
                    "----------------------------------------------------------------------",
                    "Ran 3 tests in 0.010s",
                    "",
                    "OK (skipped=1)",
                    "__VSAG_UNITTEST_EXIT__=0",
                ]),
                encoding="utf-8",
            )
            complete = mod.collect_logs(
                head_sha=HEAD_SHA,
                run_id=RUN_ID,
                run_attempt=RUN_ATTEMPT,
                suite="team-checks",
                job="Team / Team Format and Helper Checks",
                route="team",
                status="failed",
                unittest_dir=str(ut_dir),
                expected_unittest_runs=3,
            )
            self.assertTrue(complete["counts_available"])
            self.assertEqual(
                (complete["passed"], complete["skipped"], complete["failed"], complete["total"]),
                (9, 1, 1, 11),
            )

            # Crash after nested OK footer (non-zero exit or trailing text) must fail closed.
            crashed = mod.parse_unittest_invocation_text(
                "\n".join([
                    "Ran 20 tests in 0.050s",
                    "",
                    "OK",
                    "__VSAG_UNITTEST_EXIT__=139",
                ])
            )
            self.assertFalse(crashed["available"])

            missing_marker = mod.parse_unittest_invocation_text(
                "Ran 5 tests in 0.010s\n\nOK\n"
            )
            self.assertFalse(missing_marker["available"])

    def test_collect_logs_separates_abort_and_non_abort_catch2_groups(self):
        with tempfile.TemporaryDirectory() as td:
            root = pathlib.Path(td)
            abort_ok = root / "shard.log"
            abort_fail = root / "shard_fail.log"
            full_fail = root / "autotune.log"
            abort_ok.write_text("All tests passed (10 assertions in 5 test cases)\n", encoding="utf-8")
            abort_fail.write_text("test cases: 3 | 2 passed | 1 failed\n", encoding="utf-8")
            full_fail.write_text(
                "-------------------------------------------------------------------------------\n"
                "Autotune edge case\n"
                "-------------------------------------------------------------------------------\n"
                "/workspace/tools/autotune/autotune_test.cpp:12\n"
                "...............................................................................\n"
                "\n"
                "/workspace/tools/autotune/autotune_test.cpp:15: FAILED:\n"
                "  REQUIRE( false )\n"
                "test cases: 4 | 3 passed | 1 failed\n",
                encoding="utf-8",
            )
            # Non-(-a) binary fails after running all its cases while (-a) shard passed -> counts stay valid.
            ok_rep = mod.collect_logs(
                head_sha=HEAD_SHA,
                run_id=RUN_ID,
                run_attempt=RUN_ATTEMPT,
                suite="community-unittests",
                job="Community / Test X86 Unittests",
                route="community",
                status="failed",
                catch2_abort_logs=[str(abort_ok)],
                expected_catch2_abort_runs=1,
                catch2_logs=[str(full_fail)],
                expected_catch2_runs=1,
            )
            self.assertTrue(ok_rep["counts_available"])
            self.assertEqual((ok_rep["passed"], ok_rep["skipped"], ok_rep["failed"], ok_rep["total"]), (8, 0, 1, 9))
            self.assertEqual(ok_rep["failed_cases"], ["Autotune edge case"])

            # (-a) shard fails -> aborts early, so counts must be unavailable.
            bad_rep = mod.collect_logs(
                head_sha=HEAD_SHA,
                run_id=RUN_ID,
                run_attempt=RUN_ATTEMPT,
                suite="community-unittests",
                job="Community / Test X86 Unittests",
                route="community",
                status="failed",
                catch2_abort_logs=[str(abort_fail)],
                expected_catch2_abort_runs=1,
                catch2_logs=[str(full_fail)],
                expected_catch2_runs=1,
            )
            self.assertFalse(bad_rep["counts_available"])
            self.assertIsNone(bad_rep["total"])

            # Duplicate Catch2 footer (e.g. appended twice) must not silently double-count.
            dup_log = root / "dup.log"
            dup_log.write_text(
                "All tests passed (10 assertions in 5 test cases)\n"
                "All tests passed (10 assertions in 5 test cases)\n",
                encoding="utf-8",
            )
            dup_rep = mod.collect_logs(
                head_sha=HEAD_SHA,
                run_id=RUN_ID,
                run_attempt=RUN_ATTEMPT,
                suite="community-simd",
                job="Community / SIMD Coverage",
                route="community",
                status="passed",
                catch2_logs=[str(dup_log)],
                expected_catch2_runs=1,
            )
            self.assertFalse(dup_rep["counts_available"])
            self.assertIsNone(dup_rep["total"])

    def test_parse_catch2_missing_or_mismatched_footer_unavailable(self):
        self.assertFalse(mod.parse_catch2_text("Segmentation fault (core dumped)")["available"])
        self.assertFalse(mod.parse_catch2_text("test cases: 10 | 3 passed | 2 failed")["available"])

    def test_parse_unittest_multi_run_and_early_exit(self):
        text = "\n".join([
            "....s",
            "----------------------------------------------------------------------",
            "Ran 5 tests in 0.123s",
            "",
            "OK (skipped=1)",
            ".FEs",
            "======================================================================",
            "FAIL: test_broken (tests.scripts.test_demo.DemoTests)",
            "ERROR: test_crash (tests.scripts.test_demo.DemoTests)",
            "----------------------------------------------------------------------",
            "Ran 4 tests in 0.200s",
            "",
            "FAILED (failures=1, errors=1, skipped=1)",
        ])
        res = mod.parse_unittest_text(text)
        self.assertTrue(res["available"])
        self.assertEqual(res["runs"], 2)
        self.assertEqual(res["passed"], 5)
        self.assertEqual(res["failed"], 2)
        self.assertEqual(res["skipped"], 2)
        self.assertEqual(res["total"], 9)
        self.assertEqual(
            res["failed_cases"],
            [
                "test_broken (tests.scripts.test_demo.DemoTests)",
                "test_crash (tests.scripts.test_demo.DemoTests)",
            ],
        )

        with tempfile.TemporaryDirectory() as td:
            log = pathlib.Path(td) / "ut.log"
            log.write_text(text, encoding="utf-8")
            report = mod.collect_logs(
                head_sha=HEAD_SHA,
                run_id=RUN_ID,
                run_attempt=RUN_ATTEMPT,
                suite="team-checks",
                job="Team / Team Format and Helper Checks",
                route="team",
                status="failed",
                unittest_logs=[str(log)],
                expected_unittest_runs=5,
            )
            self.assertFalse(report["counts_available"])
            self.assertIsNone(report["total"])
            self.assertEqual(len(report["failed_cases"]), 2)

    def test_catch2_fatal_signal_and_unittest_subtests_are_unavailable(self):
        fatal = "\n".join([
            "FAILED:",
            "  {Unknown expression after the reported line}",
            "due to a fatal error condition:",
            "  SIGSEGV - Segmentation violation signal",
            "test cases: 1 | 1 failed",
        ])
        self.assertFalse(mod.parse_catch2_text(fatal)["available"])
        sub = "\n".join([
            "FAIL: test_a (mod.Cls.test_a) (i=1)",
            "FAIL: test_a (mod.Cls.test_a) (i=2)",
            "Ran 2 tests in 0.1s",
            "",
            "FAILED (failures=2)",
        ])
        res = mod.parse_unittest_text(sub)
        self.assertFalse(res["available"])
        self.assertIsNone(res["total"])

        # Skipped subTests (1 passing method + 1 method with 2 skipped subTests) must be unavailable.
        sub_skip_v1 = "\n".join([
            ".ss",
            "----------------------------------------------------------------------",
            "Ran 2 tests in 0.010s",
            "",
            "OK (skipped=2)",
        ])
        self.assertFalse(mod.parse_unittest_text(sub_skip_v1)["available"])
        self.assertFalse(
            mod.parse_unittest_invocation_text(sub_skip_v1 + "\n__VSAG_UNITTEST_EXIT__=0\n")["available"]
        )

        sub_skip_v2 = "\n".join([
            "test_ok (mod.Cls) ... ok",
            "test_sub (mod.Cls) ... skipped 'no'",
            "skipped 'no'",
            "----------------------------------------------------------------------",
            "Ran 2 tests in 0.010s",
            "",
            "OK (skipped=2)",
        ])
        self.assertFalse(mod.parse_unittest_text(sub_skip_v2)["available"])

        # Genuine method-level verbose skip (1 line per test method) stays valid.
        method_skip_v2 = "\n".join([
            "test_ok (mod.Cls) ... ok",
            "test_skip (mod.Cls) ... skipped 'requires binary'",
            "----------------------------------------------------------------------",
            "Ran 2 tests in 0.010s",
            "",
            "OK (skipped=1)",
        ])
        ok_v2 = mod.parse_unittest_text(method_skip_v2)
        self.assertTrue(ok_v2["available"])
        self.assertEqual((ok_v2["passed"], ok_v2["skipped"], ok_v2["failed"], ok_v2["total"]), (1, 1, 0, 2))

        # Class/module fixture errors (setUpClass/setUpModule/tearDownClass) and loader
        # failures increment errors without incrementing testsRun -> must fail closed
        # in both parse_unittest_text and parse_unittest_invocation_text.
        for header in (
            "ERROR: setUpClass (tests.scripts.test_release.ReleaseCArchiveWorkflowTests)",
            "ERROR: setUpModule (tests.scripts.test_release)",
            "ERROR: tearDownClass (tests.scripts.test_release.ReleaseCArchiveWorkflowTests)",
            "ERROR: test_broken (unittest.loader._FailedTest.test_broken)",
        ):
            fixture_text = "\n".join([
                "..........E",
                "======================================================================",
                header,
                "----------------------------------------------------------------------",
                "Traceback (most recent call last):",
                "RuntimeError: fixture failed",
                "",
                "----------------------------------------------------------------------",
                "Ran 10 tests in 0.010s",
                "",
                "FAILED (errors=1)",
            ])
            parsed_text = mod.parse_unittest_text(fixture_text)
            self.assertFalse(parsed_text["available"], header)
            self.assertIsNone(parsed_text["total"], header)
            self.assertEqual(len(parsed_text["failed_cases"]), 1, header)

            parsed_inv = mod.parse_unittest_invocation_text(
                fixture_text + "\n__VSAG_UNITTEST_EXIT__=1\n"
            )
            self.assertFalse(parsed_inv["available"], header)
            self.assertIsNone(parsed_inv["total"], header)
            self.assertEqual(len(parsed_inv["failed_cases"]), 1, header)

    def test_build_manifest_sets_boolean_manifest_complete(self):
        with tempfile.TemporaryDirectory() as td:
            out_ok = pathlib.Path(td) / "ok.json"
            mod.main([
                "write-manifest",
                "--head-sha", HEAD_SHA,
                "--run-id", RUN_ID,
                "--run-attempt", RUN_ATTEMPT,
                "--scope", "community",
                "--expect-suite", "community-unittests",
                "--output", str(out_ok),
            ])
            data_ok = json.loads(out_ok.read_text(encoding="utf-8"))
            self.assertIs(data_ok["manifest_complete"], True)
            self.assertEqual(data_ok["expected_suites"], ["community-unittests"])

            out_inc = pathlib.Path(td) / "inc.json"
            mod.main([
                "write-manifest",
                "--head-sha", HEAD_SHA,
                "--run-id", RUN_ID,
                "--run-attempt", RUN_ATTEMPT,
                "--scope", "community",
                "--manifest-complete", "false",
                "--output", str(out_inc),
            ])
            data_inc = json.loads(out_inc.read_text(encoding="utf-8"))
            self.assertIs(data_inc["manifest_complete"], False)

            with self.assertRaises(ValueError):
                mod.build_manifest(
                    head_sha=HEAD_SHA,
                    run_id=RUN_ID,
                    run_attempt=RUN_ATTEMPT,
                    scope="community",
                    expected_suites=[],
                    failed_jobs=[],
                    manifest_complete="true",
                )

    def test_parse_node_test_text(self):
        text = "\n".join([
            "✔ ok case (1.2ms)",
            "✖ broken (nested) policy case (2.3ms)",
            "ℹ tests 10",
            "ℹ suites 0",
            "ℹ pass 7",
            "ℹ fail 1",
            "ℹ cancelled 1",
            "ℹ skipped 1",
            "ℹ todo 0",
            "",
            "✖ failing tests:",
            "",
            "✖ broken (nested) policy case (2.3ms)",
        ])
        res = mod.parse_node_test_text(text)
        self.assertTrue(res["available"])
        self.assertEqual(res["passed"], 7)
        self.assertEqual(res["failed"], 2)
        self.assertEqual(res["skipped"], 1)
        self.assertEqual(res["total"], 10)
        self.assertEqual(res["failed_cases"], ["broken (nested) policy case"])

    def test_parse_node_test_tap_output(self):
        text = "\n".join([
            "TAP version 13",
            "# Subtest: passing case",
            "ok 1 - passing case",
            "# Subtest: failing policy case",
            "not ok 2 - failing policy case",
            "  ---",
            "  failureType: 'testCodeFailure'",
            "  ...",
            "# Subtest: nested suite",
            "    # Subtest: nested failing child",
            "    not ok 1 - nested failing child",
            "    1..1",
            "not ok 3 - nested suite",
            "not ok 4 - pending future test # TODO not implemented",
            "1..4",
            "# tests 5",
            "# suites 0",
            "# pass 1",
            "# fail 3",
            "# cancelled 0",
            "# skipped 0",
            "# todo 1",
        ])
        res = mod.parse_node_test_text(text)
        self.assertTrue(res["available"])
        self.assertEqual(res["passed"], 1)
        self.assertEqual(res["failed"], 3)
        self.assertEqual(res["skipped"], 1)
        self.assertEqual(res["total"], 5)
        self.assertEqual(
            res["failed_cases"],
            ["failing policy case", "nested failing child", "nested suite"],
        )

    def test_parse_ctest_last_test_log_lite_modes_and_failures(self):
        def _entry(idx, total, name, output, verdict="Test Passed."):
            return "\n".join([
                f"{idx}/{total} Testing: {name}",
                f"{idx}/{total} Test: {name}",
                f'Command: "/build/{name}"',
                f'"{name}" start time: Dec 11 13:00 UTC',
                "Output:",
                "----------------------------------------------------------",
                output,
                "<end of output>",
                "Test time =   0.10 sec",
                "----------------------------------------------------------",
                verdict,
                f'"{name}" end time: Dec 11 13:00 UTC',
                f'"{name}" time elapsed: 00:00:00',
                "----------------------------------------------------------",
                "",
            ])

        default_off_log = "\n".join([
            "Start testing: Dec 11 13:00 UTC",
            "----------------------------------------------------------",
            _entry(1, 4, "lite_unit", "All tests passed (100 assertions in 12 test cases)"),
            _entry(2, 4, "lite_scale", "All tests passed (20 assertions in 3 test cases)"),
            _entry(3, 4, "lite_graph", "test cases: 5 | 4 passed | 1 skipped"),
            _entry(4, 4, "lite_graph_allocation", "SUMMARY mode=0 op=0 failures=5 changed_after_failure=0"),
            "End testing: Dec 11 13:00 UTC",
        ])
        res = mod.parse_ctest_last_test_log(
            default_off_log,
            expected_tests=4,
            standalone_tests=["lite_graph_allocation"],
        )
        self.assertTrue(res["available"])
        self.assertEqual((res["passed"], res["skipped"], res["failed"], res["total"]), (20, 1, 0, 21))
        self.assertEqual(res["failed_cases"], [])

        # Standalone non-Catch2 entry fails -> counts remain available with failure attributed.
        alloc_fail_log = "\n".join([
            _entry(1, 4, "lite_unit", "All tests passed (10 assertions in 2 test cases)"),
            _entry(2, 4, "lite_scale", "All tests passed (10 assertions in 2 test cases)"),
            _entry(3, 4, "lite_graph", "All tests passed (10 assertions in 2 test cases)"),
            _entry(
                4,
                4,
                "lite_graph_allocation",
                "SUMMARY mode=0 op=0 failures=5 changed_after_failure=1",
                verdict="Test Failed.",
            ),
        ])
        res_alloc_fail = mod.parse_ctest_last_test_log(
            alloc_fail_log,
            expected_tests=4,
            standalone_tests=["lite_graph_allocation"],
        )
        self.assertTrue(res_alloc_fail["available"])
        self.assertEqual(
            (res_alloc_fail["passed"], res_alloc_fail["skipped"], res_alloc_fail["failed"], res_alloc_fail["total"]),
            (6, 0, 1, 7),
        )
        self.assertEqual(res_alloc_fail["failed_cases"], ["lite_graph_allocation"])

        # Catch2 entry crashing without footer must fail closed (never fall back to 1 case).
        crash_log = "\n".join([
            _entry(1, 2, "lite_unit", "AddressSanitizer: heap-buffer-overflow", verdict="Test Failed."),
            _entry(2, 2, "lite_graph_allocation", "SUMMARY ok", verdict="Test Passed."),
        ])
        res_crash = mod.parse_ctest_last_test_log(
            crash_log,
            expected_tests=2,
            standalone_tests=["lite_graph_allocation"],
        )
        self.assertFalse(res_crash["available"])
        self.assertIsNone(res_crash["total"])
        self.assertEqual(res_crash["failed_cases"], ["lite_unit"])

        # Catch2 prints All tests passed, then process exits non-zero (e.g. LeakSanitizer) -> fail closed.
        lsan_log = "\n".join([
            _entry(
                1,
                2,
                "lite_unit",
                "All tests passed (10 assertions in 2 test cases)\nERROR: LeakSanitizer: detected memory leaks",
                verdict="Test Failed.",
            ),
            _entry(2, 2, "lite_graph_allocation", "SUMMARY ok", verdict="Test Passed."),
        ])
        res_lsan = mod.parse_ctest_last_test_log(
            lsan_log,
            expected_tests=2,
            standalone_tests=["lite_graph_allocation"],
        )
        self.assertFalse(res_lsan["available"])
        self.assertEqual(res_lsan["failed_cases"], ["lite_unit"])

        # Unknown non-Catch2 test not in standalone_tests -> fail closed.
        res_unknown = mod.parse_ctest_last_test_log(
            default_off_log,
            expected_tests=4,
            standalone_tests=[],
        )
        self.assertFalse(res_unknown["available"])

        # Coverage mode combines CTest LastTest.log + lite/tools unittest log via collect_logs.
        with tempfile.TemporaryDirectory() as td:
            root = pathlib.Path(td)
            last_test = root / "LastTest.log"
            ut_log = root / "lite-tools-ut.log"
            rabitq_log = "\n".join([
                _entry(1, 5, "lite_unit", "All tests passed (100 assertions in 12 test cases)"),
                _entry(2, 5, "lite_scale", "All tests passed (20 assertions in 3 test cases)"),
                _entry(3, 5, "lite_graph", "All tests passed (30 assertions in 4 test cases)"),
                _entry(4, 5, "lite_graph_allocation", "SUMMARY ok"),
                _entry(5, 5, "lite_rabitq_api", "All tests passed (40 assertions in 6 test cases)"),
            ])
            last_test.write_text(rabitq_log, encoding="utf-8")
            ut_log.write_text("...\n---\nRan 3 tests in 0.010s\n\nOK\n", encoding="utf-8")
            report = mod.collect_logs(
                head_sha=HEAD_SHA,
                run_id=RUN_ID,
                run_attempt=RUN_ATTEMPT,
                suite="community-lite-coverage",
                job="Community / Lite coverage",
                route="community",
                status="passed",
                ctest_last_test_logs=[str(last_test)],
                ctest_expected_tests=5,
                ctest_standalone_tests=["lite_graph_allocation"],
                unittest_logs=[str(ut_log)],
                expected_unittest_runs=1,
            )
            self.assertTrue(report["counts_available"])
            self.assertEqual((report["passed"], report["skipped"], report["failed"], report["total"]), (29, 0, 0, 29))

    def test_collect_team_shards_complete_and_incomplete(self):
        with tempfile.TemporaryDirectory() as td:
            root = pathlib.Path(td)
            ctx = {
                "repository_id": "12345",
                "run_id": RUN_ID,
                "run_attempt": RUN_ATTEMPT,
                "head_sha": HEAD_SHA,
                "test_sha": "d" * 40,
                "image": "ghcr.io/antgroup/vsag@sha256:" + "1" * 64,
            }
            plan = {
                "digest": "plan-digest-1",
                "inventory": {
                    "context": ctx,
                    "tests": [
                        {"id": "t1", "name": "case_pass"},
                        {"id": "t2", "name": "case_skip"},
                        {"id": "t3", "name": "case_fail"},
                    ],
                    "examples": [
                        {"binary": "examples/cpp/101_hgraph"},
                        {"binary": "examples/cpp/102_ivf"},
                    ],
                },
                "shards": [{"index": 0}, {"index": 1}],
            }
            plan_path = root / "plan.json"
            plan_path.write_text(json.dumps(plan), encoding="utf-8")

            res_dir = root / "results"
            (res_dir / "team-results-0" / "shard-0").mkdir(parents=True)
            (res_dir / "team-results-1" / "shard-1").mkdir(parents=True)
            (res_dir / "team-results-0" / "extras.json").write_text(
                json.dumps({"shard": 0, "run_id": RUN_ID, "run_attempt": RUN_ATTEMPT, "test_sha": "d" * 40}),
                encoding="utf-8",
            )
            (res_dir / "team-results-1" / "extras.json").write_text(
                json.dumps({"shard": 1, "run_id": RUN_ID, "run_attempt": RUN_ATTEMPT, "test_sha": "d" * 40}),
                encoding="utf-8",
            )
            (res_dir / "team-results-0" / "shard-0" / "result.json").write_text(
                json.dumps({
                    "plan_digest": "plan-digest-1",
                    "context": ctx,
                    "shard": 0,
                    "batches": [{
                        "index": 0,
                        "status": "passed",
                        "tests": [
                            {"id": "t1", "name": "case_pass", "success": True, "skips": 0},
                            {"id": "t2", "name": "case_skip", "success": True, "skips": 1},
                        ],
                    }],
                    "examples": [{"binary": "examples/cpp/101_hgraph", "status": "passed"}],
                }),
                encoding="utf-8",
            )
            (res_dir / "team-results-1" / "shard-1" / "result.json").write_text(
                json.dumps({
                    "plan_digest": "plan-digest-1",
                    "context": ctx,
                    "shard": 1,
                    "batches": [{
                        "index": 0,
                        "status": "failed",
                        "tests": [
                            {"id": "t3", "name": "case_fail", "success": False, "skips": 0},
                        ],
                    }],
                    "examples": [{"binary": "examples/cpp/102_ivf", "status": "failed"}],
                }),
                encoding="utf-8",
            )

            report = mod.collect_team_shards(
                plan_path, res_dir,
                head_sha=HEAD_SHA, run_id=RUN_ID, run_attempt=RUN_ATTEMPT, status="failed",
                repository_id="12345", test_sha="d" * 40, image=ctx["image"],
            )
            self.assertTrue(report["counts_available"])
            self.assertEqual(report["status"], "failed")
            self.assertEqual(report["passed"], 2)
            self.assertEqual(report["skipped"], 1)
            self.assertEqual(report["failed"], 2)
            self.assertEqual(report["total"], 5)
            self.assertEqual(report["failed_cases"], ["case_fail", "examples/cpp/102_ivf"])

            # Unstarted example (launch_error) must fail closed (counts_available=False)
            # while still surfacing the failing example name.
            shard1_path = res_dir / "team-results-1" / "shard-1" / "result.json"
            shard1_orig = shard1_path.read_text(encoding="utf-8")
            launch_err_shard = json.loads(shard1_orig)
            launch_err_shard["examples"][0]["status"] = "launch_error"
            shard1_path.write_text(json.dumps(launch_err_shard), encoding="utf-8")
            launch_err_rep = mod.collect_team_shards(
                plan_path, res_dir,
                head_sha=HEAD_SHA, run_id=RUN_ID, run_attempt=RUN_ATTEMPT, status="failed",
                repository_id="12345", test_sha="d" * 40, image=ctx["image"],
            )
            self.assertFalse(launch_err_rep["counts_available"])
            self.assertIsNone(launch_err_rep["total"])
            self.assertIn("examples/cpp/102_ivf", launch_err_rep["failed_cases"])
            shard1_path.write_text(shard1_orig, encoding="utf-8")

            # Stale plan/results from another attempt or SHA must be rejected (never stamped current).
            stale_attempt = mod.collect_team_shards(
                plan_path, res_dir,
                head_sha=HEAD_SHA, run_id=RUN_ID, run_attempt="3", status="passed",
                repository_id="12345", test_sha="d" * 40, image=ctx["image"],
            )
            self.assertFalse(stale_attempt["counts_available"])
            self.assertIsNone(stale_attempt["total"])

            stale_test_sha = mod.collect_team_shards(
                plan_path, res_dir,
                head_sha=HEAD_SHA, run_id=RUN_ID, run_attempt=RUN_ATTEMPT, status="passed",
                repository_id="12345", test_sha="e" * 40, image=ctx["image"],
            )
            self.assertFalse(stale_test_sha["counts_available"])

            # Duplicate Team case ID (e.g. failed case followed by passing duplicate) must fail closed.
            dup_case_shard = json.loads(
                (res_dir / "team-results-1" / "shard-1" / "result.json").read_text(encoding="utf-8")
            )
            dup_case_shard["batches"][0]["tests"].append(
                {"id": "t3", "name": "case_fail", "success": True, "skips": 0}
            )
            (res_dir / "team-results-1" / "shard-1" / "result.json").write_text(
                json.dumps(dup_case_shard), encoding="utf-8"
            )
            dup_case_rep = mod.collect_team_shards(
                plan_path, res_dir,
                head_sha=HEAD_SHA, run_id=RUN_ID, run_attempt=RUN_ATTEMPT, status="passed",
                repository_id="12345", test_sha="d" * 40, image=ctx["image"],
            )
            self.assertFalse(dup_case_rep["counts_available"])
            self.assertIsNone(dup_case_rep["total"])
            self.assertIn("case_fail", dup_case_rep["failed_cases"])

            # Stale shard result context (even with matching plan_digest) must be rejected.
            bad_shard = json.loads((res_dir / "team-results-1" / "shard-1" / "result.json").read_text(encoding="utf-8"))
            bad_shard["context"] = {**ctx, "run_attempt": "1"}
            (res_dir / "team-results-1" / "shard-1" / "result.json").write_text(json.dumps(bad_shard), encoding="utf-8")
            stale_shard = mod.collect_team_shards(
                plan_path, res_dir,
                head_sha=HEAD_SHA, run_id=RUN_ID, run_attempt=RUN_ATTEMPT, status="failed",
                repository_id="12345", test_sha="d" * 40, image=ctx["image"],
            )
            self.assertFalse(stale_shard["counts_available"])

            # Removing shard-1 makes results incomplete -> counts_available must be False (never 0).
            (res_dir / "team-results-1" / "shard-1" / "result.json").unlink()
            incomplete = mod.collect_team_shards(
                plan_path, res_dir,
                head_sha=HEAD_SHA, run_id=RUN_ID, run_attempt=RUN_ATTEMPT, status="failed",
                repository_id="12345", test_sha="d" * 40, image=ctx["image"],
            )
            self.assertFalse(incomplete["counts_available"])
            self.assertIsNone(incomplete["total"])

    def test_collect_python_json_and_junit_failures(self):
        with tempfile.TemporaryDirectory() as td:
            root = pathlib.Path(td)
            merge_sha = "b" * 40
            r1 = root / "results.json"
            r1.write_text(
                json.dumps({
                    "source_sha": merge_sha,
                    "collected": 12,
                    "passed": 10,
                    "skipped": 1,
                    "failed": 1,
                    "pytest_exit_code": 1,
                    "status": "failed",
                }),
                encoding="utf-8",
            )
            (root / "results.xml").write_text(
                '<testsuite><testcase classname="test_idx" name="test_knn"><failure>boom</failure></testcase></testsuite>',
                encoding="utf-8",
            )
            report = mod.collect_python_json(
                [str(r1)],
                head_sha=HEAD_SHA,
                run_id=RUN_ID,
                run_attempt=RUN_ATTEMPT,
                suite="community-python-0",
                job="Community / Test Python X86",
                status="failed",
                expected_source_sha=merge_sha,
            )
            self.assertTrue(report["counts_available"])
            self.assertEqual((report["passed"], report["skipped"], report["failed"], report["total"]), (10, 1, 1, 12))
            self.assertEqual(report["failed_cases"], ["test_idx::test_knn"])

            # pytest collection failure (exit_code=2 + collection <error>) MUST be unavailable.
            r_col = root / "col.json"
            r_col.write_text(
                json.dumps({
                    "source_sha": merge_sha,
                    "collected": 1,
                    "passed": 0,
                    "skipped": 0,
                    "failed": 1,
                    "pytest_exit_code": 2,
                    "status": "failed",
                }),
                encoding="utf-8",
            )
            (root / "col.xml").write_text(
                '<testsuite><testcase classname="" name="test_broken"><error message="collection failure">SyntaxError</error></testcase></testsuite>',
                encoding="utf-8",
            )
            col_report = mod.collect_python_json(
                [str(r_col)],
                head_sha=HEAD_SHA,
                run_id=RUN_ID,
                run_attempt=RUN_ATTEMPT,
                suite="community-python-0",
                job="Community / Test Python X86",
                status="failed",
                expected_source_sha=merge_sha,
            )
            self.assertFalse(col_report["counts_available"])
            self.assertIsNone(col_report["total"])
            self.assertEqual(col_report["failed_cases"], ["test_broken"])

            # Collection error in XML even without exit_code=2 (e.g. exit_code=1) is also rejected.
            r_col_xml = root / "col_xml.json"
            r_col_xml.write_text(
                json.dumps({
                    "source_sha": merge_sha,
                    "collected": 1,
                    "passed": 0,
                    "skipped": 0,
                    "failed": 1,
                    "pytest_exit_code": 1,
                    "status": "failed",
                }),
                encoding="utf-8",
            )
            (root / "col_xml.xml").write_text(
                '<testsuite><testcase classname="" name="test_import"><error message="collection failure">ImportError</error></testcase></testsuite>',
                encoding="utf-8",
            )
            col_xml_report = mod.collect_python_json(
                [str(r_col_xml)],
                head_sha=HEAD_SHA,
                run_id=RUN_ID,
                run_attempt=RUN_ATTEMPT,
                suite="community-python-0",
                job="Community / Test Python X86",
                status="failed",
                expected_source_sha=merge_sha,
            )
            self.assertFalse(col_xml_report["counts_available"])
            self.assertIsNone(col_xml_report["total"])

            # Wrong source_sha -> unavailable.
            nosrc = root / "nosrc.json"
            nosrc.write_text(
                json.dumps({"collected": 1, "passed": 1, "skipped": 0, "failed": 0,
                            "pytest_exit_code": 0, "status": "passed"}),
                encoding="utf-8",
            )
            missing = mod.collect_python_json(
                [str(nosrc)],
                head_sha=HEAD_SHA,
                run_id=RUN_ID,
                run_attempt=RUN_ATTEMPT,
                suite="community-python-0",
                job="Community / Test Python X86",
                status="passed",
                expected_source_sha=merge_sha,
            )
            self.assertFalse(missing["counts_available"])

            bad = mod.collect_python_json(
                [str(r1)],
                head_sha=HEAD_SHA,
                run_id=RUN_ID,
                run_attempt=RUN_ATTEMPT,
                suite="community-python-0",
                job="Community / Test Python X86",
                status="passed",
                expected_source_sha="c" * 40,
            )
            self.assertFalse(bad["counts_available"])
            self.assertIsNone(bad["total"])

    def test_check_compatibility_counts_export_complete_and_aborted(self):
        with tempfile.TemporaryDirectory() as td:
            root = pathlib.Path(td)
            compat_dir = root / "compat"
            compat_dir.mkdir()
            (compat_dir / "random_512d_10K.bin").write_bytes(b"\x00" * (10000 * 512 * 4))
            for name in ("v0.10_hgraph", "v0.11_ivf", "v0.9_hnsw"):
                (compat_dir / f"{name}.index").write_bytes(b"idx")
                (compat_dir / f"{name}_build.json").write_text("{}", encoding="utf-8")
                (compat_dir / f"{name}_search.json").write_text("{}", encoding="utf-8")

            build_dir = root / "build"
            tool = build_dir / "tools" / "check_compatibility" / "check_compatibility"
            tool.parent.mkdir(parents=True)
            tool.write_text(
                "#!/usr/bin/env bash\n"
                'if [ "${FAIL_INDEX:-}" = "$1" ]; then exit 1; fi\n'
                "exit 0\n",
                encoding="utf-8",
            )
            tool.chmod(tool.stat().st_mode | stat.S_IXUSR)

            out_ok = root / "ok.json"
            env = {
                **os.environ,
                "COMPATIBILITY_INDEX_DIR": str(compat_dir),
                "BUILD_DIR": str(build_dir),
                "VSAG_COMPAT_COUNTS_JSON": str(out_ok),
                "VSAG_CI_HEAD_SHA": HEAD_SHA,
                "GITHUB_RUN_ID": RUN_ID,
                "GITHUB_RUN_ATTEMPT": RUN_ATTEMPT,
                "VSAG_COMPAT_SUITE": "team-compatibility",
                "VSAG_COMPAT_JOB": "Team / Team Index Compatibility",
                "VSAG_COMPAT_ROUTE": "team",
            }
            res_ok = subprocess.run(
                ["bash", str(ROOT / "scripts/check_compatibility.sh")],
                env=env,
                capture_output=True,
                text=True,
            )
            self.assertEqual(res_ok.returncode, 0, res_ok.stdout + res_ok.stderr)
            data_ok = json.loads(out_ok.read_text(encoding="utf-8"))
            self.assertTrue(data_ok["counts_available"])
            self.assertEqual((data_ok["passed"], data_ok["skipped"], data_ok["failed"], data_ok["total"]), (2, 1, 0, 3))

            # Failing on the first index aborts before checking v0.11_ivf -> counts_available=False.
            out_fail = root / "fail.json"
            res_fail = subprocess.run(
                ["bash", str(ROOT / "scripts/check_compatibility.sh")],
                env={**env, "VSAG_COMPAT_COUNTS_JSON": str(out_fail), "FAIL_INDEX": "v0.10_hgraph"},
                capture_output=True,
                text=True,
            )
            self.assertNotEqual(res_fail.returncode, 0)
            data_fail = json.loads(out_fail.read_text(encoding="utf-8"))
            self.assertFalse(data_fail["counts_available"])
            self.assertIsNone(data_fail["total"])
            self.assertEqual(data_fail["failed_cases"], ["v0.10_hgraph"])


if __name__ == "__main__":
    unittest.main()
