"""Release gate contracts: pinned fixtures, compatibility coverage and HGraph concurrency."""
import glob
import hashlib
import importlib.util
import json
from pathlib import Path
import re
import subprocess
import tempfile
import unittest
from unittest.mock import patch

import yaml

ROOT = Path(__file__).resolve().parents[2]
FIXTURES = ROOT / "scripts/release/compatibility_fixtures.json"
RELEASE = ROOT / ".github/workflows/release.yml"
DAILY_CASES = ("(Daily) HGraph Concurrent Add", "(Daily) HGraph Concurrent Add Search Remove")
DAILY_VARIABLES = ("VSAG_DAILY_CONTEXT", "VSAG_DAILY_LANE", "VSAG_DAILY_ENVIRONMENT",
                   "VSAG_DAILY_COVERAGE", "VSAG_DAILY_ENUMERATE", "VSAG_DAILY_HGRAPH",
                   "VSAG_DAILY_SHARD_INDEX", "VSAG_DAILY_SHARD_COUNT", "VSAG_DAILY_WORKERS",
                   "VSAG_DAILY_CORE_ONLY", "VSAG_DAILY_CHOICES", "VSAG_DAILY_EVENTS",
                   "VSAG_DAILY_PHASE_FILE")
DAILY_HARNESS_SOURCES = ("tests/fixtures/framework/*.h", "tests/fixtures/framework/*.cpp",
                         "scripts/testing/daily_run.py", "tests/index/hgraph/*.cpp", "tests/index/hgraph/*.h")
DAILY_VARIABLE_PATTERN = re.compile(r"VSAG_DAILY_[A-Z_]+")


def load(name, relative):
    spec = importlib.util.spec_from_file_location(name, ROOT / relative)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


fetch = load("release_fetch", "scripts/release/fetch_compatibility_fixtures.py")
report = load("release_concurrency_report", "scripts/release/check_concurrency_report.py")
cache = load("release_cache", "scripts/ci/verify_compatibility_cache.py")


def job_text(name):
    text = RELEASE.read_text()
    match = re.search(r"(?ms)^  " + re.escape(name) + r":\n(.*?)(?=^  [\w-]+:\n|\Z)", text)
    if not match:
        raise AssertionError(f"Missing job {name}")
    return match[1]


def write_manifest(directory, assets):
    document = {"schema_version": 1, "repository": "antgroup/vsag",
                "release_tag": "compatibility-indexes", "release_id": 42, "assets": assets}
    path = Path(directory) / "pinned.json"
    path.write_text(json.dumps(document))
    return path


def fake_assets(payloads):
    return [{"name": name, "id": index, "size": len(payload),
             "sha256": hashlib.sha256(payload).hexdigest()}
            for index, (name, payload) in enumerate(sorted(payloads.items()), 1)]


def junit(cases, suite=None):
    if suite is None:
        suite = {"tests": len(cases), "failures": 0, "errors": 0, "skipped": 0}
    attributes = " ".join(f'{key}="{value}"' for key, value in suite.items())
    body = "".join(f'<testcase name="{name}" classname="functests">{extra}</testcase>'
                   for name, extra in cases)
    return (f'<?xml version="1.0" encoding="UTF-8"?><testsuites>'
            f'<testsuite name="All tests" {attributes}>{body}</testsuite></testsuites>')


class PinnedManifestTest(unittest.TestCase):
    def setUp(self):
        self.text = FIXTURES.read_text()
        self.document = json.loads(self.text)
        self.names = [asset["name"] for asset in self.document["assets"]]

    def test_pinned_manifest_structure(self):
        self.assertEqual(list(self.document), ["schema_version", "repository", "release_tag",
                                               "release_id", "assets"])
        self.assertIs(type(self.document["schema_version"]), int)
        self.assertEqual(self.document["schema_version"], 1)
        self.assertEqual(self.document["repository"], "antgroup/vsag")
        self.assertEqual(self.document["release_tag"], "compatibility-indexes")
        self.assertGreater(self.document["release_id"], 0)
        self.assertEqual(self.names, sorted(self.names))
        self.assertEqual(len(self.names), len(set(self.names)))
        self.assertEqual(len(self.names), 85)
        identifiers = set()
        for asset in self.document["assets"]:
            self.assertEqual(list(asset), ["name", "id", "size", "sha256"])
            self.assertRegex(asset["name"], r"^[A-Za-z0-9_.-]+$")
            self.assertIs(type(asset["id"]), int)
            self.assertGreater(asset["id"], 0)
            self.assertNotIn(asset["id"], identifiers)
            identifiers.add(asset["id"])
            self.assertIs(type(asset["size"]), int)
            self.assertGreater(asset["size"], 0)
            self.assertRegex(asset["sha256"], r"^[0-9a-f]{64}$")
        vectors = [asset for asset in self.document["assets"]
                   if asset["name"] == "random_512d_10K.bin"]
        self.assertEqual([asset["size"] for asset in vectors], [20480000])
        self.assertTrue(self.text.endswith("\n"))

    def test_pinned_manifest_covers_every_hgraph_triplet_and_excludes_removed(self):
        indexes = [name for name in self.names if name.endswith(".index")]
        self.assertEqual(len(indexes), 28)
        for name in indexes:
            self.assertTrue(name.endswith("_hgraph.index"), name)
            stem = name[: -len(".index")]
            for suffix in ("_build.json", "_search.json"):
                self.assertIn(stem + suffix, self.names)
        for name in self.names:
            self.assertNotIn("hnsw", name)
            self.assertNotIn("diskann", name)
            for suffix in ("_build.json", "_search.json"):
                if name.endswith(suffix):
                    stem = name[: -len(suffix)]
                    self.assertIn(stem + ".index", self.names, name)

    def test_pinned_manifest_satisfies_cache_verifier(self):
        with tempfile.TemporaryDirectory() as directory:
            directory = Path(directory).resolve()
            document = dict(self.document)
            document["assets"] = []
            for asset in self.document["assets"]:
                content = b"fixture:" + asset["name"].encode()
                (directory / asset["name"]).write_bytes(content)
                document["assets"].append(dict(asset, size=len(content),
                                               sha256=hashlib.sha256(content).hexdigest()))
            manifest = directory / "manifest.json"
            manifest.write_text(json.dumps(document))
            result = cache.verify(directory, manifest)
            self.assertEqual(result["assets"], 85)
            self.assertEqual(result["release_id"], self.document["release_id"])
            (directory / self.names[0]).unlink()
            with self.assertRaises(ValueError):
                cache.verify(directory, manifest)


class FetchFixturesTest(unittest.TestCase):
    def payloads(self):
        return {"random_512d_10K.bin": b"vectors", "v1_hgraph.index": b"index-bytes",
                "v1_hgraph_build.json": b"{}", "v1_hgraph_search.json": b"{}"}

    def stub(self, payloads, failures=()):
        calls = []
        by_id = {index: name
                 for index, (name, _) in enumerate(sorted(payloads.items()), 1)}

        def run(command, stdout=None, check=False):
            identifier = int(str(command[-1]).rsplit("/", 1)[1])
            calls.append((list(command), stdout))
            if identifier in failures:
                return subprocess.CompletedProcess(command, 1)
            stdout.write(payloads[by_id[identifier]])
            return subprocess.CompletedProcess(command, 0)

        return run, calls

    def test_fetch_downloads_pinned_bytes_and_verifies(self):
        with tempfile.TemporaryDirectory() as directory:
            directory = Path(directory).resolve()
            payloads = self.payloads()
            assets = fake_assets(payloads)
            manifest = write_manifest(directory, assets)
            run, calls = self.stub(payloads)
            target = directory / "fixtures"
            identifiers = directory / "identifiers.txt"
            with patch.object(fetch.subprocess, "run", side_effect=run):
                summary = fetch.download(manifest, target, identifiers)
            self.assertTrue(summary["ok"])
            self.assertEqual(summary["assets"], 4)
            self.assertEqual(summary["hgraph_identifiers"], ["v1_hgraph"])
            self.assertEqual(summary["bytes"], sum(len(value) for value in payloads.values()))
            for name, payload in payloads.items():
                self.assertEqual((target / name).read_bytes(), payload)
            self.assertEqual((target / "manifest.json").read_text(), manifest.read_text())
            self.assertEqual(identifiers.read_text(), "v1_hgraph\n")
            self.assertEqual(len(calls), 4)
            for command, stream in calls:
                self.assertEqual(command[1:3], ["api", "-H"])
                self.assertEqual(command[3], "Accept: application/octet-stream")
                self.assertTrue(command[4].startswith("repos/antgroup/vsag/releases/assets/"))
                self.assertEqual(stream.mode, "wb")
                self.assertTrue(calls[0][1].closed)

    def test_fetch_fails_on_missing_asset(self):
        with tempfile.TemporaryDirectory() as directory:
            directory = Path(directory).resolve()
            payloads = self.payloads()
            assets = fake_assets(payloads)
            manifest = write_manifest(directory, assets)
            run, _ = self.stub(payloads, failures={3})
            with patch.object(fetch.subprocess, "run", side_effect=run):
                with self.assertRaises(SystemExit) as raised:
                    fetch.download(manifest, directory / "fixtures")
            self.assertIn("v1_hgraph_build.json", str(raised.exception))

    def test_fetch_rejects_existing_directory(self):
        with tempfile.TemporaryDirectory() as directory:
            directory = Path(directory).resolve()
            manifest = write_manifest(directory, fake_assets(self.payloads()))
            with self.assertRaises(SystemExit):
                fetch.download(manifest, directory)

    def test_fetch_rejects_digest_mismatch(self):
        with tempfile.TemporaryDirectory() as directory:
            directory = Path(directory).resolve()
            payloads = self.payloads()
            assets = fake_assets(payloads)
            manifest = write_manifest(directory, assets)

            def run(command, stdout=None, check=False):
                stdout.write(b"corrupted")
                return subprocess.CompletedProcess(command, 0)

            with patch.object(fetch.subprocess, "run", side_effect=run):
                with self.assertRaises(ValueError):
                    fetch.download(manifest, directory / "fixtures")


class CompatibilityLogTest(unittest.TestCase):
    def test_check_log_accepts_complete_log_and_rejects_missing_identifier(self):
        identifiers = ["v1_hgraph", "v2_hgraph"]
        lines = [f"Checking compatibility for: {name}" for name in identifiers]
        lines.append("All compatibility checks passed")
        self.assertEqual(fetch.check_log("\n".join(lines), identifiers),
                         {"ok": True, "checked": 2})
        with self.assertRaises(ValueError) as raised:
            fetch.check_log("\n".join(lines[:-2] + lines[-1:]), identifiers)
        self.assertIn("v2_hgraph", str(raised.exception))
        with self.assertRaises(ValueError):
            fetch.check_log("\n".join(lines[:-1]), identifiers)


class ConcurrencyReportTest(unittest.TestCase):
    def check(self, text, expected=report.EXPECTED_CASES):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "report.xml"
            path.write_text(text)
            return report.check_report(path, expected)

    def test_check_concurrency_report_accepts_two_passed_cases(self):
        summary = self.check(junit([(name, "") for name in DAILY_CASES]))
        self.assertEqual(summary, {"ok": True, "cases": list(DAILY_CASES)})

    def test_check_concurrency_report_rejects_missing_case(self):
        with self.assertRaises(ValueError):
            self.check(junit([(DAILY_CASES[0], "")]))

    def test_check_concurrency_report_rejects_extra_case(self):
        with self.assertRaises(ValueError):
            self.check(junit([(name, "") for name in DAILY_CASES] + [("(Daily) Other", "")]))

    def test_check_concurrency_report_rejects_failure(self):
        with self.assertRaises(ValueError):
            self.check(junit([(DAILY_CASES[0], '<failure message="boom"/>'),
                              (DAILY_CASES[1], "")]))
        with self.assertRaises(ValueError):
            self.check(junit([(name, "") for name in DAILY_CASES], {"tests": 2, "failures": 1}))

    def test_check_concurrency_report_rejects_skipped(self):
        with self.assertRaises(ValueError):
            self.check(junit([(DAILY_CASES[0], "<skipped/>"), (DAILY_CASES[1], "")]))
        with self.assertRaises(ValueError):
            self.check(junit([(name, "") for name in DAILY_CASES], {"tests": 2, "skipped": 1}))

    def test_check_concurrency_report_rejects_zero_tests(self):
        with self.assertRaises(ValueError):
            self.check('<testsuites><testsuite name="All tests" tests="0"/></testsuites>')


class ReleaseWorkflowTest(unittest.TestCase):
    def setUp(self):
        self.workflow = yaml.safe_load(RELEASE.read_text())
        self.jobs = self.workflow["jobs"]
        self.names = ("release-compatibility", "release-hgraph-concurrency")
        self.texts = {name: job_text(name) for name in self.names}
        self.runs = {name: " ".join(step.get("run", "") for step in self.jobs[name]["steps"])
                     for name in self.names}

    def test_release_gates_pin_candidate_and_follow_it(self):
        order = list(self.jobs)
        self.assertEqual(order[:4], ["candidate", *self.names, "release-manifest"])
        self.assertEqual(order[4:6], ["recover-locate", "publish"])
        for name in self.names:
            job = self.jobs[name]
            self.assertEqual(job["needs"], "candidate", name)
            self.assertEqual(job["permissions"], {"contents": "read"}, name)
            self.assertEqual(job["runs-on"], "ubuntu-latest", name)
            self.assertEqual(job["container"],
                             {"image": "ghcr.io/antgroup/vsag:ci-main-openblas"}, name)
            self.assertEqual(job["if"], "${{ github.event_name == 'workflow_dispatch' "
                                        "&& inputs.operation == 'release' }}", name)
            # The gates seal the bundle; publication only consumes it.
            self.assertIn(name, self.jobs["release-manifest"]["needs"])
            self.assertIn("release-manifest", self.jobs["publish"]["needs"])
        self.assertEqual(self.jobs["release-compatibility"]["timeout-minutes"], 120)
        self.assertEqual(self.jobs["release-hgraph-concurrency"]["timeout-minutes"], 300)

    def test_release_gate_checkout_uses_pinned_sha(self):
        for name in self.names:
            checkouts = [step for step in self.jobs[name]["steps"]
                         if str(step.get("uses", "")).startswith("actions/checkout")]
            self.assertEqual(len(checkouts), 1, name)
            self.assertEqual(checkouts[0]["with"]["ref"], "${{ needs.candidate.outputs.sha }}")
            self.assertIs(checkouts[0]["with"]["persist-credentials"], False)
            asserts = [step for step in self.jobs[name]["steps"]
                       if "git rev-parse HEAD" in step.get("run", "")]
            self.assertEqual(len(asserts), 1, name)
            self.assertEqual(asserts[0]["env"]["PINNED_SHA"],
                             "${{ needs.candidate.outputs.sha }}")
            self.assertNotIn("github.sha", self.texts[name])
            self.assertNotIn("inputs.", self.runs[name])

    def test_release_gate_scripts_run_after_checkout(self):
        # A fresh container starts with an empty workspace, so no step may invoke a
        # repository script before the checkout, and the pinned-SHA assertion can only
        # run `git rev-parse` once the safe directory has been configured.
        for name in self.names:
            steps = self.jobs[name]["steps"]
            checkouts = [index for index, step in enumerate(steps)
                         if str(step.get("uses", "")).startswith("actions/checkout")]
            self.assertEqual(len(checkouts), 1, name)
            safe_directories = [index for index, step in enumerate(steps)
                                if "scripts/ci/configure-git-safe-directory.sh"
                                in step.get("run", "")]
            self.assertEqual(len(safe_directories), 1, name)
            asserts = [index for index, step in enumerate(steps)
                       if "git rev-parse HEAD" in step.get("run", "")]
            self.assertEqual(len(asserts), 1, name)
            self.assertEqual(safe_directories[0], checkouts[0] + 1, name)
            for index, step in enumerate(steps):
                if "scripts/" in step.get("run", ""):
                    self.assertGreater(index, checkouts[0], f"{name}: {step.get('name')}")
            self.assertLess(safe_directories[0], asserts[0], name)

    def test_release_gate_jobs_force_bash_shell(self):
        # GitHub Actions runs container steps with `sh` (dash) by default, where
        # `set -euo pipefail` is a fatal error, so both gates must opt into bash.
        for name in self.names:
            self.assertEqual(self.jobs[name]["defaults"], {"run": {"shell": "bash"}}, name)

    def test_release_gate_commands_and_artifact(self):
        compatibility, concurrency = self.runs[self.names[0]], self.runs[self.names[1]]
        for expected in ('$RUNNER_TEMP/release-tooling/scripts/release/fetch_compatibility_fixtures.py',
                         '--manifest "$RUNNER_TEMP/release-tooling/scripts/release/compatibility_fixtures.json"',
                         "make release VSAG_ENABLE_TOOLS=ON",
                         "scripts/check_compatibility.sh", "--check-log"):
            self.assertIn(expected, compatibility)
        for expected in ("make release VSAG_ENABLE_TESTS=ON",
                         "./build-release/tests/functests", DAILY_CASES[0], DAILY_CASES[1],
                         "--reporter junit", "--out",
                         '$RUNNER_TEMP/release-tooling/scripts/release/check_concurrency_report.py'):
            self.assertIn(expected, concurrency)
        # Both gates extract the verifiers from the workflow commit before using them.
        for name in self.names:
            names = [step.get("name") for step in self.jobs[name]["steps"]]
            self.assertIn("Extract release tooling from the workflow commit", names, name)
        self.assertNotIn("--allow-running-no-tests", concurrency)
        # Catch2 accumulates separate positional specs into one AND filter, so both case
        # names must be a single comma-separated test spec.
        self.assertIn(",".join(f'"{name}"' for name in DAILY_CASES), concurrency)
        builds = [step for step in self.jobs["release-hgraph-concurrency"]["steps"]
                  if "make release VSAG_ENABLE_TESTS=ON" in step.get("run", "")]
        self.assertEqual(len(builds), 1)
        self.assertIn("USE_SYSTEM_OPENBLAS=ON", builds[0]["env"]["EXTRA_DEFINED"])
        for variable in DAILY_VARIABLES:
            self.assertIn("-u " + variable, concurrency)
        uploads = [step for step in self.jobs["release-hgraph-concurrency"]["steps"]
                   if step.get("uses") == "actions/upload-artifact@v6"]
        self.assertEqual(len(uploads), 1)
        self.assertEqual(uploads[0]["with"]["name"], "release-hgraph-concurrency-report")
        self.assertEqual(uploads[0]["if"], "${{ always() }}")

    def test_daily_variables_cover_every_harness_env_read(self):
        # Every VSAG_DAILY_* name the harness can read must be cleared by the gate, so a
        # newly introduced harness variable cannot silently shrink the concurrency run.
        discovered = set()
        matched = []
        for pattern in DAILY_HARNESS_SOURCES:
            for path in sorted(glob.glob(str(ROOT / pattern))):
                matched.append(path)
                discovered.update(DAILY_VARIABLE_PATTERN.findall(Path(path).read_text()))
        self.assertTrue(matched, "no Daily harness sources were found")
        self.assertIn("VSAG_DAILY_CHOICES", discovered)
        self.assertIn("VSAG_DAILY_EVENTS", discovered)
        self.assertIn("VSAG_DAILY_PHASE_FILE", discovered)
        for name in sorted(discovered):
            self.assertIn(name, DAILY_VARIABLES, name)

    def test_daily_concurrency_cases_are_registered_in_source(self):
        source = (ROOT / "tests/index/hgraph/test_hgraph_concurrency.cpp").read_text()
        self.assertIn('HGRAPH_PR_DAILY_CASE("HGraph Concurrent Add"', source)
        self.assertIn('HGRAPH_PR_DAILY_CASE_WITH_PIPNN("HGraph Concurrent Add Search Remove"',
                      source)


if __name__ == "__main__":
    unittest.main()
