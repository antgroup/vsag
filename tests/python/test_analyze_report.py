# Copyright 2024-present the vsag project
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

"""Tests for pyvsag.analyze: health report, rules and renderers.

These tests only use the pure-Python diagnosis modules and JSON fixtures, so
they do not need a native index.
"""

import json
import os
import re
import unicodedata
from pathlib import Path

import pytest

from pyvsag.analyze import FORMATS, LANGS, RULES_VERSION, Finding, Report, Thresholds
from pyvsag.analyze import build_report, render_report
from pyvsag.analyze.i18n import _ZH_LABELS, label, normalize_lang
from pyvsag.analyze.render import _TEXT_WIDTH, render_html, render_json, render_markdown
from pyvsag.analyze.render import render_text
from pyvsag.analyze.report import REPORT_VERSION, SEVERITY_ORDER, normalize_missed_recall
from pyvsag.analyze.rules import RULES, evaluate_rules, threshold_names

FIXTURE_DIR = Path(__file__).parent / "fixtures" / "analyze"

FIXTURES = (
    "hgraph_healthy.json",
    "hgraph_broken.json",
    "empty.json",
    "partial.json",
    "missed_never_reached.json",
    "missed_evicted.json",
    "missed_reorder.json",
    "missed_topk_cut.json",
    "missed_unknown.json",
    "missed_approximate.json",
    "missed_zero.json",
    "missed_skipped.json",
)

#: Fixtures that carry a missed-recall block the renderers must display.
MISSED_RECALL_FIXTURES = (
    "hgraph_broken.json",
    "missed_never_reached.json",
    "missed_evicted.json",
    "missed_reorder.json",
    "missed_topk_cut.json",
    "missed_unknown.json",
    "missed_approximate.json",
)

#: Fixtures whose rendered output is pinned byte for byte in
#: ``<name>.expected.{txt,md,html,json}`` next to the fixture.
GOLDEN_FIXTURES = ("hgraph_broken", "partial")

#: ``(render_report format, golden file suffix)`` pairs.
GOLDEN_FORMATS = (("text", "txt"), ("markdown", "md"), ("html", "html"), ("json", "json"))

UPDATE_GOLDEN = os.environ.get("PYVSAG_UPDATE_GOLDEN") == "1"


def load_fixture(name):
    with (FIXTURE_DIR / name).open(encoding="utf-8") as handle:
        return json.load(handle)


def report_from(payload):
    return build_report(
        stats=payload.get("stats", {}),
        analysis=payload.get("analysis"),
        missed_recall=payload.get("missed_recall"),
        index=payload.get("index"),
    )


def codes_of(report):
    return {finding.code for finding in report.findings}


# ---------------------------------------------------------------------------
# Fixture-driven rule expectations
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    "fixture_name, expected",
    [
        ("hgraph_healthy.json", set()),
        (
            "hgraph_broken.json",
            {
                "hgraph-components",
                "low-average-degree",
                "low-recall-base",
                "low-recall-query",
                "quantization-bias",
                "deleted-ratio",
                "duplicate-ratio",
                "missed-recall-never-reached",
            },
        ),
        ("empty.json", {"empty-index", "skipped-analysis:structure"}),
        (
            "partial.json",
            {"skipped-analysis:recall_query", "skipped-analysis:groundtruth"},
        ),
        # Missed-recall attribution: one fixture per dominant cause.
        ("missed_never_reached.json", {"missed-recall-never-reached"}),
        ("missed_evicted.json", {"missed-recall-evicted-from-candidates"}),
        ("missed_reorder.json", {"missed-recall-lost-in-reorder"}),
        ("missed_topk_cut.json", {"missed-recall-topk-cut"}),
        ("missed_unknown.json", {"missed-recall-unknown"}),
        # An approximate reference lowers the cause finding to info.
        (
            "missed_approximate.json",
            {"approximate-reference", "missed-recall-never-reached"},
        ),
        # No misses, and a non-HGraph index that skipped the attribution step.
        ("missed_zero.json", set()),
        ("missed_skipped.json", {"skipped-analysis:missed_recall"}),
    ],
)
def test_fixture_finding_codes(fixture_name, expected):
    report = report_from(load_fixture(fixture_name))
    assert isinstance(report, Report)
    assert codes_of(report) == expected


def test_healthy_index_summary_counts():
    report = report_from(load_fixture("hgraph_healthy.json"))
    assert report.findings == []
    assert report.summary_counts() == {"critical": 0, "warning": 0, "info": 0}
    assert report.index_type == "hgraph"


def test_broken_index_severities():
    report = report_from(load_fixture("hgraph_broken.json"))
    by_code = {finding.code: finding for finding in report.findings}

    assert by_code["low-recall-base"].severity == "critical"
    assert by_code["duplicate-ratio"].severity == "info"
    assert by_code["hgraph-components"].severity == "warning"
    assert by_code["deleted-ratio"].severity == "warning"
    assert "rebuild" in by_code["hgraph-components"].recommendation.lower()
    assert "reorder" in by_code["quantization-bias"].recommendation.lower()
    assert "rebuild" in by_code["deleted-ratio"].recommendation.lower()

    counts = report.summary_counts()
    assert counts["critical"] == 1
    assert counts["warning"] == 6
    assert counts["info"] == 1


def test_index_type_specific_rules_are_filtered():
    # HGraph stats for an unknown or another index type must not trigger the
    # HGraph-only rules.
    for index_type in ("", "other"):
        stats = dict(load_fixture("hgraph_broken.json")["stats"])
        if index_type:
            stats["_analysis"] = {"index_type": index_type, "analysis_type": "stats"}
        else:
            stats.pop("_analysis")
        report = build_report(stats=stats)
        assert report.index_type == index_type
        hgraph_only = {"hgraph-components", "low-average-degree", "duplicate-ratio"}
        assert not (hgraph_only & codes_of(report))
        # Generic rules still apply.
        assert "low-recall-base" in codes_of(report)


def test_stats_only_metadata_enables_index_rules():
    # Index.get_stats() embeds "_analysis" in the stats dict, so the
    # index-specific rules must fire without an explicit index argument.
    stats = load_fixture("hgraph_broken.json")["stats"]
    report = build_report(stats=stats)
    assert report.index is None or report.index == {}
    assert report.index_type == "hgraph"
    assert report.analysis_meta["index_type"] == "hgraph"
    assert report.analysis_meta["analysis_type"] == "stats"
    assert report.analysis_meta["status"] == "complete"
    codes = codes_of(report)
    assert {"hgraph-components", "low-average-degree", "duplicate-ratio"} <= codes


def test_analysis_metadata_overlays_stats_metadata():
    stats = {
        "_analysis": {
            "index_type": "hgraph",
            "analysis_type": "stats",
            "status": "complete",
            "skipped": {"groundtruth": "not provided"},
        }
    }
    analysis = {
        "_analysis": {
            "index_type": "hgraph",
            "analysis_type": "search",
            "status": "partial",
            "sample_count": 10,
            "skipped": {"recall_query": "groundtruth not provided"},
        }
    }
    report = build_report(stats=stats, analysis=analysis)
    assert report.analysis_meta["analysis_type"] == "search"
    assert report.analysis_meta["status"] == "partial"
    assert report.analysis_meta["sample_count"] == 10
    # Both skipped blocks are merged, the analysis copy winning on conflict.
    assert report.analysis_meta["skipped"] == {
        "groundtruth": "not provided",
        "recall_query": "groundtruth not provided",
    }


def test_stats_metadata_is_used_without_analysis():
    stats = {
        "total_count": 100,
        "recall_base": 0.5,
        "_analysis": {"index_type": "hgraph", "analysis_type": "stats", "status": "complete"},
    }
    report = build_report(stats=stats)
    assert report.index_type == "hgraph"
    assert "low-recall-base" in codes_of(report)


# ---------------------------------------------------------------------------
# Ordering and summaries
# ---------------------------------------------------------------------------


def test_sorted_findings_orders_by_severity_then_code():
    report = report_from(load_fixture("hgraph_broken.json"))
    ordered = report.sorted_findings()
    severities = [-SEVERITY_ORDER[finding.severity] for finding in ordered]
    assert severities == sorted(severities)
    # Within one severity the codes are ascending.
    for severity in SEVERITY_ORDER:
        codes = [finding.code for finding in ordered if finding.severity == severity]
        assert codes == sorted(codes)
    assert ordered[0].severity == "critical"


def test_finding_rejects_unknown_severity():
    with pytest.raises(ValueError):
        Finding(code="x", severity="fatal", title="t", detail="d")


# ---------------------------------------------------------------------------
# Defensiveness and empty indexes
# ---------------------------------------------------------------------------


def test_missing_stats_is_defensive():
    report = build_report(stats={})
    assert isinstance(report, Report)
    assert codes_of(report) == {"empty-index"}
    assert report.stats == {}


def test_empty_index_suppresses_metric_rules():
    stats = {
        "total_count": 0,
        "deleted_count": 10,
        "connect_components": 4,
        "average_degree": 1.0,
        "recall_base": 0.1,
        "recall_query": 0.1,
        "duplicate_ratio": 0.5,
        "quantization_bias_ratio": 0.9,
        "quantization_inversion_count_rate": 0.9,
    }
    analysis = {
        "_analysis": {
            "schema_version": 1,
            "index_type": "hgraph",
            "analysis_type": "search",
            "status": "complete",
            "consistency": "weak_snapshot",
            "skipped": {},
        },
        "recall_query": 0.1,
    }
    report = build_report(stats=stats, analysis=analysis, index={"index_name": "hgraph"})
    assert codes_of(report) == {"empty-index"}


def test_rules_ignore_non_numeric_values():
    junk = {
        "total_count": 1000,
        "connect_components": True,
        "maximal_component_size": [1, 2],
        "average_degree": {"x": 1},
        "recall_base": None,
        "recall_query": "0.1",
        "deleted_count": float("nan"),
        "duplicate_ratio": False,
        "quantization_bias_ratio": float("inf"),
        "quantization_inversion_count_rate": "high",
        "out_degree_distribution": ["a"],
    }
    report = build_report(stats=junk, index={"index_name": "hgraph"})
    assert isinstance(report, Report)
    assert report.findings == []


def test_evaluate_rules_accepts_custom_thresholds():
    report = report_from(load_fixture("hgraph_healthy.json"))
    assert "low-recall-base" not in codes_of(report)
    strict = evaluate_rules(report, Thresholds(low_recall_warning=0.99))
    codes = {finding.code for finding in strict}
    assert "low-recall-base" in codes


# ---------------------------------------------------------------------------
# Threshold overrides
# ---------------------------------------------------------------------------


def test_build_report_accepts_a_threshold_mapping():
    # 0.98 is healthy under the 0.90 default and too low under a 0.99 override.
    stats = load_fixture("hgraph_healthy.json")["stats"]
    assert "low-recall-base" not in codes_of(build_report(stats=stats))

    report = build_report(stats=stats, thresholds={"low_recall_warning": 0.99})
    by_code = {finding.code: finding for finding in report.findings}
    assert by_code["low-recall-base"].evidence["warning_threshold"] == 0.99


def test_build_report_accepts_a_thresholds_instance():
    stats = load_fixture("hgraph_healthy.json")["stats"]
    report = build_report(stats=stats, thresholds=Thresholds(low_recall_warning=0.99))
    assert "low-recall-base" in codes_of(report)


def test_build_report_accepts_a_partial_override():
    # Thresholds is replace()-based, so untouched fields keep their defaults.
    stats = load_fixture("hgraph_broken.json")["stats"]
    report = build_report(stats=stats, thresholds={"average_degree_warning": 1.0})
    assert "low-average-degree" not in codes_of(report)
    assert "hgraph-components" in codes_of(report)


def test_threshold_mapping_rejects_unknown_names():
    with pytest.raises(ValueError) as excinfo:
        build_report(stats={"total_count": 10}, thresholds={"recall_threshold": 0.9})
    message = str(excinfo.value)
    assert "recall_threshold" in message
    # The error lists the names that are accepted.
    assert "low_recall_warning" in message
    assert "min_max_component_ratio" in message


def test_thresholds_must_be_a_mapping_or_an_instance():
    with pytest.raises(TypeError, match="Thresholds instance or a mapping"):
        build_report(stats={"total_count": 10}, thresholds=[("low_recall_warning", 0.9)])


@pytest.mark.parametrize("value", ["0.9", None, True, [0.9]])
def test_threshold_values_must_be_numbers(value):
    with pytest.raises(TypeError, match="must be a number"):
        build_report(stats={"total_count": 10}, thresholds={"low_recall_warning": value})


@pytest.mark.parametrize("value", [float("nan"), float("inf")])
def test_threshold_values_must_be_finite(value):
    with pytest.raises(ValueError, match="must be finite"):
        build_report(stats={"total_count": 10}, thresholds={"low_recall_warning": value})


def test_int_threshold_override_stays_usable():
    stats = load_fixture("hgraph_broken.json")["stats"]
    assert "low-average-degree" in codes_of(build_report(stats=stats))
    report = build_report(stats=stats, thresholds={"average_degree_warning": 1})
    assert "low-average-degree" not in codes_of(report)


def test_rules_are_exported_and_documented():
    codes = {rule.code for rule in RULES}
    assert {
        "hgraph-components",
        "isolated-nodes",
        "low-average-degree",
        "low-recall-base",
        "low-recall-query",
        "quantization-bias",
        "quantization-inversion",
        "deleted-ratio",
        "duplicate-ratio",
        "skipped-analysis",
        "approximate-reference",
        "empty-index",
    } <= codes
    for rule in RULES:
        assert callable(rule.check)
        assert rule.severity in SEVERITY_ORDER
        assert rule.description


# ---------------------------------------------------------------------------
# Documentation sync
# ---------------------------------------------------------------------------

REPO_ROOT = Path(__file__).resolve().parents[2]
DOC_LANG_DIRS = ("en", "zh")


def _doc_path(lang):
    return REPO_ROOT / "docs" / "docs" / lang / "src" / "resources" / "analyze_index.md"


def _default_spellings(value):
    """Accepted ways to spell a default in the docs (0.9 may be written 0.90)."""
    if isinstance(value, int):
        return (str(value),)
    spellings = ["%r" % value]
    rounded = "%.2f" % value
    if float(rounded) == value:
        spellings.append(rounded)
    return tuple(dict.fromkeys(spellings))


def _documents_default(text, name, value):
    """True when the docs state ``name`` = its default, ignoring JSON examples.

    The pattern requires the backticked field name, an ``=`` sign and the value
    followed by a non-digit, so an override example such as
    ``{"low_recall_warning": 0.95}`` does not count as documenting the default.
    """
    for spelling in _default_spellings(value):
        pattern = r"`%s`\s*=\s*%s(?![0-9.])" % (re.escape(name), re.escape(spelling))
        if re.search(pattern, text):
            return True
    return False


@pytest.mark.parametrize("lang", DOC_LANG_DIRS)
def test_docs_list_every_rule_and_threshold(lang):
    path = _doc_path(lang)
    if not path.exists():
        pytest.skip("website docs are not part of this checkout")
    text = path.read_text(encoding="utf-8")

    # Every registered rule is documented.
    for rule in RULES:
        assert rule.code in text, "rule %s is missing from %s" % (rule.code, path)

    # Every threshold is documented with its current default.
    for name in threshold_names():
        default = getattr(Thresholds(), name)
        assert "`%s`" % name in text, "threshold %s is missing from %s" % (name, path)
        assert _documents_default(text, name, default), (
            "threshold %s is not documented as `%s` = %r in %s" % (name, name, default, path)
        )

    # The rule version is stated.
    assert "RULES_VERSION = %d" % RULES_VERSION in text


def test_doc_sync_check_rejects_a_drifted_default():
    # Guard the guard: the documented=default check must fail when the code
    # default moves away from what the docs state.
    text = "| `low_recall_warning` = 0.90 | `min_max_component_ratio` = 0.99 |\n"
    assert _documents_default(text, "low_recall_warning", 0.90)
    assert not _documents_default(text, "low_recall_warning", 0.95)
    assert _documents_default(text, "min_max_component_ratio", 0.99)
    assert not _documents_default(text, "min_max_component_ratio", 0.995)
    # An override example alone does not document the default.
    example = 'thresholds={"low_recall_warning": 0.95}\n'
    assert not _documents_default(example, "low_recall_warning", 0.95)


def test_rules_version_is_an_int():
    assert isinstance(RULES_VERSION, int) and not isinstance(RULES_VERSION, bool)
    assert RULES_VERSION >= 1


# ---------------------------------------------------------------------------
# Statistic-shape regressions (the shapes come from src/analyzer/*.cpp)
# ---------------------------------------------------------------------------


def test_hgraph_single_component_with_deleted_slots_is_not_fragmented():
    # GetComponentCount() skips removed ids, so maximal_component_size can be
    # smaller than total_count while the graph is still a single component.
    stats = {
        "total_count": 1000,
        "deleted_count": 50,
        "connect_components": 1,
        "maximal_component_size": 950,
        "_analysis": {"index_type": "hgraph", "analysis_type": "stats"},
    }
    report = build_report(stats=stats)
    assert "hgraph-components" not in codes_of(report)


def test_hgraph_component_ratio_uses_reachable_slots():
    # 500 deleted slots and 500 duplicates leave 0 reachable slots out of 2000;
    # the largest component covers all of them, so only the two-component reason
    # is reported and the ratio is not treated as fragmentation.
    stats = {
        "total_count": 1000,
        "deleted_count": 500,
        "duplicate_ratio": 0.0,
        "connect_components": 2,
        "maximal_component_size": 500,
        "_analysis": {"index_type": "hgraph", "analysis_type": "stats"},
    }
    report = build_report(stats=stats)
    by_code = {finding.code: finding for finding in report.findings}
    finding = by_code["hgraph-components"]
    assert finding.evidence["denominator"] == 500
    assert "connect_components=2" in finding.detail
    assert "reachable slots" not in finding.detail

    # Without the tombstones the largest component only covers half the index.
    stats = dict(stats, deleted_count=0, maximal_component_size=500, total_count=1000)
    report = build_report(stats=stats)
    finding = {item.code: item for item in report.findings}["hgraph-components"]
    assert "reachable slots" in finding.detail


def test_hgraph_component_ratio_ignores_duplicate_slots():
    # duplicate_ratio == duplicate_count / total_count and duplicates are skipped
    # by GetComponentCount(), so they must not count as unreachable slots.
    stats = {
        "total_count": 1000,
        "deleted_count": 0,
        "duplicate_ratio": 0.5,
        "connect_components": 2,
        "maximal_component_size": 500,
        "_analysis": {"index_type": "hgraph", "analysis_type": "stats"},
    }
    report = build_report(stats=stats)
    finding = {item.code: item for item in report.findings}["hgraph-components"]
    assert finding.evidence["denominator"] == 500


# ---------------------------------------------------------------------------
# Reference handling
# ---------------------------------------------------------------------------


def test_partial_analysis_skipped_findings():
    report = report_from(load_fixture("partial.json"))
    by_code = {finding.code: finding for finding in report.findings}
    assert by_code["skipped-analysis:recall_query"].severity == "info"
    detail = by_code["skipped-analysis:recall_query"].detail
    assert "not evaluated: groundtruth not provided" in detail
    # A skipped recall analysis means the reference is unavailable, not unknown.
    assert report.reference["type"] == "none"
    assert "groundtruth" in report.reference["note"]
    assert report.analysis_meta["status"] == "partial"


def test_approximate_reference_fires():
    payload = load_fixture("hgraph_healthy.json")
    payload["analysis"]["missed_recall"]["reference"] = {
        "type": "approximate",
        "source": "base",
    }
    report = report_from(payload)
    by_code = {finding.code: finding for finding in report.findings}
    assert "approximate-reference" in by_code
    assert by_code["approximate-reference"].severity == "info"
    assert report.reference["type"] == "approximate"


def test_unknown_reference_does_not_fire():
    report = build_report(stats={"total_count": 10})
    assert report.reference["type"] == "unknown"
    assert "approximate-reference" not in codes_of(report)


# ---------------------------------------------------------------------------
# Missed-recall attribution
# ---------------------------------------------------------------------------

#: Cause buckets in the order the native analyzer emits them; also the
#: tie-break order the report ranks causes by.
MISSED_CAUSES = (
    "never_reached",
    "evicted_from_candidates",
    "lost_in_reorder",
    "topk_cut",
    "unknown",
)


def missed_block(counts, *, missed_total=None, reference=("exact", "groundtruth"),
                 quantization=None, samples=None):
    """Build a minimal native-shaped missed-recall block for a rule test."""
    total = missed_total if missed_total is not None else sum(counts.values())
    return {
        "reference": {"type": reference[0], "source": reference[1]},
        "queries_analyzed": 20,
        "expected_total": 100,
        "missed_total": total,
        "excluded": {"removed": 0, "filtered_out": 0},
        "summary": {
            cause: {
                "count": counts.get(cause, 0),
                "ratio": (counts.get(cause, 0) / total) if total else 0.0,
            }
            for cause in MISSED_CAUSES
        },
        "quantization": quantization
        or {"evaluated": False, "contributor_count": 0, "reason": "no precise vectors"},
        "samples": samples or [],
    }


def hgraph_report(block, **kwargs):
    """Build a report for a healthy HGraph index carrying ``block``."""
    return build_report(
        stats={
            "total_count": 1000,
            "average_degree": 16.0,
            "_analysis": {"index_type": "hgraph", "analysis_type": "search"},
        },
        analysis={"_analysis": {"analysis_type": "search"}, "missed_recall": block},
        **kwargs,
    )


def missed_section(text):
    """Return the rendered output from the ``Missed recall`` heading onwards."""
    marker = text.find("Missed recall")
    return text[marker:] if marker >= 0 else ""


def cause_rank(text):
    """Return the causes of ``text`` in the order they first appear."""
    section = missed_section(text)
    positions = [
        (section.find(cause), cause) for cause in MISSED_CAUSES if section.find(cause) >= 0
    ]
    return [cause for _, cause in sorted(positions)]


def test_missed_recall_is_read_from_the_analysis_dict():
    payload = load_fixture("missed_never_reached.json")
    # The native analyzer emits the block at the root of the analysis JSON.
    assert "missed_recall" not in payload
    report = report_from(payload)

    block = report.missed_recall
    assert list(block["summary"]) == list(MISSED_CAUSES)
    assert block["queries_analyzed"] == 100
    assert block["expected_total"] == 1000
    assert block["missed_total"] == 50
    assert block["excluded"] == {"removed": 8, "filtered_out": 3}
    assert block["summary"]["never_reached"] == {
        "count": 31,
        "ratio": pytest.approx(0.62),
    }
    assert block["quantization"]["evaluated"] is False
    assert "lossless" in block["quantization"]["reason"]
    assert len(block["samples"]) == 3
    assert report.reference == {"type": "exact", "source": "groundtruth", "note": ""}


def test_explicit_missed_recall_argument_wins_over_the_analysis_block():
    payload = load_fixture("missed_never_reached.json")
    explicit = {
        "reference": {"type": "approximate", "source": "base"},
        "missed_total": 4,
        "summary": {"never_reached": {"count": 4, "ratio": 1.0}},
    }
    report = build_report(
        stats=payload["stats"], analysis=payload["analysis"], missed_recall=explicit
    )
    assert report.missed_recall["missed_total"] == 4
    assert report.missed_recall["expected_total"] == 0
    assert report.reference["type"] == "approximate"


def test_missed_recall_is_normalised_when_parts_are_missing():
    report = build_report(
        stats={"total_count": 10},
        missed_recall={"reference": {"type": "exact", "source": "groundtruth"}},
    )
    block = report.missed_recall
    assert list(block["summary"]) == list(MISSED_CAUSES)
    assert all(entry == {"count": 0, "ratio": 0.0} for entry in block["summary"].values())
    assert block["excluded"] == {"removed": 0, "filtered_out": 0}
    assert block["quantization"] == {
        "evaluated": False,
        "contributor_count": 0,
        "reason": "",
    }
    assert block["samples"] == []
    assert report.findings == []
    # Normalisation is idempotent, so a rebuilt report round-trips unchanged.
    payload = report.to_dict()
    assert Report.from_dict(payload).to_dict() == payload


def test_skipped_missed_recall_keeps_the_recall_reference():
    # Regression: a skipped attribution step (non-HGraph index) must not turn an
    # exact recall reference into "none".
    report = report_from(load_fixture("missed_skipped.json"))
    assert report.reference["type"] == "exact"
    assert report.reference["note"] == ""
    assert report.missed_recall is None
    assert report.analysis_meta["skipped"]["missed_recall"].startswith(
        "missed-recall attribution"
    )
    assert codes_of(report) == {"skipped-analysis:missed_recall"}


@pytest.mark.parametrize(
    "fixture_name, code, cause, severity",
    [
        ("missed_never_reached.json", "missed-recall-never-reached", "never_reached", "warning"),
        (
            "missed_evicted.json",
            "missed-recall-evicted-from-candidates",
            "evicted_from_candidates",
            "warning",
        ),
        (
            "missed_reorder.json",
            "missed-recall-lost-in-reorder",
            "lost_in_reorder",
            "warning",
        ),
        ("missed_topk_cut.json", "missed-recall-topk-cut", "topk_cut", "warning"),
        ("missed_unknown.json", "missed-recall-unknown", "unknown", "info"),
    ],
)
def test_missed_recall_rules_fire_for_the_dominant_cause(fixture_name, code, cause, severity):
    report = report_from(load_fixture(fixture_name))
    fired = {
        finding.code
        for finding in report.findings
        if finding.code.startswith("missed-recall")
    }
    assert fired == {code}

    finding = next(item for item in report.findings if item.code == code)
    block = report.missed_recall
    assert finding.severity == severity
    assert finding.evidence["cause"] == cause
    assert finding.evidence["count"] == block["summary"][cause]["count"]
    assert finding.evidence["missed_total"] == block["missed_total"]
    assert finding.evidence["share"] == pytest.approx(block["summary"][cause]["ratio"])
    assert finding.evidence["reference_type"] == block["reference"]["type"]
    assert str(block["missed_total"]) in finding.detail
    assert finding.recommendation


def missed_finding(report, code):
    return next(finding for finding in report.findings if finding.code == code)


def test_missed_recall_eviction_advice_never_enables_reorder():
    # ``quantization.evaluated`` is only true when HGraph already keeps a lossless
    # precise copy and reorders, so the contributor branch must not suggest
    # enabling reorder: it points at finer search codes instead.
    evicted = missed_finding(
        report_from(load_fixture("missed_evicted.json")),
        "missed-recall-evicted-from-candidates",
    )
    assert evicted.evidence["quantization_evaluated"] is True
    assert evicted.evidence["quantization_contributor_count"] == 9
    assert "9" in evicted.detail
    recommendation = evicted.recommendation.lower()
    assert "enable reorder" not in recommendation
    assert "finer search codes" in recommendation
    assert "base_quantization_type" in recommendation
    assert "ef_search" in recommendation

    # Without quantization evidence the eviction advice stays structural.
    without_quantization = hgraph_report(
        missed_block({"evicted_from_candidates": 30, "never_reached": 20})
    )
    finding = missed_finding(without_quantization, "missed-recall-evicted-from-candidates")
    assert "reorder" not in finding.recommendation.lower()
    assert "ef_search" in finding.recommendation
    assert "contributor" not in finding.detail

    never = missed_finding(
        report_from(load_fixture("missed_never_reached.json")),
        "missed-recall-never-reached",
    )
    assert "ef_search" in never.recommendation
    assert "reorder" not in never.recommendation.lower()


def test_missed_recall_lost_in_reorder_advice_targets_the_reorder_stage():
    finding = missed_finding(
        report_from(load_fixture("missed_reorder.json")),
        "missed-recall-lost-in-reorder",
    )
    recommendation = finding.recommendation.lower()
    assert "reorder pool" in recommendation
    assert "precise reorder codes" in recommendation
    assert "precise_quantization_type" in recommendation
    assert "enable reorder" not in recommendation
    assert "reorder" in finding.detail.lower()


def test_missed_recall_topk_cut_advice_depends_on_the_quantization_reason():
    lossy = hgraph_report(
        missed_block(
            {"topk_cut": 40, "never_reached": 10},
            quantization={
                "evaluated": False,
                "contributor_count": 0,
                "reason": "hgraph keeps no lossless precise copy separate from its search codes",
            },
        )
    )
    finding = missed_finding(lossy, "missed-recall-topk-cut")
    recommendation = finding.recommendation.lower()
    assert "no reorder step re-ranked" in finding.detail
    assert "enable precise reorder" in recommendation
    assert "use_reorder" in recommendation
    assert "finer search codes" in recommendation
    assert "genuine near-ties" not in recommendation

    lossless = hgraph_report(
        missed_block(
            {"topk_cut": 40, "never_reached": 10},
            quantization={
                "evaluated": False,
                "contributor_count": 0,
                "reason": "the search codes are lossless",
            },
        )
    )
    finding = missed_finding(lossless, "missed-recall-topk-cut")
    recommendation = finding.recommendation.lower()
    assert "genuine near-ties" in recommendation
    assert "raise topk" in recommendation
    assert "reorder" not in recommendation
    assert finding.evidence["quantization_reason"] == "the search codes are lossless"

    # A quantization contributor count never switches the top-k advice: the two
    # causes cannot co-occur (topk_cut needs no reorder, contributors need one).
    with_contributors = hgraph_report(
        missed_block(
            {"topk_cut": 40, "never_reached": 10},
            quantization={"evaluated": True, "contributor_count": 7},
        )
    )
    finding = missed_finding(with_contributors, "missed-recall-topk-cut")
    assert "enable precise reorder" in finding.recommendation.lower()
    assert "contributor" not in finding.detail


def test_missed_recall_approximate_reference_lowers_severity():
    report = report_from(load_fixture("missed_approximate.json"))
    finding = next(
        item for item in report.findings if item.code == "missed-recall-never-reached"
    )
    assert finding.severity == "info"
    assert finding.evidence["reference_type"] == "approximate"
    assert "approximate" in finding.detail.lower()


def test_missed_recall_rules_respect_the_minimum_miss_count():
    report = hgraph_report(missed_block({"never_reached": 3}))
    assert not [code for code in codes_of(report) if code.startswith("missed-recall")]


def test_missed_recall_rules_respect_the_dominant_share():
    block = missed_block({"never_reached": 10, "unknown": 40})
    report = hgraph_report(block)
    fired = {code for code in codes_of(report) if code.startswith("missed-recall")}
    assert fired == {"missed-recall-unknown"}

    relaxed = hgraph_report(block, thresholds={"missed_recall_dominant_share": 0.1})
    assert "missed-recall-never-reached" in codes_of(relaxed)

    strict = hgraph_report(block, thresholds={"missed_recall_min_misses": 100})
    assert not [code for code in codes_of(strict) if code.startswith("missed-recall")]


def test_approximate_reference_samples_carry_no_true_distance():
    report = report_from(load_fixture("missed_approximate.json"))
    samples = report.missed_recall["samples"]
    assert samples
    assert all("true_distance" not in sample for sample in samples)
    assert normalize_missed_recall(report.missed_recall) == report.missed_recall
    for fmt in ("text", "markdown", "html"):
        rendered = render_report(report, fmt)
        assert "Missed recall" in rendered
        assert "rue distance" not in rendered and "true_distance" not in rendered
        assert "None" not in rendered


def test_missed_recall_keeps_64_bit_labels_exact():
    payload = load_fixture("missed_never_reached.json")
    label = 2**53 + 1
    payload["analysis"]["missed_recall"]["samples"][0]["label"] = label
    report = report_from(payload)
    assert report.missed_recall["samples"][0]["label"] == label
    assert json.loads(render_report(report, "json"))["missed_recall"]["samples"][0]["label"] == label
    for fmt in ("text", "markdown", "html"):
        assert str(label) in render_report(report, fmt)


def test_missed_recall_zero_misses_raises_no_finding():
    report = report_from(load_fixture("missed_zero.json"))
    assert not [code for code in codes_of(report) if code.startswith("missed-recall")]


@pytest.mark.parametrize("fmt", FORMATS)
@pytest.mark.parametrize("fixture_name", MISSED_RECALL_FIXTURES)
def test_missed_recall_section_is_rendered(fixture_name, fmt):
    report = report_from(load_fixture(fixture_name))
    text = render_report(report, fmt)
    block = report.missed_recall

    if fmt == "json":
        payload = json.loads(text)
        assert payload["missed_recall"]["missed_total"] == block["missed_total"]
        assert payload["missed_recall"]["summary"] == block["summary"]
        assert payload["missed_recall"]["reference"] == block["reference"]
        return

    assert "Missed recall" in text
    assert str(block["queries_analyzed"]) in text
    assert str(block["expected_total"]) in text
    assert str(block["missed_total"]) in text
    assert str(block["excluded"]["removed"]) in text
    assert block["reference"]["type"] in text
    assert block["reference"]["source"] in text
    for cause in MISSED_CAUSES:
        entry = block["summary"][cause]
        assert cause in text
        assert str(entry["count"]) in text
        assert "%.1f%%" % (entry["ratio"] * 100.0) in text
    quantization = block["quantization"]
    if quantization["evaluated"]:
        assert "contributor count: %d" % quantization["contributor_count"] in text
    else:
        # The text renderer wraps long reasons, so compare with collapsed whitespace.
        assert "not evaluated: %s" % quantization["reason"] in " ".join(text.split())
    for sample in block["samples"]:
        assert sample["cause"] in text
        if "true_distance" in sample:
            assert str(sample["true_distance"]) in text


@pytest.mark.parametrize("fmt", ("text", "markdown", "html"))
@pytest.mark.parametrize(
    "fixture_name, expected",
    [
        # never_reached and evicted_from_candidates lead on count.
        ("missed_never_reached.json", None),
        (
            "missed_evicted.json",
            # 28 evictions, then a three-way tie at 6 broken by the canonical order.
            [
                "evicted_from_candidates",
                "never_reached",
                "lost_in_reorder",
                "topk_cut",
                "unknown",
            ],
        ),
        (
            "missed_reorder.json",
            ["lost_in_reorder", "evicted_from_candidates", "never_reached", "topk_cut", "unknown"],
        ),
        (
            "missed_topk_cut.json",
            ["topk_cut", "never_reached", "evicted_from_candidates", "lost_in_reorder", "unknown"],
        ),
        (
            "missed_unknown.json",
            ["unknown", "never_reached", "evicted_from_candidates", "lost_in_reorder", "topk_cut"],
        ),
    ],
)
def test_missed_recall_causes_are_ranked(fixture_name, expected, fmt):
    report = report_from(load_fixture(fixture_name))
    text = render_report(report, fmt)
    ranked = cause_rank(text)
    if expected is None:
        expected = [
            "never_reached",
            "evicted_from_candidates",
            "lost_in_reorder",
            "topk_cut",
            "unknown",
        ]
    assert ranked == expected


@pytest.mark.parametrize("fmt", ("text", "markdown", "html"))
def test_missed_recall_zero_misses_is_reported(fmt):
    report = report_from(load_fixture("missed_zero.json"))
    section = missed_section(render_report(report, fmt))
    assert "no misses" in section.lower()
    assert "0" in section


@pytest.mark.parametrize("fmt", ("text", "markdown", "html"))
def test_missed_recall_skipped_is_reported(fmt):
    report = report_from(load_fixture("missed_skipped.json"))
    text = render_report(report, fmt)
    assert "Missed recall" in text
    assert (
        "not evaluated: missed-recall attribution is only implemented for HGraph" in text
    )


def test_missed_recall_skipped_is_reported_in_json():
    report = report_from(load_fixture("missed_skipped.json"))
    payload = json.loads(render_report(report, "json"))
    assert "missed_recall" not in payload
    skipped = payload["analysis"]["_analysis"]["skipped"]
    assert "missed_recall" in skipped


@pytest.mark.parametrize("fmt", ("text", "markdown", "html"))
def test_missed_recall_approximate_reference_is_flagged(fmt):
    report = report_from(load_fixture("missed_approximate.json"))
    section = missed_section(render_report(report, fmt))
    assert "approximate reference" in section


@pytest.mark.parametrize("fmt", ("text", "markdown", "html"))
def test_missed_recall_section_is_absent_without_a_block(fmt):
    report = build_report(
        stats={"total_count": 10, "_analysis": {"index_type": "hgraph"}}
    )
    assert "Missed recall" not in render_report(report, fmt)


def test_missed_recall_block_is_not_dumped_into_the_metrics():
    report = report_from(load_fixture("missed_never_reached.json"))
    text = render_text(report)
    assert not re.search(r"^missed_recall\s+:", text, re.MULTILINE)
    assert '"excluded"' not in text


# ---------------------------------------------------------------------------
# Serialisation
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("fixture_name", FIXTURES)
def test_to_dict_from_dict_round_trip(fixture_name):
    report = report_from(load_fixture(fixture_name))
    payload = report.to_dict()
    assert payload["report_version"] == REPORT_VERSION == 1
    assert json.loads(json.dumps(payload)) == payload
    restored = Report.from_dict(payload)
    assert restored.to_dict() == payload


def test_to_dict_omits_missing_optional_sections():
    report = build_report(stats={"total_count": 10})
    payload = report.to_dict()
    assert "analysis" not in payload
    assert "missed_recall" not in payload
    assert "ai" not in payload
    assert payload["stats"] == {"total_count": 10}
    assert payload["findings"] == []

    restored = Report.from_dict(payload)
    assert restored.analysis is None
    assert restored.missed_recall is None
    assert restored.ai is None


def test_to_dict_never_emits_none_stats():
    payload = Report(stats=None, findings=[]).to_dict()
    assert payload["stats"] == {}


# ---------------------------------------------------------------------------
# Renderers
# ---------------------------------------------------------------------------


def test_render_report_dispatch():
    report = report_from(load_fixture("hgraph_broken.json"))
    for fmt in FORMATS:
        output = render_report(report, fmt)
        assert isinstance(output, str)
        assert output
    assert render_report(report, "TEXT") == render_text(report)


def test_render_report_rejects_unknown_format():
    report = report_from(load_fixture("hgraph_healthy.json"))
    with pytest.raises(ValueError, match="unsupported format"):
        render_report(report, "yaml")


def test_render_json_parses():
    report = report_from(load_fixture("hgraph_broken.json"))
    text = render_json(report)
    assert text.endswith("\n")
    assert json.loads(text) == report.to_dict()


def test_render_text_is_ascii_and_labelled():
    report = report_from(load_fixture("hgraph_broken.json"))
    text = render_text(report)
    assert text.isascii()
    for label in ("CRITICAL", "WARNING", "INFO"):
        assert label in text
    assert "Findings" in text
    assert "Metrics" in text
    assert "Missed recall" in text
    assert max(len(line) for line in text.splitlines()) < 100


def test_render_markdown_labels_severities():
    report = report_from(load_fixture("hgraph_broken.json"))
    text = render_markdown(report)
    assert text.startswith("# VSAG index diagnosis report")
    assert "**CRITICAL**" in text
    assert "**WARNING**" in text
    assert "**INFO**" in text
    assert "## Findings" in text


def test_render_html_is_self_contained():
    report = report_from(load_fixture("hgraph_broken.json"))
    text = render_html(report)
    assert text.startswith("<!DOCTYPE html>")
    assert '<meta charset="utf-8">' in text
    assert "<style>" in text
    assert 'class="finding severity-critical"' in text
    for forbidden in ("http://", "https://", "<script"):
        assert forbidden not in text


def test_render_html_escapes_values():
    stats = {"total_count": 10, "recall_base": 0.5}
    report = build_report(
        stats=stats,
        index={"index_name": "<script>alert(1)</script>", "dim": 8},
    )
    text = render_html(report)
    assert "<script>alert" not in text
    assert "&lt;script&gt;" in text


@pytest.mark.parametrize("fixture_name", FIXTURES)
def test_renderers_never_raise(fixture_name):
    report = report_from(load_fixture(fixture_name))
    for fmt in FORMATS:
        assert render_report(report, fmt)


def test_renderers_handle_minimal_report():
    report = build_report(stats={})
    for fmt in FORMATS:
        assert render_report(report, fmt)


# ---------------------------------------------------------------------------
# Golden output
# ---------------------------------------------------------------------------
#
# Regenerate after an intentional rendering change with:
#   PYVSAG_UPDATE_GOLDEN=1 python3 -m pytest tests/python/test_analyze_report.py
#
# The renderers are deterministic: they never read the clock, never use random
# ordering (findings are sorted by severity and code, mapping keys are sorted
# where the order is not part of the data) and never emit absolute paths.


@pytest.mark.parametrize("fixture_name", GOLDEN_FIXTURES)
@pytest.mark.parametrize("fmt,extension", GOLDEN_FORMATS)
def test_renderer_matches_golden_file(fixture_name, fmt, extension):
    report = report_from(load_fixture(fixture_name + ".json"))
    output = render_report(report, fmt)
    path = FIXTURE_DIR / ("%s.expected.%s" % (fixture_name, extension))
    if UPDATE_GOLDEN:
        with path.open("w", encoding="utf-8", newline="\n") as handle:
            handle.write(output)
    expected = path.read_text(encoding="utf-8")
    assert output == expected, "golden mismatch in %s; re-run with PYVSAG_UPDATE_GOLDEN=1" % (
        path.name
    )


@pytest.mark.parametrize("fixture_name", GOLDEN_FIXTURES)
def test_golden_output_is_deterministic(fixture_name):
    first = report_from(load_fixture(fixture_name + ".json"))
    second = report_from(load_fixture(fixture_name + ".json"))
    for fmt in FORMATS:
        assert render_report(first, fmt) == render_report(second, fmt)


def test_ai_section_is_labelled():
    report = build_report(
        stats={"total_count": 10},
        ai={"summary": "the index looks fine", "confidence": 0.5},
    )
    assert report.ai is not None
    text = render_text(report)
    assert "AI analysis" in text
    assert "verify independently" in text
    assert "AI analysis" in render_markdown(report)
    assert "AI analysis" in render_html(report)
    assert report.to_dict()["ai"] == {"summary": "the index looks fine", "confidence": 0.5}


# ---------------------------------------------------------------------------
# Review regressions
# ---------------------------------------------------------------------------


def _meta(index_type, **extra):
    return dict({"index_type": index_type, "analysis_type": "stats"}, **extra)


def test_json_string_inputs_match_dict_inputs():
    payload = load_fixture("hgraph_broken.json")
    from_dicts = report_from(payload)
    from_text = build_report(
        stats=json.dumps(payload["stats"]),
        analysis=json.dumps(payload["analysis"]).encode("utf-8"),
        missed_recall=json.dumps(payload["analysis"]["missed_recall"]),
        index=json.dumps(payload.get("index", {})),
    )
    assert from_text.to_dict() == from_dicts.to_dict()
    with pytest.raises(ValueError, match="stats"):
        build_report(stats="not json")
    with pytest.raises(ValueError, match="JSON object"):
        build_report(stats="[1, 2]")


def test_skipped_unrelated_recall_keeps_the_recorded_reference():
    analysis = {
        "_analysis": {
            "analysis_type": "search",
            "reference": "approximate",
            "skipped": {"quantization_bias_ratio": "quantization disabled"},
        },
        "recall_query": 0.95,
    }
    report = build_report(
        stats={"_analysis": _meta("hgraph"), "total_count": 10}, analysis=analysis
    )
    assert report.reference["type"] == "approximate"
    finding = next(item for item in report.findings if item.code == "approximate-reference")
    assert "upper" not in finding.detail and "no guaranteed bound" in finding.detail

    skipped_query = {"_analysis": {"skipped": {"recall_query": "no ground truth"}}}
    report = build_report(stats={"total_count": 10}, analysis=skipped_query)
    assert report.reference["type"] == "none"
    assert report.reference["note"] == "no ground truth"


def test_metric_rows_keep_both_scopes_of_a_shared_key():
    report = build_report(
        stats={"_analysis": _meta("hgraph"), "total_count": 10, "time_cost_query": 1.8},
        analysis={"_analysis": {"analysis_type": "search"}, "time_cost_query": 2.2},
    )
    text = render_text(report)
    assert re.search(r"time_cost_query\s+: 1\.8", text)
    assert re.search(r"time_cost_query \(analysis\)\s*: 2\.2", text)


def test_long_dict_values_are_marked_as_truncated():
    from pyvsag.analyze.render import _value_text

    text = _value_text({"key_%d" % number: number for number in range(20)})
    assert len(text) == 60 and text.endswith("...")
    assert _value_text({"a": 1}) == '{"a": 1}'


def test_thresholds_instance_values_are_validated():
    with pytest.raises(ValueError, match="finite"):
        build_report(stats={}, thresholds=Thresholds(low_recall_warning=float("nan")))
    with pytest.raises(TypeError, match="number"):
        build_report(stats={}, thresholds=Thresholds(low_recall_warning="0.9"))


@pytest.mark.parametrize(
    "stats, code",
    (
        ({"deleted_count": 300}, "deleted-ratio"),
        ({"out_degree_distribution": [50, 10], "average_degree": 10}, "isolated-nodes"),
    ),
)
def test_ratio_rules_need_a_total_count(stats, code):
    report = build_report(stats=dict(stats, _analysis=_meta("hgraph")))
    assert code not in codes_of(report)
    report = build_report(stats=dict(stats, _analysis=_meta("hgraph"), total_count=100))
    assert code in codes_of(report)


# ---------------------------------------------------------------------------
# Report language (en / zh)
# ---------------------------------------------------------------------------

CJK_RE = re.compile(r"[\u4e00-\u9fff]")


def _display_width(text):
    """Display width used by the plain-text renderer (CJK wide characters count 2)."""
    return sum(
        2 if unicodedata.east_asian_width(ch) in ("W", "F") else 1 for ch in text
    )


def _zh_report_from(payload):
    return build_report(
        stats=payload.get("stats", {}),
        analysis=payload.get("analysis"),
        missed_recall=payload.get("missed_recall"),
        index=payload.get("index"),
        lang="zh",
    )


def _synthetic_rule_reports(lang="en"):
    """Minimal reports for the rules the JSON fixtures do not exercise."""
    hgraph_meta = {"index_type": "hgraph", "analysis_type": "search"}
    return {
        "isolated-nodes": build_report(
            stats={
                "total_count": 100,
                "out_degree_distribution": [10],
                "average_degree": 16.0,
                "_analysis": hgraph_meta,
            },
            lang=lang,
        ),
        "quantization-inversion": build_report(
            stats={
                "total_count": 100,
                "quantization_inversion_count_rate": 0.25,
                "_analysis": hgraph_meta,
            },
            lang=lang,
        ),
        "topk-cut-lossless": hgraph_report(
            missed_block(
                {"topk_cut": 40, "never_reached": 10},
                quantization={
                    "evaluated": False,
                    "contributor_count": 0,
                    "reason": "the search codes are lossless",
                },
            ),
            lang=lang,
        ),
    }


def _rich_zh_report():
    """A zh report carrying findings, metrics, skipped steps, misses and AI text."""
    payload = load_fixture("hgraph_broken.json")
    stats = dict(payload["stats"])
    meta = dict(stats.get("_analysis") or {})
    meta["skipped"] = {"structure": "skipped for test"}
    stats["_analysis"] = meta
    return build_report(
        stats=stats,
        analysis=payload.get("analysis"),
        missed_recall=payload.get("missed_recall"),
        index=payload.get("index"),
        ai={"summary": "index looks fine", "confidence": 0.5},
        lang="zh",
    )


def test_normalize_lang():
    assert LANGS == ("en", "zh")
    assert normalize_lang(None) == "en"
    assert normalize_lang("en") == "en"
    assert normalize_lang("EN") == "en"
    assert normalize_lang("zh") == "zh"
    assert normalize_lang(" Zh ") == "zh"
    for bad in ("fr", "", "english", 1, ["zh"]):
        with pytest.raises(ValueError, match="unsupported report language"):
            normalize_lang(bad)
    with pytest.raises(ValueError, match="unsupported report language"):
        build_report(stats={}, lang="fr")


def test_label_translates_only_fixed_english_text():
    assert label("Findings", "zh") == "发现"
    assert label("Findings", "en") == "Findings"
    assert label("Findings", "fr") == "Findings"
    assert label("unknown", "zh") == "unknown"
    assert label("CRITICAL", "zh") == "CRITICAL"
    assert label("never_reached", "zh") == "never_reached"
    for key, value in _ZH_LABELS.items():
        assert CJK_RE.search(value), key


def test_fixtures_and_synthetics_exercise_every_rule():
    covered = {
        finding.code.split(":")[0]
        for name in FIXTURES
        for finding in report_from(load_fixture(name)).findings
    }
    for report in _synthetic_rule_reports().values():
        covered.update(finding.code.split(":")[0] for finding in report.findings)
    assert {rule.code for rule in RULES} <= covered


@pytest.mark.parametrize("fixture_name", FIXTURES)
def test_zh_report_translates_findings_and_keeps_the_data(fixture_name):
    payload = load_fixture(fixture_name)
    en = report_from(payload)
    zh = _zh_report_from(payload)
    assert en.lang == "en" and zh.lang == "zh"
    assert [(f.code, f.severity, f.evidence) for f in zh.findings] == [
        (f.code, f.severity, f.evidence) for f in en.findings
    ]
    for finding in zh.findings:
        assert CJK_RE.search(finding.title), finding
        assert CJK_RE.search(finding.detail), finding
        if finding.recommendation:
            assert CJK_RE.search(finding.recommendation), finding
    for finding in en.findings:
        for text in (finding.title, finding.detail, finding.recommendation):
            assert not CJK_RE.search(text), finding


@pytest.mark.parametrize(
    "target", ("isolated-nodes", "quantization-inversion", "topk-cut-lossless")
)
def test_zh_synthetic_rules_keep_the_data_and_translate_the_text(target):
    en = _synthetic_rule_reports("en")[target]
    zh = _synthetic_rule_reports("zh")[target]
    assert [(f.code, f.severity, f.evidence) for f in zh.findings] == [
        (f.code, f.severity, f.evidence) for f in en.findings
    ]
    assert zh.findings
    for finding in zh.findings:
        assert CJK_RE.search(finding.title)
        assert CJK_RE.search(finding.detail)
        assert CJK_RE.search(finding.recommendation)


def test_zh_missed_recall_alternate_recommendations():
    evicted = _zh_report_from(load_fixture("missed_evicted.json"))
    finding = missed_finding(evicted, "missed-recall-evicted-from-candidates")
    assert finding.evidence["quantization_contributor_count"] > 0
    assert "量化误差" in finding.recommendation

    lossless = _synthetic_rule_reports("zh")["topk-cut-lossless"]
    finding = missed_finding(lossless, "missed-recall-topk-cut")
    assert finding.evidence["quantization_reason"] == "the search codes are lossless"
    assert "近似并列" in finding.recommendation

    approximate = _zh_report_from(load_fixture("missed_approximate.json"))
    finding = missed_finding(approximate, "missed-recall-never-reached")
    assert finding.severity == "info"
    assert "近似参考" in finding.detail
    assert "近似（量化）参考结果" in missed_finding(
        approximate, "approximate-reference"
    ).detail


def test_evaluate_rules_passes_the_language_through():
    report = report_from(load_fixture("hgraph_broken.json"))
    zh_findings = evaluate_rules(report, lang="ZH")
    assert zh_findings
    assert all(CJK_RE.search(finding.title) for finding in zh_findings)
    en_findings = evaluate_rules(report, lang="en")
    assert all(not CJK_RE.search(finding.title) for finding in en_findings)


@pytest.mark.parametrize("fmt", FORMATS)
def test_zh_render_has_no_english_section_labels(fmt):
    text = render_report(_rich_zh_report(), fmt)
    assert CJK_RE.search(text)
    if fmt != "json":
        assert "VSAG 索引诊断报告" in text
    for english in (
        "Index and summary",
        "Findings",
        "Metrics",
        "Not evaluated",
        "Missed recall",
        "Recommendation",
        "Field",
        "Severity",
        "Causes",
        "Samples",
        "Detail:",
        "Evidence:",
        "No findings",
        "No metrics available",
        "AI analysis",
    ):
        assert english not in text, (fmt, english)


def test_zh_sections_for_skipped_steps_and_ai_analysis():
    report = _rich_zh_report()
    for fmt in ("text", "markdown", "html"):
        text = render_report(report, fmt)
        assert "未评估" in text
        assert "AI 分析" in text
    assert "索引与概要" in render_report(report, "text")
    assert "## 概要" in render_report(report, "markdown")
    assert "<h2>索引与概要</h2>" in render_report(report, "html")


@pytest.mark.parametrize("fixture_name", FIXTURES)
def test_zh_text_is_unicode_and_width_bounded(fixture_name):
    report = _zh_report_from(load_fixture(fixture_name))
    text = render_report(report, "text")
    assert "\\u" not in text
    assert "\\x" not in text
    for line in text.splitlines():
        assert _display_width(line) <= _TEXT_WIDTH, line


@pytest.mark.parametrize("fixture_name", ("hgraph_broken.json", "missed_evicted.json"))
def test_zh_markdown_and_html_are_unicode(fixture_name):
    report = _zh_report_from(load_fixture(fixture_name))
    for fmt in ("markdown", "html"):
        text = render_report(report, fmt)
        assert "\\u" not in text
        assert CJK_RE.search(text)


def test_zh_wrap_breaks_a_long_run_without_spaces():
    reason = "这是一段没有任何空格的超长中文说明" * 6
    report = build_report(
        stats={
            "total_count": 10,
            "_analysis": {"index_type": "hgraph", "skipped": {"recall_query": reason}},
        },
        lang="zh",
    )
    text = render_text(report)
    lines = text.splitlines()
    assert max(_display_width(line) for line in lines) <= _TEXT_WIDTH
    assert sum(1 for line in lines if "超长中文说明" in line) > 1


def test_zh_wrap_keeps_identifiers_whole():
    from pyvsag.analyze.render import _wrap

    text = "建议：提高ef_search；若遗漏仍然存在，请检查图的连通性（connect_components、" * 3
    text += "proximity_recall_neighbor）和入口点。"
    lines = _wrap(text, width=60, indent="      ")
    assert max(_display_width(line) for line in lines) <= 60
    assert "".join(line.strip() for line in lines) == text
    for identifier in ("ef_search", "connect_components", "proximity_recall_neighbor"):
        assert sum(line.count(identifier) for line in lines) == text.count(identifier)
    # The first line is filled instead of breaking right after the label.
    assert _display_width(lines[0]) > 40


def test_en_wrap_is_unchanged():
    # A long ASCII token is still printed on its own line, never split.
    token = "x" * 100
    report = build_report(stats={"total_count": 10}, analysis={"note": token})
    text = render_text(report)
    assert token in text
    assert text.isascii()


def test_to_dict_lang_field():
    en = report_from(load_fixture("hgraph_broken.json"))
    assert "lang" not in en.to_dict()
    zh = _zh_report_from(load_fixture("hgraph_broken.json"))
    payload = zh.to_dict()
    assert payload["lang"] == "zh"
    restored = Report.from_dict(payload)
    assert restored.lang == "zh"
    assert restored.to_dict() == payload


def test_from_dict_defaults_to_english_without_lang():
    payload = report_from(load_fixture("hgraph_broken.json")).to_dict()
    assert "lang" not in payload
    assert Report.from_dict(payload).lang == "en"
    assert Report.from_dict({}).lang == "en"


def test_render_json_emits_real_utf8_only_for_zh():
    zh = _zh_report_from(load_fixture("hgraph_broken.json"))
    text = render_json(zh)
    assert "\\u" not in text
    assert CJK_RE.search(text)
    assert json.loads(text)["lang"] == "zh"
    en = report_from(load_fixture("hgraph_broken.json"))
    assert render_json(en) == json.dumps(en.to_dict(), indent=2, sort_keys=False) + "\n"


def test_render_report_language_follows_the_report():
    en = report_from(load_fixture("hgraph_broken.json"))
    zh = _zh_report_from(load_fixture("hgraph_broken.json"))
    assert render_report(zh, "text", lang="zh") == render_text(zh)
    assert render_report(en, "text", lang="en") == render_text(en)
    with pytest.raises(ValueError, match="rebuild it with build_report"):
        render_report(zh, "text", lang="en")
    with pytest.raises(ValueError, match="rebuild it with build_report"):
        render_report(en, "json", lang="ZH")
    with pytest.raises(ValueError, match="unsupported report language"):
        render_report(zh, "text", lang="fr")


def test_html_lang_attribute_follows_the_report_language():
    en = report_from(load_fixture("hgraph_broken.json"))
    zh = _zh_report_from(load_fixture("hgraph_broken.json"))
    assert '<html lang="en">' in render_html(en)
    assert '<html lang="zh">' in render_html(zh)
