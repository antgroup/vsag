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
from pathlib import Path

import pytest

from pyvsag.analyze import FORMATS, RULES_VERSION, Finding, Report, Thresholds, build_report
from pyvsag.analyze import render_report
from pyvsag.analyze.render import render_html, render_json, render_markdown, render_text
from pyvsag.analyze.report import REPORT_VERSION, SEVERITY_ORDER
from pyvsag.analyze.rules import RULES, evaluate_rules, threshold_names

FIXTURE_DIR = Path(__file__).parent / "fixtures" / "analyze"

FIXTURES = (
    "hgraph_healthy.json",
    "hgraph_broken.json",
    "pyramid.json",
    "pyramid_single.json",
    "sindi.json",
    "empty.json",
    "partial.json",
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
            },
        ),
        # Multi-hierarchy pyramid statistics: the per-hierarchy numbers live
        # under stats["hierarchies"], so the findings are scoped by name.
        (
            "pyramid.json",
            {
                "low-recall-base:text",
                "pyramid-low-recall-nodes:text",
                "low-recall-base:image",
                "duplicate-ratio:image",
                "low-recall-query",
                "quantization-bias",
                "quantization-inversion",
            },
        ),
        # Single-hierarchy pyramid statistics: the hierarchy numbers are promoted
        # to the top level, so the findings are unscoped.
        ("pyramid_single.json", {"low-recall-base", "pyramid-low-recall-nodes"}),
        ("sindi.json", {"sindi-doc-prune"}),
        ("empty.json", {"empty-index", "skipped-analysis:structure"}),
        (
            "partial.json",
            {"skipped-analysis:recall_query", "skipped-analysis:groundtruth"},
        ),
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
    assert counts["warning"] == 5
    assert counts["info"] == 1


def test_pyramid_low_recall_nodes():
    report = report_from(load_fixture("pyramid_single.json"))
    by_code = {finding.code: finding for finding in report.findings}
    assert by_code["low-recall-base"].severity == "warning"
    assert by_code["pyramid-low-recall-nodes"].severity == "warning"
    # The C++ analyzer reports the low-recall nodes as a path -> detail mapping.
    assert "2" in by_code["pyramid-low-recall-nodes"].detail
    assert by_code["pyramid-low-recall-nodes"].evidence["low_recall_nodes"] == ["/17", "/5"]
    assert by_code["pyramid-low-recall-nodes"].evidence["low_recall_node_count"] == 2


def test_pyramid_multi_hierarchy_rules():
    report = report_from(load_fixture("pyramid.json"))
    by_code = {finding.code: finding for finding in report.findings}

    # One finding per hierarchy, with the hierarchy name in the code and evidence.
    assert by_code["low-recall-base:text"].evidence["hierarchy"] == "text"
    assert by_code["low-recall-base:text"].severity == "warning"
    assert by_code["low-recall-base:image"].evidence["hierarchy"] == "image"
    assert by_code["low-recall-base:image"].severity == "critical"
    assert by_code["pyramid-low-recall-nodes:text"].evidence["hierarchy"] == "text"
    assert by_code["pyramid-low-recall-nodes:text"].evidence["low_recall_nodes"] == ["", "/0"]
    assert by_code["duplicate-ratio:image"].evidence["hierarchy"] == "image"
    # The image hierarchy has no low-recall node map and a healthy duplicate
    # ratio is not reported.
    assert "pyramid-low-recall-nodes:image" not in by_code
    assert "duplicate-ratio:text" not in by_code
    # No unscoped base finding: the top level of a multi-hierarchy index does not
    # carry recall_base / duplicate_ratio.
    assert "low-recall-base" not in by_code
    assert "pyramid-low-recall-nodes" not in by_code

    order = [finding.code for finding in report.findings]
    assert order.index("low-recall-base:text") < order.index("low-recall-base:image")


def test_pyramid_low_recall_nodes_accepts_a_list():
    stats = {
        "total_count": 100,
        "low_recall_nodes": ["5", "17"],
        "_analysis": {"index_type": "pyramid", "analysis_type": "stats"},
    }
    report = build_report(stats=stats)
    by_code = {finding.code: finding for finding in report.findings}
    assert by_code["pyramid-low-recall-nodes"].evidence["low_recall_nodes"] == ["5", "17"]


def test_index_type_specific_rules_are_filtered():
    # Pyramid stats without an index type must not trigger the pyramid rule.
    pyramid_stats = load_fixture("pyramid_single.json")["stats"]
    stats = dict(pyramid_stats)
    stats.pop("_analysis")
    report = build_report(stats=stats)
    assert report.index_type == ""
    assert "pyramid-low-recall-nodes" not in codes_of(report)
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
        "_analysis": {"index_type": "pyramid", "analysis_type": "stats", "status": "complete"},
    }
    report = build_report(stats=stats)
    assert report.index_type == "pyramid"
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
        "low_recall_nodes": 0,
    }
    report = build_report(stats=junk, index={"index_name": "hgraph"})
    assert isinstance(report, Report)
    assert report.findings == []


def test_evaluate_rules_accepts_custom_thresholds():
    report = report_from(load_fixture("pyramid_single.json"))
    strict = evaluate_rules(report, Thresholds(low_recall_warning=0.99))
    codes = {finding.code for finding in strict}
    assert "low-recall-base" in codes
    assert "pyramid-low-recall-nodes" in codes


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
    stats = {
        "total_count": 100,
        "low_recall_nodes": {"/0": {"recall": 0.1}},
        "_analysis": {"index_type": "pyramid", "analysis_type": "stats"},
    }
    assert "pyramid-low-recall-nodes" in codes_of(build_report(stats=stats))
    report = build_report(stats=stats, thresholds={"pyramid_low_recall_nodes_warning": 2})
    assert "pyramid-low-recall-nodes" not in codes_of(report)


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
        "pyramid-low-recall-nodes",
        "sindi-doc-prune",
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


@pytest.mark.parametrize(
    "key",
    ["quantization_bias_ratio_query", "quantization_error_query"],
)
def test_quantization_bias_accepts_both_query_spellings(key):
    payload = load_fixture("hgraph_healthy.json")
    payload["analysis"] = {"_analysis": {"index_type": "hgraph"}, key: 0.4}
    report = report_from(payload)
    by_code = {finding.code: finding for finding in report.findings}
    assert by_code["quantization-bias"].evidence["measurements"] == {key: pytest.approx(0.4)}


@pytest.mark.parametrize(
    "key",
    ["quantization_inversion_count_rate_query", "quantization_inversion_ratio_query"],
)
def test_quantization_inversion_accepts_both_query_spellings(key):
    payload = load_fixture("hgraph_healthy.json")
    payload["analysis"] = {"_analysis": {"index_type": "hgraph"}, key: 0.4}
    report = report_from(payload)
    by_code = {finding.code: finding for finding in report.findings}
    assert by_code["quantization-inversion"].evidence["measurements"] == {key: pytest.approx(0.4)}


@pytest.mark.parametrize(
    "key",
    ["quantization_bias_ratio", "quantization_error"],
)
def test_quantization_bias_accepts_both_base_spellings(key):
    payload = load_fixture("hgraph_healthy.json")
    stats = dict(payload["stats"])
    stats.pop("quantization_bias_ratio")
    stats[key] = 0.4
    report = build_report(stats=stats)
    by_code = {finding.code: finding for finding in report.findings}
    assert by_code["quantization-bias"].evidence["measurements"] == {key: pytest.approx(0.4)}


@pytest.mark.parametrize(
    "key",
    ["quantization_inversion_count_rate", "quantization_inversion_ratio"],
)
def test_quantization_inversion_accepts_both_base_spellings(key):
    payload = load_fixture("hgraph_healthy.json")
    stats = dict(payload["stats"])
    stats.pop("quantization_inversion_count_rate")
    stats[key] = 0.4
    report = build_report(stats=stats)
    by_code = {finding.code: finding for finding in report.findings}
    assert by_code["quantization-inversion"].evidence["measurements"] == {key: pytest.approx(0.4)}


def test_pyramid_fixture_uses_the_real_cpp_keys():
    # Guard against fixtures drifting away from src/analyzer/pyramid_analyzer.cpp.
    multi = load_fixture("pyramid.json")["stats"]
    assert isinstance(multi["hierarchies"], dict)
    for hierarchy in multi["hierarchies"].values():
        assert "recall_base" in hierarchy
        assert "duplicate_ratio" in hierarchy
        nodes = hierarchy.get("low_recall_nodes")
        if nodes is not None:
            assert isinstance(nodes, dict)
            for node in nodes.values():
                assert set(node) == {
                    "size",
                    "recall",
                    "duplicate_ratio",
                    "entry_point_duplicate",
                    "entry_point_group_size",
                }
    query = load_fixture("pyramid.json")["analysis"]
    assert "quantization_error_query" in query
    assert "quantization_inversion_ratio_query" in query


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
    payload["missed_recall"] = {
        "summary": {"quantization": 3},
        "samples": [],
        "reference": {"type": "approximate", "source": "ivf-quantized"},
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
        missed_recall=json.dumps(payload["missed_recall"]),
        index=json.dumps(payload.get("index", {})),
    )
    assert from_text.to_dict() == from_dicts.to_dict()
    with pytest.raises(ValueError, match="stats"):
        build_report(stats="not json")
    with pytest.raises(ValueError, match="JSON object"):
        build_report(stats="[1, 2]")


@pytest.mark.parametrize(
    "key, code",
    (
        ("quantization_bias_ratio", "quantization-bias"),
        ("quantization_inversion_count_rate", "quantization-inversion"),
    ),
)
def test_unsuffixed_quantization_metrics_in_analysis_fire(key, code):
    stats = {"_analysis": _meta("ivf"), "total_count": 100, key: 0.0}
    analysis = {"_analysis": {"analysis_type": "search"}, key: 0.4}
    report = build_report(stats=stats, analysis=analysis)
    finding = next(item for item in report.findings if item.code == code)
    assert finding.evidence["measurements"] == {"%s (analysis)" % key: 0.4}


def test_sindi_query_side_prune_recall_fires():
    stats = {"_analysis": _meta("sindi"), "total_count": 100, "doc_prune_recall": 0.99}
    analysis = {"_analysis": {"analysis_type": "search"}, "doc_prune_recall": 0.5}
    report = build_report(stats=stats, analysis=analysis)
    finding = next(item for item in report.findings if item.code == "sindi-doc-prune")
    assert finding.evidence["measurements"] == {"doc_prune_recall (analysis)": 0.5}
    assert "Lower doc_prune_ratio" in finding.recommendation


def test_unmeasured_pyramid_recall_base_is_ignored():
    unmeasured = {"recall_base": 0.0, "graph_node_count": 0, "total_graph_size": 0}
    stats = dict(
        {"_analysis": _meta("pyramid"), "total_count": 100},
        hierarchies={"a": dict(unmeasured), "b": {"recall_base": 0.5, "graph_node_count": 3}},
        **unmeasured,
    )
    codes = codes_of(build_report(stats=stats))
    assert "low-recall-base" not in codes
    assert "low-recall-base:a" not in codes
    assert "low-recall-base:b" in codes


def test_skipped_unrelated_recall_keeps_the_recorded_reference():
    analysis = {
        "_analysis": {
            "analysis_type": "search",
            "reference": "approximate",
            "skipped": {"quantization_recall": "quantization disabled"},
        },
        "recall_query": 0.95,
    }
    report = build_report(stats={"_analysis": _meta("sindi"), "total_count": 10}, analysis=analysis)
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


def _ivf_stats(**extra):
    return dict(
        {"_analysis": _meta("ivf"), "bucket_count": 4},
        **extra,
    )


@pytest.mark.parametrize(
    "stats, analysis",
    (
        (
            _ivf_stats(
                bucket_num={"mean": 25.0, "max": 40.0, "min": 0.0},
                bucket_radius={"mean": 1.0, "max": 2.0},
            ),
            None,
        ),
        (_ivf_stats(), {"quantization_bias_ratio": 0.4}),
    ),
)
def test_populated_ivf_without_total_count_is_not_empty(stats, analysis):
    analysis = analysis or {
        "_analysis": {"analysis_type": "search"},
        "quantization_bias_ratio": 0.4,
    }
    report = build_report(stats=stats, analysis=analysis)
    codes = {finding.code for finding in report.findings}
    assert "empty-index" not in codes
    assert "quantization-bias" in codes


def test_ivf_without_non_empty_buckets_is_empty():
    stats = _ivf_stats(bucket_num={"mean": 0.0, "max": 0.0, "min": 0.0})
    analysis = {
        "_analysis": {"analysis_type": "search"},
        "quantization_bias_ratio": {"skipped_reason": "index is empty"},
    }
    report = build_report(stats=stats, analysis=analysis)
    assert "empty-index" in {finding.code for finding in report.findings}
