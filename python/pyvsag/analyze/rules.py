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

"""Health rules evaluated against a :class:`pyvsag.analyze.report.Report`.

Every rule is a small, data-driven predicate over the statistics and analysis
dictionaries emitted by the C++ library.  Rules are deliberately defensive:
missing, non-numeric or non-finite values never raise, they simply mean the
rule does not fire.

This module uses the standard library only so that it can be imported without
loading ``libvsag_c``.
"""

import math
from collections.abc import Mapping
from dataclasses import dataclass, fields, replace
from typing import Callable, FrozenSet, List, Optional, Tuple

from .report import Finding, Report

#: Version of the rule registry (:data:`RULES`) and of the threshold set.
#: Bump it whenever a rule is added, removed, re-scoped to other index types or
#: given a different default threshold, so that reports produced by different
#: releases can be told apart.
RULES_VERSION = 1

HGRAPH = "hgraph"
PYRAMID = "pyramid"
SINDI = "sindi"
SINDI_V2 = "sindi_v2"
BRUTEFORCE = "bruteforce"

_INDEX_TYPE_ALIASES = {
    "hgraph": HGRAPH,
    "pyramid": PYRAMID,
    "sindi": SINDI,
    "sindi_v2": SINDI_V2,
    "sindiv2": SINDI_V2,
    "bruteforce": BRUTEFORCE,
    "brute_force": BRUTEFORCE,
}

#: Statistics keys that indicate that the index contains measurable data.
_METRIC_KEYS = (
    "total_count",
    "live_count",
    "deleted_count",
    "connect_components",
    "maximal_component_size",
    "average_degree",
    "duplicate_ratio",
    "proximity_recall_neighbor",
    "quantization_bias_ratio",
    "quantization_inversion_count_rate",
    "recall_base",
    "recall_query",
    "time_cost_query",
    "avg_distance_base",
    "doc_prune_recall",
    "quantization_recall",
    "low_recall_nodes",
)


@dataclass
class Thresholds:
    """Tunable rule thresholds.

    ``low_recall_warning`` / ``low_recall_critical`` are the recall values at
    or below which a warning / critical finding is raised.  The quantization
    thresholds are ratios (0-1).  ``min_max_component_ratio`` is the minimum
    share of nodes the largest connected component must hold.
    """

    low_recall_warning: float = 0.90
    low_recall_critical: float = 0.70
    quantization_bias_warning: float = 0.10
    quantization_inversion_warning: float = 0.05
    deleted_ratio_warning: float = 0.20
    duplicate_ratio_info: float = 0.10
    average_degree_warning: float = 4.0
    isolated_degree_ratio_warning: float = 0.05
    min_max_component_ratio: float = 0.99
    pyramid_low_recall_nodes_warning: int = 1


def threshold_names() -> Tuple[str, ...]:
    """Return the names a ``thresholds`` override mapping may use."""
    return tuple(item.name for item in fields(Thresholds))


def resolve_thresholds(thresholds=None) -> Thresholds:
    """Return a :class:`Thresholds` from ``None``, an instance or a mapping.

    ``thresholds`` may be ``None`` (the defaults), an already built
    :class:`Thresholds` instance, or a mapping partial override of field names,
    e.g. ``{"low_recall_warning": 0.95}``.  Unknown names and non-numeric or
    non-finite values are rejected with an explicit error instead of being
    silently ignored.
    """
    if thresholds is None:
        return Thresholds()
    if isinstance(thresholds, Thresholds):
        _validate_threshold_values(
            {item.name: getattr(thresholds, item.name) for item in fields(Thresholds)}
        )
        return thresholds
    if not isinstance(thresholds, Mapping):
        raise TypeError(
            "thresholds must be None, a Thresholds instance or a mapping of Thresholds "
            "field names to values, got %s" % type(thresholds).__name__
        )

    valid = threshold_names()
    unknown = [str(key) for key in thresholds if key not in valid]
    if unknown:
        raise ValueError(
            "unknown threshold name(s): %s; valid names are: %s"
            % (", ".join(sorted(unknown)), ", ".join(valid))
        )

    overrides = dict(thresholds)
    _validate_threshold_values(overrides)
    return replace(Thresholds(), **overrides)


def _validate_threshold_values(values) -> None:
    """Reject non-numeric and non-finite threshold values."""
    for key, value in values.items():
        if isinstance(value, bool) or not isinstance(value, (int, float)):
            raise TypeError(
                "threshold %r must be a number, got %s" % (key, type(value).__name__)
            )
        if not math.isfinite(float(value)):
            raise ValueError("threshold %r must be finite, got %r" % (key, value))


@dataclass(frozen=True)
class Rule:
    """A named health rule.

    ``index_types`` restricts the rule to a set of normalised index type
    names; ``None`` means the rule applies to every index type.
    """

    code: str
    severity: str
    index_types: Optional[FrozenSet[str]]
    description: str
    check: Callable[[Report, Thresholds], List[Finding]]

    def applies_to(self, index_type: str) -> bool:
        return self.index_types is None or index_type in self.index_types


def _number(data, *keys) -> Optional[float]:
    """Return the first finite number found under ``keys``, otherwise ``None``.

    Booleans, strings and non-finite values are ignored.
    """
    if not isinstance(data, dict):
        return None
    for key in keys:
        if key not in data:
            continue
        value = data[key]
        if isinstance(value, bool) or not isinstance(value, (int, float)):
            continue
        number = float(value)
        if math.isfinite(number):
            return number
    return None


def _metric(report, *keys) -> Optional[float]:
    """Look up a numeric metric in the stats first, then in the analysis."""
    for source in (report.stats, report.analysis):
        value = _number(source, *keys)
        if value is not None:
            return value
    return None


#: Accepted spellings of the quantization metrics.  hgraph emits the
#: ``quantization_bias_ratio`` / ``quantization_inversion_count_rate`` family
#: (``src/analyzer/hgraph_analyzer.cpp``), while pyramid emits
#: ``quantization_error_query`` / ``quantization_inversion_ratio_query``
#: (``src/analyzer/pyramid_analyzer.cpp``).  The base-side spellings follow the
#: same naming convention.
_BIAS_BASE_KEYS = ("quantization_bias_ratio", "quantization_error")
_BIAS_QUERY_KEYS = ("quantization_bias_ratio_query", "quantization_error_query")
_INVERSION_BASE_KEYS = ("quantization_inversion_count_rate", "quantization_inversion_ratio")
_INVERSION_QUERY_KEYS = (
    "quantization_inversion_count_rate_query",
    "quantization_inversion_ratio_query",
)


def _named_number(data, keys) -> Optional[Tuple[str, float]]:
    """Return ``(key, value)`` for the first finite number found in ``keys``."""
    if not isinstance(data, dict):
        return None
    for key in keys:
        value = _number(data, key)
        if value is not None:
            return key, value
    return None


def _named_metric(report, keys) -> Optional[Tuple[str, float]]:
    """Look up a named metric in the stats first, then in the analysis."""
    for source in (report.stats, report.analysis):
        found = _named_number(source, keys)
        if found is not None:
            return found
    return None


def _quantization_measurements(report, base_keys, query_keys) -> List[Tuple[str, float]]:
    """Return the quantization measurements of every scope.

    The stats carry base-side values (unsuffixed) and may carry query-side
    values (``*_query``).  Search analysis reports query-side values, with the
    suffix (hgraph, pyramid) or without it (ivf, sindi); unsuffixed analysis
    values are labelled ``<name> (analysis)`` to keep them apart from the base.
    """
    measured = []
    stats_base = _named_number(report.stats, base_keys)
    if stats_base is not None:
        measured.append(stats_base)
    query = _named_metric(report, query_keys)
    if query is not None:
        measured.append(query)
    analysis_base = _named_number(report.analysis, base_keys)
    if analysis_base is not None:
        measured.append(("%s (analysis)" % analysis_base[0], analysis_base[1]))
    return measured


def _fmt(value) -> str:
    """Format a number for a human-readable detail string."""
    if value is None:
        return "n/a"
    number = float(value)
    if number.is_integer() and abs(number) < 1e15:
        return "%d" % int(number)
    return "%.6g" % number


def _count_items(value) -> Optional[int]:
    """Interpret a stats value as a number of entries, if possible."""
    if isinstance(value, bool) or value is None:
        return None
    if isinstance(value, (list, tuple, dict, set, frozenset)):
        return len(value)
    if isinstance(value, (int, float)) and math.isfinite(float(value)):
        return int(value)
    return None


def normalize_index_type(name) -> str:
    """Normalise an index type name to the canonical lowercase form."""
    if not isinstance(name, str):
        return ""
    lowered = name.strip().lower()
    return _INDEX_TYPE_ALIASES.get(lowered, lowered)


def _is_empty_index(report) -> bool:
    """True when the index holds no measurable data (so metric rules are silent)."""
    total = _number(report.stats, "total_count")
    if total is not None:
        return total <= 0
    if _has_metrics(report.stats) or _has_ivf_entries(report.stats):
        return False
    return not _has_measurements(report.analysis)


def _has_metrics(stats) -> bool:
    if not isinstance(stats, dict):
        return False
    return any(key in stats for key in _METRIC_KEYS)


def _has_ivf_entries(stats) -> bool:
    """True when IVF statistics show at least one non-empty bucket.

    ``IVF::GetStats()`` reports no ``total_count``; it emits ``bucket_num``
    (per-bucket sizes) and ``bucket_radius`` only for non-empty buckets.
    """
    if not isinstance(stats, dict):
        return False
    if isinstance(stats.get("bucket_radius"), dict):
        return True
    largest = _number(stats.get("bucket_num"), "max")
    return largest is not None and largest > 0


def _has_measurements(analysis) -> bool:
    """True when the search analysis holds a numeric value for a known metric."""
    return any(_number(analysis, key) is not None for key in _METRIC_KEYS)


def _hierarchy_entries(report) -> List[Tuple[str, dict]]:
    """Return ``(name, stats)`` pairs for pyramid multi-hierarchy statistics.

    With more than one hierarchy (or one named hierarchy) the C++ analyzer
    reports the per-hierarchy numbers under ``stats["hierarchies"]``, a mapping
    from hierarchy name to that hierarchy's statistics
    (``src/analyzer/pyramid_analyzer.cpp``).
    """
    stats = report.stats if isinstance(report.stats, dict) else {}
    hierarchies = stats.get("hierarchies")
    if not isinstance(hierarchies, dict):
        return []
    return [
        (str(name), value) for name, value in hierarchies.items() if isinstance(value, dict)
    ]


def _scoped_code(code: str, hierarchy) -> str:
    """Suffix a finding code with the hierarchy name of a per-hierarchy finding."""
    if hierarchy is None:
        return code
    return "%s:%s" % (code, hierarchy)


def _check_empty_index(report: Report, thresholds: Thresholds) -> List[Finding]:
    if not _is_empty_index(report):
        return []
    total = _number(report.stats, "total_count")
    if total is None:
        detail = (
            "the index statistics contain no measurable metric, so no health metric "
            "can be evaluated."
        )
    else:
        detail = (
            "the index reports total_count=%s, so no health metric can be evaluated."
            % _fmt(total)
        )
    return [
        Finding(
            code="empty-index",
            severity="info",
            title="Index is empty",
            detail=detail,
            recommendation="Build the index before diagnosing it; metric findings are suppressed.",
            evidence={"total_count": total},
        )
    ]


def _check_hgraph_components(report: Report, thresholds: Thresholds) -> List[Finding]:
    if _is_empty_index(report):
        return []
    stats = report.stats
    total = _number(stats, "total_count")
    deleted = _number(stats, "deleted_count")
    components = _number(stats, "connect_components")
    maximal = _number(stats, "maximal_component_size")

    # ``GetComponentCount()`` (src/analyzer/hgraph_analyzer.cpp) walks every slot
    # but skips removed ids and duplicate ids, while ``total_count`` counts every
    # slot of the label table.  The share of the largest component therefore has
    # to be measured against the reachable slots, not against ``total_count``,
    # otherwise a healthy graph only looks fragmented because of tombstones.
    denominator = total - (deleted or 0.0) if total is not None else 0.0
    duplicate_ratio = _number(stats, "duplicate_ratio")
    if total is not None and duplicate_ratio is not None and 0.0 <= duplicate_ratio < 1.0:
        # ``duplicate_ratio`` is duplicate_count / total_count in the C++ code
        # when the index supports duplicates; in that mode the duplicates are the
        # ids that ``GetComponentCount()`` skips as well.
        denominator -= duplicate_ratio * total
    if maximal is not None:
        # The largest component can never hold more than the reachable slots, so
        # an over-estimated duplicate count is capped by it instead of producing
        # a nonsensical ratio above 1.
        denominator = max(denominator, maximal)
    denominator = max(denominator, 1.0)

    ratio = maximal / denominator if maximal is not None else None

    reasons = []
    if components is not None and components > 1:
        reasons.append("connect_components=%s" % _fmt(components))
    # A single connected component is never fragmented: the residual gap between
    # ``maximal_component_size`` and the denominator is made of tombstones and
    # duplicates, which the component walk deliberately ignores.
    if (components is None or components > 1) and ratio is not None:
        if ratio < thresholds.min_max_component_ratio:
            reasons.append(
                "maximal_component_size=%s is %.1f%% of the %s reachable slots"
                % (_fmt(maximal), ratio * 100.0, _fmt(denominator))
            )
    if not reasons:
        return []

    detail = (
        "the proximity graph is fragmented (%s); a healthy graph is a single "
        "connected component covering at least %.0f%% of the index."
        % ("; ".join(reasons), thresholds.min_max_component_ratio * 100.0)
    )
    return [
        Finding(
            code="hgraph-components",
            severity="warning",
            title="Proximity graph is fragmented",
            detail=detail,
            recommendation=(
                "Rebuild the index, or raise the graph degree (max_degree) so that the "
                "graph stays connected."
            ),
            evidence={
                "connect_components": components,
                "maximal_component_size": maximal,
                "total_count": total,
                "denominator": denominator,
            },
        )
    ]


def _check_isolated_nodes(report: Report, thresholds: Thresholds) -> List[Finding]:
    if _is_empty_index(report):
        return []
    stats = report.stats
    distribution = stats.get("out_degree_distribution") if isinstance(stats, dict) else None
    if not isinstance(distribution, (list, tuple)) or not distribution:
        return []
    first = distribution[0]
    if isinstance(first, bool) or not isinstance(first, (int, float)):
        return []
    isolated = float(first)
    if not math.isfinite(isolated) or isolated < 0:
        return []

    total = _number(stats, "total_count")
    if total is None or total <= 0:
        return []
    ratio = isolated / total
    if ratio <= thresholds.isolated_degree_ratio_warning:
        return []

    detail = (
        "%s nodes have out-degree 0, i.e. %.1f%% of total_count=%s, above the %.0f%% "
        "threshold; isolated nodes cannot be reached by the search."
        % (
            _fmt(isolated),
            ratio * 100.0,
            _fmt(total),
            thresholds.isolated_degree_ratio_warning * 100.0,
        )
    )
    return [
        Finding(
            code="isolated-nodes",
            severity="warning",
            title="Many isolated nodes in the proximity graph",
            detail=detail,
            recommendation=(
                "Rebuild the index, and check the graph degree and the insertion order "
                "of the data."
            ),
            evidence={
                "isolated_count": isolated,
                "total_count": total,
                "isolated_ratio": ratio,
            },
        )
    ]


def _check_low_average_degree(report: Report, thresholds: Thresholds) -> List[Finding]:
    if _is_empty_index(report):
        return []
    average_degree = _number(report.stats, "average_degree")
    if average_degree is None or average_degree >= thresholds.average_degree_warning:
        return []
    detail = (
        "average_degree=%s is below %.2f; a sparse graph limits recall and hurts "
        "connectivity."
        % (_fmt(average_degree), thresholds.average_degree_warning)
    )
    return [
        Finding(
            code="low-average-degree",
            severity="warning",
            title="Average node degree is low",
            detail=detail,
            recommendation=(
                "Raise max_degree (or base_degree in the build parameters) and rebuild "
                "the index."
            ),
            evidence={
                "average_degree": average_degree,
                "threshold": thresholds.average_degree_warning,
            },
        )
    ]


def _recall_base_finding(recall, hierarchy, thresholds: Thresholds) -> List[Finding]:
    """Build the low-recall-base finding for one recall value, if it is low."""
    if recall is None or recall >= thresholds.low_recall_warning:
        return []
    severity = "critical" if recall < thresholds.low_recall_critical else "warning"
    detail = (
        "recall_base=%s is below the %.2f threshold (critical threshold %.2f)."
        % (_fmt(recall), thresholds.low_recall_warning, thresholds.low_recall_critical)
    )
    evidence = {
        "recall_base": recall,
        "warning_threshold": thresholds.low_recall_warning,
        "critical_threshold": thresholds.low_recall_critical,
    }
    if hierarchy is not None:
        evidence["hierarchy"] = hierarchy
        detail = "hierarchy %r: %s" % (hierarchy, detail)
    return [
        Finding(
            code=_scoped_code("low-recall-base", hierarchy),
            severity=severity,
            title="Recall on the base data is low",
            detail=detail,
            recommendation=(
                "Raise ef_search or the graph degree, and check the quantization "
                "parameters of the index."
            ),
            evidence=evidence,
        )
    ]


def _measured_recall_base(stats) -> Optional[float]:
    """Return ``recall_base`` unless the scope reports that no graph was sampled.

    Pyramid records ``recall_base=0`` with ``graph_node_count=0`` and
    ``total_graph_size=0`` when no leaf graph is large enough to evaluate; that
    value is a placeholder, not a measurement.
    """
    for key in ("graph_node_count", "total_graph_size"):
        count = _number(stats, key)
        if count is not None and count <= 0:
            return None
    return _number(stats, "recall_base")


def _check_low_recall_base(report: Report, thresholds: Thresholds) -> List[Finding]:
    if _is_empty_index(report):
        return []
    findings = _recall_base_finding(_measured_recall_base(report.stats), None, thresholds)
    for name, hierarchy_stats in _hierarchy_entries(report):
        findings.extend(
            _recall_base_finding(_measured_recall_base(hierarchy_stats), name, thresholds)
        )
    return findings


def _check_low_recall_query(report: Report, thresholds: Thresholds) -> List[Finding]:
    if _is_empty_index(report):
        return []
    recall = _metric(report, "recall_query")
    if recall is None or recall >= thresholds.low_recall_warning:
        return []
    detail = "recall_query=%s is below the %.2f threshold." % (
        _fmt(recall),
        thresholds.low_recall_warning,
    )
    return [
        Finding(
            code="low-recall-query",
            severity="warning",
            title="Recall on the query sample is low",
            detail=detail,
            recommendation=(
                "Raise ef_search, or increase the number of analyzed queries to confirm "
                "the result."
            ),
            evidence={"recall_query": recall, "threshold": thresholds.low_recall_warning},
        )
    ]


def _check_quantization_bias(report: Report, thresholds: Thresholds) -> List[Finding]:
    if _is_empty_index(report):
        return []
    measured = []
    for name, value in _quantization_measurements(report, _BIAS_BASE_KEYS, _BIAS_QUERY_KEYS):
        if value > thresholds.quantization_bias_warning:
            measured.append((name, value))
    if not measured:
        return []
    detail = "%s; the threshold is %.2f." % (
        ", ".join("%s=%s" % (name, _fmt(value)) for name, value in measured),
        thresholds.quantization_bias_warning,
    )
    return [
        Finding(
            code="quantization-bias",
            severity="warning",
            title="Quantization bias is high",
            detail=detail,
            recommendation=(
                "Enable reorder (reorder=true) or switch to a finer quantizer such as "
                "sq8/fp32 to reduce the quantization bias."
            ),
            evidence={
                "measurements": {name: value for name, value in measured},
                "threshold": thresholds.quantization_bias_warning,
            },
        )
    ]


def _check_quantization_inversion(report: Report, thresholds: Thresholds) -> List[Finding]:
    if _is_empty_index(report):
        return []
    measured = []
    for name, value in _quantization_measurements(
        report, _INVERSION_BASE_KEYS, _INVERSION_QUERY_KEYS
    ):
        if value > thresholds.quantization_inversion_warning:
            measured.append((name, value))
    if not measured:
        return []
    detail = "%s; the threshold is %.2f." % (
        ", ".join("%s=%s" % (name, _fmt(value)) for name, value in measured),
        thresholds.quantization_inversion_warning,
    )
    return [
        Finding(
            code="quantization-inversion",
            severity="warning",
            title="Quantized distances invert the ranking",
            detail=detail,
            recommendation=(
                "Enable reorder (reorder=true) or use a finer quantizer; inverted pairs "
                "directly hurt recall."
            ),
            evidence={
                "measurements": {name: value for name, value in measured},
                "threshold": thresholds.quantization_inversion_warning,
            },
        )
    ]


def _check_deleted_ratio(report: Report, thresholds: Thresholds) -> List[Finding]:
    if _is_empty_index(report):
        return []
    stats = report.stats
    total = _number(stats, "total_count")
    deleted = _number(stats, "deleted_count")
    if deleted is None or total is None or total <= 0:
        return []
    ratio = deleted / total
    if ratio <= thresholds.deleted_ratio_warning:
        return []
    detail = (
        "deleted_count=%s is %.1f%% of total_count=%s, above the %.0f%% threshold."
        % (
            _fmt(deleted),
            ratio * 100.0,
            _fmt(total),
            thresholds.deleted_ratio_warning * 100.0,
        )
    )
    return [
        Finding(
            code="deleted-ratio",
            severity="warning",
            title="Many deleted elements remain in the index",
            detail=detail,
            recommendation=(
                "Rebuild the index or run a compaction so that deleted elements no longer "
                "degrade the search."
            ),
            evidence={
                "deleted_count": deleted,
                "total_count": total,
                "deleted_ratio": ratio,
            },
        )
    ]


def _duplicate_ratio_finding(duplicate_ratio, hierarchy, thresholds: Thresholds) -> List[Finding]:
    """Build the informational duplicate-ratio finding for one value, if it is high."""
    if duplicate_ratio is None or duplicate_ratio <= thresholds.duplicate_ratio_info:
        return []
    detail = "duplicate_ratio=%s is above the %.2f informational threshold." % (
        _fmt(duplicate_ratio),
        thresholds.duplicate_ratio_info,
    )
    evidence = {
        "duplicate_ratio": duplicate_ratio,
        "threshold": thresholds.duplicate_ratio_info,
    }
    if hierarchy is not None:
        evidence["hierarchy"] = hierarchy
        detail = "hierarchy %r: %s" % (hierarchy, detail)
    return [
        Finding(
            code=_scoped_code("duplicate-ratio", hierarchy),
            severity="info",
            title="Many duplicate vectors in the index",
            detail=detail,
            recommendation=(
                "Deduplicate the base data if the duplicates are not intentional; they "
                "waste memory and build time."
            ),
            evidence=evidence,
        )
    ]


def _check_duplicate_ratio(report: Report, thresholds: Thresholds) -> List[Finding]:
    if _is_empty_index(report):
        return []
    findings = _duplicate_ratio_finding(
        _number(report.stats, "duplicate_ratio"), None, thresholds
    )
    for name, hierarchy_stats in _hierarchy_entries(report):
        findings.extend(
            _duplicate_ratio_finding(_number(hierarchy_stats, "duplicate_ratio"), name, thresholds)
        )
    return findings


def _low_recall_nodes_finding(nodes, hierarchy, thresholds: Thresholds) -> List[Finding]:
    """Build the pyramid low-recall-node finding for one hierarchy's node map."""
    count = _count_items(nodes)
    if count is None or count <= thresholds.pyramid_low_recall_nodes_warning - 1:
        return []
    detail = (
        "%d node(s) have a low recall contribution (threshold: more than %d)."
        % (count, thresholds.pyramid_low_recall_nodes_warning - 1)
    )
    evidence = {"low_recall_node_count": count}
    if isinstance(nodes, dict):
        # The C++ analyzer keys the low-recall nodes by node path ("" is the
        # hierarchy root, "/0" a child); sorting keeps the evidence stable.
        evidence["low_recall_nodes"] = sorted(str(path) for path in nodes)[:10]
    elif isinstance(nodes, (list, tuple)):
        evidence["low_recall_nodes"] = list(nodes[:10])
    if hierarchy is not None:
        evidence["hierarchy"] = hierarchy
        detail = "hierarchy %r: %s" % (hierarchy, detail)
    return [
        Finding(
            code=_scoped_code("pyramid-low-recall-nodes", hierarchy),
            severity="warning",
            title="Pyramid nodes contribute little recall",
            detail=detail,
            recommendation=(
                "Inspect the listed nodes and increase no_build_levels or the build "
                "sample size, then rebuild the index."
            ),
            evidence=evidence,
        )
    ]


def _check_pyramid_low_recall_nodes(report: Report, thresholds: Thresholds) -> List[Finding]:
    if _is_empty_index(report):
        return []
    stats = report.stats if isinstance(report.stats, dict) else {}
    findings = _low_recall_nodes_finding(stats.get("low_recall_nodes"), None, thresholds)
    for name, hierarchy_stats in _hierarchy_entries(report):
        findings.extend(
            _low_recall_nodes_finding(
                hierarchy_stats.get("low_recall_nodes"), name, thresholds
            )
        )
    return findings


def _check_sindi_doc_prune(report: Report, thresholds: Thresholds) -> List[Finding]:
    if _is_empty_index(report):
        return []
    # The stats measure the base sample and the analysis the query sample; a loss in
    # either is reported, labelled with its scope.
    measured = []
    for source, suffix in ((report.stats, ""), (report.analysis, " (analysis)")):
        for key in ("doc_prune_recall", "quantization_recall"):
            value = _number(source, key)
            if value is not None and value < thresholds.low_recall_warning:
                measured.append((key + suffix, value))
    if not measured:
        return []
    detail = "%s; the threshold is %.2f." % (
        ", ".join("%s=%s" % (name, _fmt(value)) for name, value in measured),
        thresholds.low_recall_warning,
    )
    return [
        Finding(
            code="sindi-doc-prune",
            severity="warning",
            title="SINDI pruning or quantization loses recall",
            detail=detail,
            recommendation=(
                "Lower doc_prune_ratio (it removes more of each document as it grows) or "
                "use a finer quantization type, and rebuild the index."
            ),
            evidence={
                "measurements": {name: value for name, value in measured},
                "threshold": thresholds.low_recall_warning,
            },
        )
    ]


def _check_skipped_analysis(report: Report, thresholds: Thresholds) -> List[Finding]:
    meta = report.analysis_meta if isinstance(report.analysis_meta, dict) else {}
    skipped = meta.get("skipped")
    if not isinstance(skipped, dict):
        return []
    findings = []
    for key in sorted(skipped):
        reason = skipped[key]
        findings.append(
            Finding(
                code="skipped-analysis:%s" % key,
                severity="info",
                title="Analysis step skipped: %s" % key,
                detail="not evaluated: %s" % reason,
                recommendation=(
                    "Re-run the analysis with the inputs required by %s to evaluate it."
                    % key
                ),
                evidence={"key": key, "reason": reason},
            )
        )
    return findings


def _check_approximate_reference(report: Report, thresholds: Thresholds) -> List[Finding]:
    reference = report.reference if isinstance(report.reference, dict) else {}
    kind = reference.get("type")
    if not isinstance(kind, str) or kind.strip().lower() != "approximate":
        return []
    source = reference.get("source")
    source_text = source if isinstance(source, str) and source else "an approximate source"
    detail = (
        "recall was measured against approximate (quantized) reference results from %s "
        "rather than exact ground truth; treat the recall values as an estimate with "
        "no guaranteed bound on the true recall." % source_text
    )
    return [
        Finding(
            code="approximate-reference",
            severity="info",
            title="Reference results are approximate",
            detail=detail,
            recommendation=(
                "Provide a brute-force ground truth to measure recall against exact "
                "neighbours."
            ),
            evidence={"type": kind, "source": reference.get("source")},
        )
    ]


RULES: Tuple[Rule, ...] = (
    Rule(
        code="empty-index",
        severity="info",
        index_types=None,
        description="The index holds no measurable element.",
        check=_check_empty_index,
    ),
    Rule(
        code="hgraph-components",
        severity="warning",
        index_types=frozenset({HGRAPH}),
        description="The proximity graph is fragmented or the largest component is too small.",
        check=_check_hgraph_components,
    ),
    Rule(
        code="isolated-nodes",
        severity="warning",
        index_types=frozenset({HGRAPH}),
        description="Too many nodes have out-degree zero.",
        check=_check_isolated_nodes,
    ),
    Rule(
        code="low-average-degree",
        severity="warning",
        index_types=frozenset({HGRAPH}),
        description="The average node degree is too low.",
        check=_check_low_average_degree,
    ),
    Rule(
        code="low-recall-base",
        severity="critical",
        index_types=None,
        description="Recall measured on the base data is below the threshold.",
        check=_check_low_recall_base,
    ),
    Rule(
        code="low-recall-query",
        severity="warning",
        index_types=None,
        description="Recall measured on the query sample is below the threshold.",
        check=_check_low_recall_query,
    ),
    Rule(
        code="quantization-bias",
        severity="warning",
        index_types=None,
        description="The quantization bias ratio is above the threshold.",
        check=_check_quantization_bias,
    ),
    Rule(
        code="quantization-inversion",
        severity="warning",
        index_types=None,
        description="Quantized distances invert the ranking too often.",
        check=_check_quantization_inversion,
    ),
    Rule(
        code="deleted-ratio",
        severity="warning",
        index_types=None,
        description="Too many deleted elements remain in the index.",
        check=_check_deleted_ratio,
    ),
    Rule(
        code="duplicate-ratio",
        severity="info",
        index_types=frozenset({HGRAPH, PYRAMID}),
        description="The duplicate vector ratio is above the informational threshold.",
        check=_check_duplicate_ratio,
    ),
    Rule(
        code="pyramid-low-recall-nodes",
        severity="warning",
        index_types=frozenset({PYRAMID}),
        description="Some pyramid nodes have a very low recall contribution.",
        check=_check_pyramid_low_recall_nodes,
    ),
    Rule(
        code="sindi-doc-prune",
        severity="warning",
        index_types=frozenset({SINDI, SINDI_V2}),
        description="SINDI document pruning or quantization recall is too low.",
        check=_check_sindi_doc_prune,
    ),
    Rule(
        code="skipped-analysis",
        severity="info",
        index_types=None,
        description="One finding per analysis step that was skipped.",
        check=_check_skipped_analysis,
    ),
    Rule(
        code="approximate-reference",
        severity="info",
        index_types=None,
        description="Recall was measured against approximate reference results.",
        check=_check_approximate_reference,
    ),
)


def evaluate_rules(report: Report, thresholds: Optional[Thresholds] = None) -> List[Finding]:
    """Run every applicable rule against ``report`` and collect its findings."""
    thresholds = resolve_thresholds(thresholds)
    index_type = normalize_index_type(report.index_type)
    findings: List[Finding] = []
    for rule in RULES:
        if not rule.applies_to(index_type):
            continue
        produced = rule.check(report, thresholds)
        if produced:
            findings.extend(produced)
    return findings
