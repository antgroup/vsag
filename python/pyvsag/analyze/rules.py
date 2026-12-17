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

from .i18n import normalize_lang
from .report import Finding, Report, missed_cause_rows


def _tr(lang, en: str, zh: str) -> str:
    """Return the Chinese text ``zh`` for ``lang == "zh"``, otherwise ``en``."""
    return zh if lang == "zh" else en

#: Version of the rule registry (:data:`RULES`) and of the threshold set.
#: Bump it whenever a rule is added, removed, re-scoped to other index types or
#: given a different default threshold, so that reports produced by different
#: releases can be told apart.
RULES_VERSION = 2

HGRAPH = "hgraph"

_INDEX_TYPE_ALIASES = {
    "hgraph": HGRAPH,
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
)


@dataclass
class Thresholds:
    """Tunable rule thresholds.

    ``low_recall_warning`` / ``low_recall_critical`` are the recall values at
    or below which a warning / critical finding is raised.  The quantization
    thresholds are ratios (0-1).  ``min_max_component_ratio`` is the minimum
    share of nodes the largest connected component must hold.

    ``missed_recall_dominant_share`` is the share of ``missed_total`` a single
    missed-recall cause must reach before its rule fires, and
    ``missed_recall_min_misses`` is the minimum number of misses (over the
    analyzed queries) below which the shares are considered too noisy to act on.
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
    missed_recall_dominant_share: float = 0.30
    missed_recall_min_misses: int = 10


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
    check: Callable[[Report, Thresholds, str], List[Finding]]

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


#: Quantization metric keys emitted by the HGraph analyzer
#: (``src/analyzer/hgraph_analyzer.cpp``): base-side metrics in the stats and
#: ``*_query`` metrics in the search analysis.
_BIAS_BASE_KEYS = ("quantization_bias_ratio",)
_BIAS_QUERY_KEYS = ("quantization_bias_ratio_query",)
_INVERSION_BASE_KEYS = ("quantization_inversion_count_rate",)
_INVERSION_QUERY_KEYS = ("quantization_inversion_count_rate_query",)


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
    """Return the base-side (stats) and query-side (analysis) measurements."""
    measured = []
    stats_base = _named_number(report.stats, base_keys)
    if stats_base is not None:
        measured.append(stats_base)
    query = _named_metric(report, query_keys)
    if query is not None:
        measured.append(query)
    return measured


def _fmt(value) -> str:
    """Format a number for a human-readable detail string."""
    if value is None:
        return "n/a"
    number = float(value)
    if number.is_integer() and abs(number) < 1e15:
        return "%d" % int(number)
    return "%.6g" % number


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
    if _has_metrics(report.stats):
        return False
    return not _has_measurements(report.analysis)


def _has_metrics(stats) -> bool:
    if not isinstance(stats, dict):
        return False
    return any(key in stats for key in _METRIC_KEYS)


def _has_measurements(analysis) -> bool:
    """True when the search analysis holds a numeric value for a known metric."""
    return any(_number(analysis, key) is not None for key in _METRIC_KEYS)


def _check_empty_index(report: Report, thresholds: Thresholds, lang: str = "en") -> List[Finding]:
    if not _is_empty_index(report):
        return []
    total = _number(report.stats, "total_count")
    if total is None:
        detail = _tr(
            lang,
            "the index statistics contain no measurable metric, so no health metric "
            "can be evaluated.",
            "索引统计中没有任何可度量的指标，因此无法评估健康指标。",
        )
    else:
        detail = _tr(
            lang,
            "the index reports total_count=%s, so no health metric can be evaluated.",
            "索引报告 total_count=%s，因此无法评估健康指标。",
        ) % _fmt(total)
    return [
        Finding(
            code="empty-index",
            severity="info",
            title=_tr(lang, "Index is empty", "索引为空"),
            detail=detail,
            recommendation=_tr(
                lang,
                "Build the index before diagnosing it; metric findings are suppressed.",
                "请先构建索引再进行诊断；指标类发现会被抑制。",
            ),
            evidence={"total_count": total},
        )
    ]


def _check_hgraph_components(
    report: Report, thresholds: Thresholds, lang: str = "en"
) -> List[Finding]:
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
                _tr(
                    lang,
                    "maximal_component_size=%s is %.1f%% of the %s reachable slots",
                    "maximal_component_size=%s 为可达槽位的 %.1f%%（可达槽位 %s 个）",
                )
                % (_fmt(maximal), ratio * 100.0, _fmt(denominator))
            )
    if not reasons:
        return []

    detail = (
        _tr(
            lang,
            "the proximity graph is fragmented (%s); a healthy graph is a single "
            "connected component covering at least %.0f%% of the index.",
            "邻近图出现分裂（%s）；健康的图应是单个连通分量，并覆盖索引中至少 %.0f%% 的元素。",
        )
        % ("; ".join(reasons), thresholds.min_max_component_ratio * 100.0)
    )
    return [
        Finding(
            code="hgraph-components",
            severity="warning",
            title=_tr(lang, "Proximity graph is fragmented", "邻近图出现分裂"),
            detail=detail,
            recommendation=_tr(
                lang,
                "Rebuild the index, or raise the graph degree (max_degree) so that the "
                "graph stays connected.",
                "重建索引，或提高图的度数（max_degree）以保持图连通。",
            ),
            evidence={
                "connect_components": components,
                "maximal_component_size": maximal,
                "total_count": total,
                "denominator": denominator,
            },
        )
    ]


def _check_isolated_nodes(
    report: Report, thresholds: Thresholds, lang: str = "en"
) -> List[Finding]:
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
        _tr(
            lang,
            "%s nodes have out-degree 0, i.e. %.1f%% of total_count=%s, above the %.0f%% "
            "threshold; isolated nodes cannot be reached by the search.",
            "%s 个节点的出度为 0，占 %.1f%%（total_count=%s），超过 %.0f%% 阈值；"
            "孤立节点无法被搜索到达。",
        )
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
            title=_tr(lang, "Many isolated nodes in the proximity graph", "邻近图中存在大量孤立节点"),
            detail=detail,
            recommendation=_tr(
                lang,
                "Rebuild the index, and check the graph degree and the insertion order "
                "of the data.",
                "重建索引，并检查图的度数以及数据的插入顺序。",
            ),
            evidence={
                "isolated_count": isolated,
                "total_count": total,
                "isolated_ratio": ratio,
            },
        )
    ]


def _check_low_average_degree(
    report: Report, thresholds: Thresholds, lang: str = "en"
) -> List[Finding]:
    if _is_empty_index(report):
        return []
    average_degree = _number(report.stats, "average_degree")
    if average_degree is None or average_degree >= thresholds.average_degree_warning:
        return []
    detail = (
        _tr(
            lang,
            "average_degree=%s is below %.2f; a sparse graph limits recall and hurts "
            "connectivity.",
            "average_degree=%s 低于 %.2f；稀疏的图会限制召回并损害连通性。",
        )
        % (_fmt(average_degree), thresholds.average_degree_warning)
    )
    return [
        Finding(
            code="low-average-degree",
            severity="warning",
            title=_tr(lang, "Average node degree is low", "平均节点度数偏低"),
            detail=detail,
            recommendation=_tr(
                lang,
                "Raise max_degree (or base_degree in the build parameters) and rebuild "
                "the index.",
                "提高 max_degree（或构建参数中的 base_degree）并重建索引。",
            ),
            evidence={
                "average_degree": average_degree,
                "threshold": thresholds.average_degree_warning,
            },
        )
    ]


def _recall_base_finding(recall, thresholds: Thresholds, lang: str = "en") -> List[Finding]:
    """Build the low-recall-base finding for one recall value, if it is low."""
    if recall is None or recall >= thresholds.low_recall_warning:
        return []
    severity = "critical" if recall < thresholds.low_recall_critical else "warning"
    detail = (
        _tr(
            lang,
            "recall_base=%s is below the %.2f threshold (critical threshold %.2f).",
            "recall_base=%s 低于 %.2f 阈值（critical 阈值 %.2f）。",
        )
        % (_fmt(recall), thresholds.low_recall_warning, thresholds.low_recall_critical)
    )
    evidence = {
        "recall_base": recall,
        "warning_threshold": thresholds.low_recall_warning,
        "critical_threshold": thresholds.low_recall_critical,
    }
    return [
        Finding(
            code="low-recall-base",
            severity=severity,
            title=_tr(lang, "Recall on the base data is low", "底库数据的召回率偏低"),
            detail=detail,
            recommendation=_tr(
                lang,
                "Raise ef_search or the graph degree, and check the quantization "
                "parameters of the index.",
                "提高 ef_search 或图的度数，并检查索引的量化参数。",
            ),
            evidence=evidence,
        )
    ]


def _check_low_recall_base(
    report: Report, thresholds: Thresholds, lang: str = "en"
) -> List[Finding]:
    if _is_empty_index(report):
        return []
    return _recall_base_finding(_number(report.stats, "recall_base"), thresholds, lang)


def _check_low_recall_query(
    report: Report, thresholds: Thresholds, lang: str = "en"
) -> List[Finding]:
    if _is_empty_index(report):
        return []
    recall = _metric(report, "recall_query")
    if recall is None or recall >= thresholds.low_recall_warning:
        return []
    detail = _tr(
        lang,
        "recall_query=%s is below the %.2f threshold.",
        "recall_query=%s 低于 %.2f 阈值。",
    ) % (
        _fmt(recall),
        thresholds.low_recall_warning,
    )
    return [
        Finding(
            code="low-recall-query",
            severity="warning",
            title=_tr(lang, "Recall on the query sample is low", "查询样本的召回率偏低"),
            detail=detail,
            recommendation=_tr(
                lang,
                "Raise ef_search, or increase the number of analyzed queries to confirm "
                "the result.",
                "提高 ef_search，或增加分析的查询数量以确认结果。",
            ),
            evidence={"recall_query": recall, "threshold": thresholds.low_recall_warning},
        )
    ]


def _check_quantization_bias(
    report: Report, thresholds: Thresholds, lang: str = "en"
) -> List[Finding]:
    if _is_empty_index(report):
        return []
    measured = []
    for name, value in _quantization_measurements(report, _BIAS_BASE_KEYS, _BIAS_QUERY_KEYS):
        if value > thresholds.quantization_bias_warning:
            measured.append((name, value))
    if not measured:
        return []
    detail = _tr(lang, "%s; the threshold is %.2f.", "%s；阈值为 %.2f。") % (
        ", ".join("%s=%s" % (name, _fmt(value)) for name, value in measured),
        thresholds.quantization_bias_warning,
    )
    return [
        Finding(
            code="quantization-bias",
            severity="warning",
            title=_tr(lang, "Quantization bias is high", "量化偏差偏高"),
            detail=detail,
            recommendation=_tr(
                lang,
                "Enable reorder (reorder=true) or switch to a finer quantizer such as "
                "sq8/fp32 to reduce the quantization bias.",
                "启用重排（reorder=true）或改用更精细的量化器（如 sq8/fp32）以降低量化偏差。",
            ),
            evidence={
                "measurements": {name: value for name, value in measured},
                "threshold": thresholds.quantization_bias_warning,
            },
        )
    ]


def _check_quantization_inversion(
    report: Report, thresholds: Thresholds, lang: str = "en"
) -> List[Finding]:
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
    detail = _tr(lang, "%s; the threshold is %.2f.", "%s；阈值为 %.2f。") % (
        ", ".join("%s=%s" % (name, _fmt(value)) for name, value in measured),
        thresholds.quantization_inversion_warning,
    )
    return [
        Finding(
            code="quantization-inversion",
            severity="warning",
            title=_tr(lang, "Quantized distances invert the ranking", "量化距离颠倒了排序"),
            detail=detail,
            recommendation=_tr(
                lang,
                "Enable reorder (reorder=true) or use a finer quantizer; inverted pairs "
                "directly hurt recall.",
                "启用重排（reorder=true）或使用更精细的量化器；顺序颠倒的近邻对会直接损害召回率。",
            ),
            evidence={
                "measurements": {name: value for name, value in measured},
                "threshold": thresholds.quantization_inversion_warning,
            },
        )
    ]


def _check_deleted_ratio(
    report: Report, thresholds: Thresholds, lang: str = "en"
) -> List[Finding]:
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
        _tr(
            lang,
            "deleted_count=%s is %.1f%% of total_count=%s, above the %.0f%% threshold.",
            "deleted_count=%s 占 %.1f%% 的比例（total_count=%s），超过 %.0f%% 阈值。",
        )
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
            title=_tr(
                lang, "Many deleted elements remain in the index", "索引中残留大量已删除元素"
            ),
            detail=detail,
            recommendation=_tr(
                lang,
                "Rebuild the index or run a compaction so that deleted elements no longer "
                "degrade the search.",
                "重建索引或执行压缩整理，使已删除元素不再拖累搜索。",
            ),
            evidence={
                "deleted_count": deleted,
                "total_count": total,
                "deleted_ratio": ratio,
            },
        )
    ]


def _duplicate_ratio_finding(
    duplicate_ratio, thresholds: Thresholds, lang: str = "en"
) -> List[Finding]:
    """Build the informational duplicate-ratio finding for one value, if it is high."""
    if duplicate_ratio is None or duplicate_ratio <= thresholds.duplicate_ratio_info:
        return []
    detail = _tr(
        lang,
        "duplicate_ratio=%s is above the %.2f informational threshold.",
        "duplicate_ratio=%s 高于 %.2f 的提示阈值。",
    ) % (
        _fmt(duplicate_ratio),
        thresholds.duplicate_ratio_info,
    )
    evidence = {
        "duplicate_ratio": duplicate_ratio,
        "threshold": thresholds.duplicate_ratio_info,
    }
    return [
        Finding(
            code="duplicate-ratio",
            severity="info",
            title=_tr(lang, "Many duplicate vectors in the index", "索引中存在大量重复向量"),
            detail=detail,
            recommendation=_tr(
                lang,
                "Deduplicate the base data if the duplicates are not intentional; they "
                "waste memory and build time.",
                "如果重复并非有意为之，请对底库数据去重；重复向量会浪费内存和构建时间。",
            ),
            evidence=evidence,
        )
    ]


def _check_duplicate_ratio(
    report: Report, thresholds: Thresholds, lang: str = "en"
) -> List[Finding]:
    if _is_empty_index(report):
        return []
    return _duplicate_ratio_finding(_number(report.stats, "duplicate_ratio"), thresholds, lang)


def _check_skipped_analysis(
    report: Report, thresholds: Thresholds, lang: str = "en"
) -> List[Finding]:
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
                title=_tr(lang, "Analysis step skipped: %s", "分析步骤被跳过：%s") % key,
                detail=_tr(lang, "not evaluated: %s", "未评估：%s") % reason,
                recommendation=_tr(
                    lang,
                    "Re-run the analysis with the inputs required by %s to evaluate it.",
                    "使用 %s 所需的输入重新运行分析以对其进行评估。",
                )
                % key,
                evidence={"key": key, "reason": reason},
            )
        )
    return findings


def _check_approximate_reference(
    report: Report, thresholds: Thresholds, lang: str = "en"
) -> List[Finding]:
    reference = report.reference if isinstance(report.reference, dict) else {}
    kind = reference.get("type")
    if not isinstance(kind, str) or kind.strip().lower() != "approximate":
        return []
    source = reference.get("source")
    source_text = (
        source
        if isinstance(source, str) and source
        else _tr(lang, "an approximate source", "近似来源")
    )
    detail = _tr(
        lang,
        "recall was measured against approximate (quantized) reference results from %s "
        "rather than exact ground truth; treat the recall values as an estimate with "
        "no guaranteed bound on the true recall.",
        "召回率是针对来自 %s 的近似（量化）参考结果而非精确标准答案测得的；"
        "请将召回率视为估计值，真实召回率没有保证的界限。",
    ) % source_text
    return [
        Finding(
            code="approximate-reference",
            severity="info",
            title=_tr(lang, "Reference results are approximate", "参考结果为近似结果"),
            detail=detail,
            recommendation=_tr(
                lang,
                "Provide a brute-force ground truth to measure recall against exact "
                "neighbours.",
                "请提供暴力计算的标准答案，以便针对精确近邻衡量召回率。",
            ),
            evidence={"type": kind, "source": reference.get("source")},
        )
    ]


# ---------------------------------------------------------------------------
# Missed-recall attribution
# ---------------------------------------------------------------------------
#
# The native HGraph analyzer classifies every reference neighbor the search did
# not return into one of five causes (``summary`` of the ``missed_recall`` block):
# ``never_reached`` (not visited), ``evicted_from_candidates`` (visited but not
# kept by the ef_search-sized candidate pool), ``lost_in_reorder`` (kept, but the
# precise reorder stage ranked it out of the top-k), ``topk_cut`` (kept, no
# reorder stage, ranked just outside the top-k by the search distance) and
# ``unknown``.
#
# ``quantization.evaluated`` is only true when the index keeps a lossless precise
# copy *and* reorders, so "enable reorder" is never the right advice for a cause
# observed in that mode; the quantization branch only points at finer search
# codes.  ``topk_cut`` is the mirror case: it is attributed only when no reorder
# stage ran, so its advice is to add one, unless the search codes themselves are
# lossless (genuine near-ties at the cut).
#
# The spec tuple is ``(cause, code, severity, title, meaning)``; the
# recommendation is selected per cause from
# :data:`_MISSED_RECALL_RECOMMENDATIONS`.

#: ``missed_recall.quantization.reason`` emitted by ``hgraph_analyzer.cpp`` when
#: the search codes carry no quantization error.
_LOSSLESS_SEARCH_CODES_REASON = "the search codes are lossless"

_MISSED_RECALL_CAUSE_SPECS = (
    (
        "never_reached",
        "missed-recall-never-reached",
        "warning",
        "Missed neighbors were never visited",
        "the graph search never visited them, so ef_search and graph connectivity decide",
    ),
    (
        "evicted_from_candidates",
        "missed-recall-evicted-from-candidates",
        "warning",
        "Missed neighbors were pushed out of the candidate pool",
        "they were visited, but the ef_search-sized candidate pool did not keep them",
    ),
    (
        "lost_in_reorder",
        "missed-recall-lost-in-reorder",
        "warning",
        "Missed neighbors were ranked out during reordering",
        "they reached the candidate pool with reorder enabled, but the precise reorder stage "
        "ranked them out of the top-k",
    ),
    (
        "topk_cut",
        "missed-recall-topk-cut",
        "warning",
        "Missed neighbors ranked just below the top-k cut",
        "they reached the candidate pool but ranked just outside the top-k by the search "
        "distance, and no reorder step re-ranked them",
    ),
    (
        "unknown",
        "missed-recall-unknown",
        "info",
        "Missed neighbors have no recorded explanation",
        "the reasoning trace records no evidence for them, or the search route does not record "
        "every way a candidate can leave the pool",
    ),
)

#: Recommendation variants per cause.  ``default`` always applies; the
#: ``quantization`` variant is used for ``evicted_from_candidates`` once the
#: analyzer flags quantization contributors, and the ``lossless`` variant for
#: ``topk_cut`` when ``quantization.reason`` says the search codes are lossless.
_MISSED_RECALL_RECOMMENDATIONS = {
    "never_reached": {
        "default": (
            "Raise ef_search; if the misses persist, check graph connectivity "
            "(connect_components, maximal_component_size, proximity_recall_neighbor) and the "
            "entry point, or rebuild the index with a higher max_degree."
        ),
    },
    "evicted_from_candidates": {
        "default": (
            "Raise ef_search so that the candidate pool is larger and keeps more of the "
            "visited neighbors."
        ),
        "quantization": (
            "Quantization error pushed these neighbors out of the candidate pool: use finer "
            "search codes (for example sq8, or fp32 as base_quantization_type) or raise "
            "ef_search so that the precise reorder stage sees them."
        ),
    },
    "lost_in_reorder": {
        "default": (
            "Raise the reorder pool (a larger reorder candidate count or ef_search) or use more "
            "precise reorder codes (for example fp32 as precise_quantization_type); the precise "
            "reorder stage ranked these neighbors out of the result."
        ),
    },
    "topk_cut": {
        "default": (
            "Enable precise reorder (use_reorder with a finer precise_quantization_type) or use "
            "finer search codes such as sq8/fp32: no reorder stage re-ranked these neighbors, "
            "so the search distance decided the cut."
        ),
        "lossless": (
            "The search codes are lossless, so these are genuine near-ties at the top-k cut; "
            "raise topk if they matter."
        ),
    },
    "unknown": {
        "default": (
            "Inspect the matching entries in missed_recall.samples and re-run with a search "
            "route whose reasoning is recorded; conjugate-graph, fused RaBitQ, parallel search, "
            "duplicate-capable and distance-threshold searches are not fully attributable."
        ),
    },
}

#: Chinese variant of each cause spec: ``cause -> (title, meaning)``.
_MISSED_RECALL_CAUSE_SPECS_ZH = {
    "never_reached": (
        "遗漏的近邻从未被访问",
        "图搜索从未访问到它们，因此由 ef_search 和图连通性决定",
    ),
    "evicted_from_candidates": (
        "遗漏的近邻被挤出候选池",
        "它们被访问过，但大小为 ef_search 的候选池没有保留它们",
    ),
    "lost_in_reorder": (
        "遗漏的近邻在重排阶段被排在后",
        "它们已进入候选池且启用了重排，但精确重排阶段把它们排在了 top-k 之外",
    ),
    "topk_cut": (
        "遗漏的近邻排在 top-k 截断线之后",
        "它们进入了候选池，但按搜索距离排在 top-k 之外，且没有重排步骤对它们重新排序",
    ),
    "unknown": (
        "遗漏的近邻没有记录原因",
        "推理记录中没有它们的证据，或该搜索路径没有记录候选离开候选池的所有方式",
    ),
}

#: Chinese variant of :data:`_MISSED_RECALL_RECOMMENDATIONS`, keyed by cause and
#: variant name (``default``, ``quantization``, ``lossless``).
_MISSED_RECALL_RECOMMENDATIONS_ZH = {
    "never_reached": {
        "default": (
            "提高 ef_search；若遗漏仍然存在，请检查图的连通性（connect_components、"
            "maximal_component_size、proximity_recall_neighbor）和入口点，"
            "或使用更高的 max_degree 重建索引。"
        ),
    },
    "evicted_from_candidates": {
        "default": "提高 ef_search，使候选池更大，从而保留更多已访问的近邻。",
        "quantization": (
            "量化误差将这些近邻挤出了候选池：请使用更精细的搜索编码（例如 sq8，"
            "或使用 fp32 作为 base_quantization_type），或提高 ef_search "
            "让精确重排阶段能看到它们。"
        ),
    },
    "lost_in_reorder": {
        "default": (
            "扩大重排候选池（更大的重排候选数量或 ef_search），或使用更精确的重排编码"
            "（例如使用 fp32 作为 precise_quantization_type）；"
            "精确重排阶段把这些近邻排出了结果之外。"
        ),
    },
    "topk_cut": {
        "default": (
            "启用精确重排（开启 use_reorder 并使用更精细的 precise_quantization_type），"
            "或使用 sq8/fp32 等更精细的搜索编码：没有重排阶段重新排序这些近邻，"
            "因此由搜索距离决定了截断。"
        ),
        "lossless": "搜索编码是无损的，因此这些是 top-k 截断处的真正近似并列；若它们重要，请增大 topk。",
    },
    "unknown": {
        "default": (
            "请检查 missed_recall.samples 中对应的条目，并使用会记录推理过程的搜索路径重新运行；"
            "共轭图（conjugate-graph）、融合 RaBitQ、并行搜索、支持重复数据的搜索以及"
            "距离阈值搜索无法完全归因。"
        ),
    },
}

_SEVERITY_LADDER = ("critical", "warning", "info")


def _downgrade_severity(severity: str) -> str:
    """Return the next lower severity (``critical`` -> ``warning`` -> ``info``)."""
    position = _SEVERITY_LADDER.index(severity)
    return _SEVERITY_LADDER[min(position + 1, len(_SEVERITY_LADDER) - 1)]


def _quantization_contributors(quantization) -> int:
    """Return the number of misses the analyzer flagged as quantization contributors."""
    if not isinstance(quantization, dict) or quantization.get("evaluated") is not True:
        return 0
    return int(_number(quantization, "contributor_count") or 0.0)


def _quantization_reason(quantization) -> str:
    """Return ``quantization.reason`` (``""`` when the analyzer evaluated quantization)."""
    if not isinstance(quantization, dict):
        return ""
    reason = quantization.get("reason")
    return reason.strip() if isinstance(reason, str) else ""


def _missed_recall_recommendation(cause: str, quantization, lang: str = "en") -> str:
    """Return the recommendation for ``cause`` given the quantization block.

    ``quantization.evaluated`` is only true when HGraph already keeps a lossless
    precise copy and reorders, so the eviction advice never says "enable reorder";
    it points at finer search codes instead.  ``topk_cut`` cannot co-occur with
    reorder, so it stays silent about quantization contributors and instead
    points at adding a precise reorder stage, unless the search codes are
    lossless and the misses are genuine near-ties at the cut.
    """
    table = (
        _MISSED_RECALL_RECOMMENDATIONS_ZH
        if lang == "zh"
        else _MISSED_RECALL_RECOMMENDATIONS
    )
    variants = table.get(cause) or {}
    if cause == "evicted_from_candidates" and _quantization_contributors(quantization) > 0:
        return variants.get("quantization", variants["default"])
    if cause == "topk_cut" and _quantization_reason(quantization) == _LOSSLESS_SEARCH_CODES_REASON:
        return variants.get("lossless", variants["default"])
    return variants["default"]


def _missed_recall_cause_findings(
    report: Report, thresholds: Thresholds, spec, lang: str = "en"
) -> List[Finding]:
    """Build the finding for one missed-recall cause, if its share is dominant."""
    cause, code, severity, title, meaning = spec
    block = report.missed_recall if isinstance(report.missed_recall, dict) else None
    if block is None:
        return []

    missed_total = _number(block, "missed_total")
    if missed_total is None or missed_total < thresholds.missed_recall_min_misses:
        return []

    counts = {name: (count, ratio) for name, count, ratio in missed_cause_rows(block)}
    count, share = counts.get(cause, (0, 0.0))
    if count <= 0 or share < thresholds.missed_recall_dominant_share:
        return []

    reference = block.get("reference") if isinstance(block.get("reference"), dict) else {}
    reference_type = str(reference.get("type") or "unknown")
    reference_source = str(reference.get("source") or "unknown")
    approximate = reference_type.strip().lower() == "approximate"

    quantization = block.get("quantization") if isinstance(block.get("quantization"), dict) else {}
    evaluated = quantization.get("evaluated") is True
    contributors = _quantization_contributors(quantization)

    if lang == "zh":
        zh_title, zh_meaning = _MISSED_RECALL_CAUSE_SPECS_ZH.get(cause, (title, meaning))
        title, meaning = zh_title, zh_meaning
    detail = _tr(
        lang,
        "%s of the %s missed neighbors (%.1f%%) are attributed to %s: %s.",
        "%s / %s 个遗漏近邻（%.1f%%）归因于 %s：%s。",
    ) % (
        _fmt(count),
        _fmt(missed_total),
        share * 100.0,
        cause,
        meaning,
    )
    if cause == "evicted_from_candidates" and contributors > 0:
        detail += _tr(
            lang,
            " %s of the misses carry a quantization contributor flag.",
            "%s 条遗漏带有量化贡献标记。",
        ) % _fmt(contributors)
    if approximate:
        detail += _tr(
            lang,
            " The reference results are approximate (source=%s), so these shares are relative to "
            "an approximate reference rather than to exact ground truth.",
            "参考结果为近似结果（source=%s），因此这些占比是相对于近似参考而非精确标准答案计算的。",
        ) % reference_source

    evidence = {
        "cause": cause,
        "count": count,
        "share": share,
        "missed_total": missed_total,
        "expected_total": _number(block, "expected_total"),
        "queries_analyzed": _number(block, "queries_analyzed"),
        "min_share": thresholds.missed_recall_dominant_share,
        "min_misses": thresholds.missed_recall_min_misses,
        "reference_type": reference_type,
        "reference_source": reference_source,
        "quantization_evaluated": evaluated,
        "quantization_contributor_count": contributors,
        "quantization_reason": _quantization_reason(quantization),
    }
    return [
        Finding(
            code=code,
            severity=_downgrade_severity(severity) if approximate else severity,
            title=title,
            detail=detail,
            recommendation=_missed_recall_recommendation(cause, quantization, lang),
            evidence=evidence,
        )
    ]


def _missed_recall_cause_rule(spec) -> Rule:
    """Return the :class:`Rule` for one missed-recall cause spec."""
    cause = spec[0]

    def check(
        report: Report, thresholds: Thresholds, lang: str, _spec=spec
    ) -> List[Finding]:
        return _missed_recall_cause_findings(report, thresholds, _spec, lang)

    return Rule(
        code=spec[1],
        severity=spec[2],
        index_types=frozenset({HGRAPH}),
        description=(
            "Most missed reference neighbors are attributed to %s in the missed-recall "
            "attribution." % cause
        ),
        check=check,
    )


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
        index_types=frozenset({HGRAPH}),
        description="The duplicate vector ratio is above the informational threshold.",
        check=_check_duplicate_ratio,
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
) + tuple(_missed_recall_cause_rule(spec) for spec in _MISSED_RECALL_CAUSE_SPECS)


def evaluate_rules(
    report: Report, thresholds: Optional[Thresholds] = None, lang: str = "en"
) -> List[Finding]:
    """Run every applicable rule against ``report`` and collect its findings."""
    lang = normalize_lang(lang)
    thresholds = resolve_thresholds(thresholds)
    index_type = normalize_index_type(report.index_type)
    findings: List[Finding] = []
    for rule in RULES:
        if not rule.applies_to(index_type):
            continue
        produced = rule.check(report, thresholds, lang)
        if produced:
            findings.extend(produced)
    return findings
