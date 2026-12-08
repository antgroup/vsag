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

"""Data model for the pyvsag index diagnosis report.

The report is a plain, JSON-serialisable structure.  It is assembled from the
dictionaries produced by ``Index.get_stats()`` and ``Index.analyze(...)``,
from the optional missed-recall block, and from the findings produced by
:mod:`pyvsag.analyze.rules`.

This module is deliberately free of ``cffi`` and native imports so that it can
be imported without loading ``libvsag_c``.
"""

import json
from dataclasses import dataclass, field
from typing import Dict, List, Optional

REPORT_VERSION = 1

#: Ordering of finding severities; higher numbers are more severe.
SEVERITY_ORDER = {"info": 0, "warning": 1, "critical": 2}

_UNKNOWN_REFERENCE = {"type": "unknown", "source": "unknown", "note": ""}


def _plain(value):
    """Return a JSON-friendly copy of ``value`` (mappings and lists are copied)."""
    if isinstance(value, dict):
        return {key: _plain(item) for key, item in value.items()}
    if isinstance(value, (list, tuple)):
        return [_plain(item) for item in value]
    return value


def _decode(value, name):
    """Decode a JSON string (or bytes) input; return any other value unchanged.

    The C++ APIs return JSON text, so the report accepts it as well as the parsed
    dictionaries.  Text that is not a JSON object raises ``ValueError``.
    """
    if isinstance(value, (bytes, bytearray)):
        value = value.decode("utf-8")
    if not isinstance(value, str):
        return value
    try:
        decoded = json.loads(value)
    except ValueError as error:
        raise ValueError("%s is not valid JSON: %s" % (name, error)) from None
    if not isinstance(decoded, dict):
        raise ValueError("%s must be a JSON object, got %s" % (name, type(decoded).__name__))
    return decoded


def _mapping(value) -> dict:
    """Return ``value`` as a plain dict, or an empty dict when it is not a mapping."""
    return _plain(value) if isinstance(value, dict) else {}


@dataclass(frozen=True)
class Finding:
    """A single diagnostic finding."""

    code: str
    severity: str
    title: str
    detail: str
    recommendation: str = ""
    evidence: dict = field(default_factory=dict)

    def __post_init__(self):
        if self.severity not in SEVERITY_ORDER:
            raise ValueError(
                "invalid severity %r for finding %r; expected one of: %s"
                % (self.severity, self.code, ", ".join(sorted(SEVERITY_ORDER)))
            )

    def to_dict(self) -> dict:
        return {
            "code": self.code,
            "severity": self.severity,
            "title": self.title,
            "detail": self.detail,
            "recommendation": self.recommendation,
            "evidence": _mapping(self.evidence),
        }

    @classmethod
    def from_dict(cls, payload) -> "Finding":
        data = payload if isinstance(payload, dict) else {}
        return cls(
            code=str(data.get("code", "")),
            severity=str(data.get("severity", "info")),
            title=str(data.get("title", "")),
            detail=str(data.get("detail", "")),
            recommendation=str(data.get("recommendation", "")),
            evidence=_mapping(data.get("evidence")),
        )


@dataclass
class Report:
    """A complete, self-contained index diagnosis report."""

    index: dict = field(default_factory=dict)
    stats: dict = field(default_factory=dict)
    analysis: Optional[dict] = None
    analysis_meta: dict = field(default_factory=dict)
    reference: dict = field(default_factory=lambda: dict(_UNKNOWN_REFERENCE))
    missed_recall: Optional[dict] = None
    findings: List[Finding] = field(default_factory=list)
    ai: Optional[dict] = None

    @property
    def index_type(self) -> str:
        """Normalised-free index type name, or ``""`` when it is unknown."""
        meta = self.analysis_meta if isinstance(self.analysis_meta, dict) else {}
        name = meta.get("index_type")
        if not isinstance(name, str) or not name.strip():
            index = self.index if isinstance(self.index, dict) else {}
            name = index.get("index_name")
        if not isinstance(name, str):
            return ""
        return name.strip()

    def to_dict(self) -> dict:
        """Return a stable, JSON-serialisable representation of the report."""
        payload = {
            "report_version": REPORT_VERSION,
            "index": _mapping(self.index),
            "analysis_meta": _mapping(self.analysis_meta),
            "reference": _mapping(self.reference),
            "findings": [finding.to_dict() for finding in self.findings or []],
            "stats": _mapping(self.stats),
        }
        if self.analysis is not None:
            payload["analysis"] = _mapping(self.analysis)
        if self.missed_recall is not None:
            payload["missed_recall"] = _mapping(self.missed_recall)
        if self.ai is not None:
            payload["ai"] = _mapping(self.ai)
        return payload

    @classmethod
    def from_dict(cls, payload) -> "Report":
        """Rebuild a report from :meth:`to_dict` output."""
        data = payload if isinstance(payload, dict) else {}
        analysis = data.get("analysis")
        missed_recall = data.get("missed_recall")
        ai = data.get("ai")
        return cls(
            index=_mapping(data.get("index")),
            stats=_mapping(data.get("stats")),
            analysis=_mapping(analysis) if isinstance(analysis, dict) else None,
            analysis_meta=_mapping(data.get("analysis_meta")),
            reference=_mapping(data.get("reference")) or dict(_UNKNOWN_REFERENCE),
            missed_recall=_mapping(missed_recall) if isinstance(missed_recall, dict) else None,
            findings=[Finding.from_dict(item) for item in data.get("findings") or []],
            ai=_mapping(ai) if isinstance(ai, dict) else None,
        )

    def sorted_findings(self) -> List[Finding]:
        """Return findings ordered by severity (critical first), then by code."""
        return sorted(
            self.findings or [],
            key=lambda finding: (-SEVERITY_ORDER[finding.severity], finding.code),
        )

    def summary_counts(self) -> Dict[str, int]:
        """Return the number of findings per severity."""
        counts = {"critical": 0, "warning": 0, "info": 0}
        for finding in self.findings or []:
            counts[finding.severity] = counts.get(finding.severity, 0) + 1
        return counts


def _skipped_entries(container) -> dict:
    """Return the ``_analysis.skipped`` mapping of a stats/analysis dict."""
    if not isinstance(container, dict):
        return {}
    meta = container.get("_analysis")
    if not isinstance(meta, dict):
        return {}
    skipped = meta.get("skipped")
    if not isinstance(skipped, dict):
        return {}
    return {str(key): str(reason) for key, reason in skipped.items()}


def _normalize_meta(stats, analysis, index) -> dict:
    """Build ``analysis_meta`` from ``stats["_analysis"]`` and ``analysis["_analysis"]``.

    ``Index.get_stats()`` embeds the metadata inside the statistics dictionary
    under ``"_analysis"`` (see ``AddAnalysisMetadata`` in
    ``src/analyzer/analyzer.cpp``); ``Index.analyze(...)`` embeds its own copy
    under ``analysis["_analysis"]``.  The stats copy is the base and the
    analysis copy wins on conflict, so an analysis built without stats still
    yields a usable metadata block, and a stats call on its own still names the
    index type.  ``index_type`` falls back to the index information only when
    neither metadata block names it.
    """
    stats_meta = _mapping(stats.get("_analysis")) if isinstance(stats, dict) else {}
    analysis_meta = _mapping(analysis.get("_analysis")) if isinstance(analysis, dict) else {}

    result = dict(stats_meta)
    result.pop("skipped", None)
    for key, value in analysis_meta.items():
        if key == "skipped" or value is None:
            continue
        result[key] = value

    result["schema_version"] = result.get("schema_version", 1)
    if not result.get("index_type"):
        result["index_type"] = index.get("index_name") or ""
    if not result.get("analysis_type"):
        result["analysis_type"] = "stats"
    if not result.get("status"):
        result["status"] = "unknown"
    if not result.get("consistency"):
        result["consistency"] = "weak_snapshot"
    return result


#: Recall measurements whose skip means that no recall reference was available.
_REFERENCE_RECALL_KEYS = ("recall_query", "recall_base")


def _normalize_reference(missed_recall, meta, skipped) -> dict:
    """Build the reference block.

    The missed-recall block wins, then the ``_analysis.reference`` value the
    analyzer records (``exact``, ``approximate`` or ``none``).  Only when
    neither names the reference is it inferred from a skipped recall
    measurement; skipped metrics that do not need a reference (for example
    ``quantization_recall``) never change it.
    """
    reference = dict(_UNKNOWN_REFERENCE)
    source = None
    if isinstance(missed_recall, dict):
        source = missed_recall.get("reference")
    if isinstance(source, dict):
        reference.update({str(key): value for key, value in source.items()})
    if reference.get("type") in (None, "", "unknown"):
        recorded = meta.get("reference")
        if isinstance(recorded, str) and recorded:
            reference["type"] = recorded
    if reference.get("type") in (None, "", "unknown"):
        for key in _REFERENCE_RECALL_KEYS:
            if key in skipped:
                reference["type"] = "none"
                reference["note"] = str(skipped[key])
                break
    if reference.get("type") == "none" and not reference.get("note"):
        for key in _REFERENCE_RECALL_KEYS:
            if key in skipped:
                reference["note"] = str(skipped[key])
                break
    current = reference.get("source")
    if not isinstance(current, str) or not current:
        reference["source"] = "unknown"
    return reference


def build_report(
    *,
    stats,
    analysis=None,
    missed_recall=None,
    index=None,
    ai=None,
    thresholds=None,
) -> Report:
    """Assemble a :class:`Report` from raw VSAG dictionaries.

    Parameters mirror the data available from the Python bindings: the stats
    dict from ``Index.get_stats()``, the analysis dict from
    ``Index.analyze(...)``, the optional missed-recall block, and optional
    index information.  Each of these may also be the JSON text the C++ API
    returns; text that is not a JSON object raises ``ValueError``.
    ``thresholds`` overrides the rule thresholds: pass a
    :class:`pyvsag.analyze.rules.Thresholds` instance, or a mapping of
    ``Thresholds`` field names to values such as
    ``{"low_recall_warning": 0.95}``.  Unknown names raise ``ValueError`` and
    non-numeric or non-finite values raise ``TypeError`` / ``ValueError``.

    ``Index.get_stats()`` already carries the analysis metadata inside the stats
    dict, so the index-type-specific rules also fire when only ``stats`` is
    supplied (``analysis`` and ``index`` are then optional).
    """
    from . import rules as rules_module

    stats = _decode(stats, "stats")
    analysis = _decode(analysis, "analysis")
    missed_recall = _decode(missed_recall, "missed_recall")
    index = _decode(index, "index")

    stats_dict = _mapping(stats)
    analysis_dict = _mapping(analysis) if isinstance(analysis, dict) else None
    index_dict = _mapping(index)

    analysis_meta = _normalize_meta(stats_dict, analysis_dict, index_dict)
    # Both dictionaries may report skipped steps; the analysis copy wins because
    # it is the more recent (and usually more complete) snapshot.
    skipped = {}
    skipped.update(_skipped_entries(stats_dict))
    skipped.update(_skipped_entries(analysis_dict))
    analysis_meta["skipped"] = skipped

    report = Report(
        index=index_dict,
        stats=stats_dict,
        analysis=analysis_dict,
        analysis_meta=analysis_meta,
        reference=_normalize_reference(missed_recall, analysis_meta, skipped),
        missed_recall=_mapping(missed_recall) if isinstance(missed_recall, dict) else None,
        findings=[],
        ai=_mapping(ai) if isinstance(ai, dict) else None,
    )
    report.findings = rules_module.evaluate_rules(report, thresholds)
    return report
