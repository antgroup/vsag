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

"""Renderers for :class:`pyvsag.analyze.report.Report`.

Four output formats are supported: plain text, JSON, Markdown and a
self-contained HTML document.  The renderers only use the standard library and
never raise on a report whose optional sections are missing.

This module is free of ``cffi`` and native imports so that it can be imported
without loading ``libvsag_c``.
"""

import html
import json
import math

from .report import REPORT_VERSION, Report, missed_cause_rows

FORMATS = ("text", "json", "markdown", "html")

_SEVERITY_LABELS = {"critical": "CRITICAL", "warning": "WARNING", "info": "INFO"}
_ORDERED_SEVERITIES = ("critical", "warning", "info")

_TEXT_WIDTH = 96
_LABEL_WIDTH = 24

#: Preferred ordering of the metric rows in the text and Markdown renderers.
_METRIC_PRIORITY = (
    "total_count",
    "live_count",
    "deleted_count",
    "connect_components",
    "maximal_component_size",
    "average_degree",
    "duplicate_ratio",
    "proximity_recall_neighbor",
    "recall_base",
    "recall_query",
    "time_cost_query",
    "avg_distance_base",
    "avg_distance_query",
    "result_count",
    "quantization_bias_ratio",
    "quantization_inversion_count_rate",
    "quantization_bias_ratio_query",
    "quantization_inversion_count_rate_query",
)


# ---------------------------------------------------------------------------
# Shared helpers
# ---------------------------------------------------------------------------


def _as_mapping(value) -> dict:
    return value if isinstance(value, dict) else {}


def _number_text(value) -> str:
    """Format a scalar value for display."""
    if isinstance(value, int):
        return "%d" % value
    number = float(value)
    if number.is_integer() and abs(number) < 1e15:
        return "%d" % int(number)
    return "%.6g" % number


def _value_text(value) -> str:
    """Format any stats/analysis value compactly for display."""
    if isinstance(value, bool):
        return "true" if value else "false"
    if isinstance(value, (int, float)):
        if isinstance(value, float) and not math.isfinite(value):
            return str(value)
        return _number_text(value)
    if isinstance(value, str):
        if len(value) <= 120:
            return value
        return value[:117] + "..."
    if isinstance(value, (list, tuple)):
        return "%d entries" % len(value)
    if isinstance(value, dict):
        try:
            return _truncate(json.dumps(value, sort_keys=True), 60)
        except (TypeError, ValueError):
            return _truncate(str(value), 60)
    return _truncate(str(value), 60)


def _truncate(text, limit) -> str:
    """Return ``text`` cut to ``limit`` characters, marking a cut with ``...``."""
    if len(text) <= limit:
        return text
    return text[: limit - 3] + "..."


def _evidence_text(evidence) -> str:
    if not isinstance(evidence, dict) or not evidence:
        return ""
    return ", ".join("%s=%s" % (key, _value_text(evidence[key])) for key in sorted(evidence))


def _wrap(text, width=_TEXT_WIDTH, indent="  "):
    """Wrap ``text`` on whitespace so that every line stays within ``width``."""
    words = str(text).split()
    if not words:
        return []
    lines = []
    current = indent + words[0]
    for word in words[1:]:
        if len(current) + 1 + len(word) > width:
            lines.append(current)
            current = indent + word
        else:
            current += " " + word
    lines.append(current)
    return lines


def _hard_lines(text, width=_TEXT_WIDTH, indent="  "):
    """Split ``text`` verbatim into lines of at most ``width`` characters."""
    lines = []
    raw_lines = str(text).splitlines() or [""]
    for raw in raw_lines:
        remaining = indent + raw
        while len(remaining) > width:
            lines.append(remaining[:width])
            remaining = indent + remaining[width:]
        lines.append(remaining)
    return lines


def _summary_rows(report: Report):
    """Return the index/summary key-value rows shared by the renderers."""
    meta = _as_mapping(getattr(report, "analysis_meta", None))
    index = _as_mapping(getattr(report, "index", None))
    reference = _as_mapping(getattr(report, "reference", None))

    reference_type = reference.get("type") or "unknown"
    reference_source = reference.get("source") or "unknown"
    reference_text = "%s (%s)" % (_value_text(reference_type), _value_text(reference_source))
    if reference.get("note"):
        reference_text += " - " + _value_text(reference["note"])

    counts = report.summary_counts()
    rows = [
        ("index type", report.index_type or "unknown"),
        ("analysis type", _value_text(meta.get("analysis_type", "unknown"))),
        ("status", _value_text(meta.get("status", "unknown"))),
        ("consistency", _value_text(meta.get("consistency", "unknown"))),
        ("reference", reference_text),
        ("report version", str(REPORT_VERSION)),
    ]
    for key, label in (
        ("index_name", "index name"),
        ("dim", "dim"),
        ("data_type", "data type"),
        ("metric_type", "metric type"),
        ("num_elements", "num elements"),
        ("vsag_version", "vsag version"),
    ):
        if key in index and index[key] is not None:
            rows.append((label, _value_text(index[key])))
    if meta.get("sample_count") is not None:
        rows.append(("sample count", _value_text(meta["sample_count"])))
    if meta.get("topk") is not None:
        rows.append(("topk", _value_text(meta["topk"])))
    rows.append(
        (
            "findings",
            "%d critical, %d warning, %d info"
            % (counts.get("critical", 0), counts.get("warning", 0), counts.get("info", 0)),
        )
    )
    return rows


def _metric_rows(report: Report):
    """Return the numeric metric rows present in the stats and analysis dicts."""
    # A key may appear in both scopes with different meanings (hgraph reports the
    # base-sample and the query latency as time_cost_query), so both rows are kept.
    collected = {}
    sources = (
        (_as_mapping(getattr(report, "stats", None)), ""),
        (_as_mapping(getattr(report, "analysis", None)), " (analysis)"),
    )
    for scope, (data, suffix) in enumerate(sources):
        for key, value in data.items():
            if not isinstance(key, str) or key.startswith("_"):
                continue
            if key == "missed_recall":
                # Rendered by the dedicated "Missed recall" section instead.
                continue
            collected[(key, scope)] = (key + suffix, _value_text(value))
    order = {key: position for position, key in enumerate(_METRIC_PRIORITY)}
    keys = sorted(collected, key=lambda item: (order.get(item[0], len(order)), item))
    return [collected[key] for key in keys]


def _skipped_rows(report: Report):
    meta = _as_mapping(getattr(report, "analysis_meta", None))
    skipped = meta.get("skipped")
    if not isinstance(skipped, dict):
        return []
    return [(key, _value_text(skipped[key])) for key in sorted(skipped)]


def _missed_recall_view(report: Report) -> dict:
    """Return the data every renderer needs for the missed-recall section.

    ``state`` is ``"absent"`` when the report carries neither a block nor a
    skipped attribution step, ``"skipped"`` when the native analyzer reported
    ``_analysis.skipped.missed_recall`` (the attribution did not run), and ``"ok"``
    otherwise.  The remaining keys are only filled for ``"ok"``.
    """
    block = getattr(report, "missed_recall", None)
    if not isinstance(block, dict):
        meta = _as_mapping(getattr(report, "analysis_meta", None))
        skipped = meta.get("skipped")
        reason = skipped.get("missed_recall") if isinstance(skipped, dict) else None
        if reason is not None:
            return {"state": "skipped", "reason": _value_text(reason)}
        return {"state": "absent"}

    reference = _as_mapping(block.get("reference"))
    reference_type = reference.get("type") or "unknown"
    reference_source = reference.get("source") or "unknown"
    excluded = _as_mapping(block.get("excluded"))
    missed_total = _count_value(block.get("missed_total"))
    expected_total = _count_value(block.get("expected_total"))
    queries_analyzed = _count_value(block.get("queries_analyzed"))

    quantization = _as_mapping(block.get("quantization"))
    evaluated = quantization.get("evaluated") is True
    if evaluated:
        quantization_text = "evaluated, contributor count: %s" % _value_text(
            quantization.get("contributor_count", 0)
        )
    else:
        reason = quantization.get("reason") or "the analyzer did not record a reason"
        quantization_text = "not evaluated: %s" % _value_text(reason)

    rows = [
        (
            "reference type",
            "%s (%s)" % (_value_text(reference_type), _value_text(reference_source)),
        ),
        ("queries analyzed", "%d" % queries_analyzed),
        ("expected total", "%d" % expected_total),
        ("missed total", "%d" % missed_total),
        ("excluded (removed)", "%d" % _count_value(excluded.get("removed"))),
        ("excluded (filtered out)", "%d" % _count_value(excluded.get("filtered_out"))),
        ("quantization", quantization_text),
    ]

    caveat = ""
    if str(reference_type).strip().lower() == "approximate":
        caveat = (
            "the reference is approximate (source=%s); the causes below are relative to an "
            "approximate reference, not to exact ground truth." % _value_text(reference_source)
        )

    causes = []
    if missed_total > 0:
        causes = [
            (cause, count, "%.1f%%" % (ratio * 100.0))
            for cause, count, ratio in missed_cause_rows(block)
        ]

    samples = _as_mapping_list(block.get("samples"))
    # An approximate reference has no exact distances, so its samples carry no true_distance.
    show_true_distance = any("true_distance" in sample for sample in samples)
    header = ["Query index", "Label", "Cause"]
    if show_true_distance:
        header.append("True distance")
    header += ["Quantized distance", "Visited at hop"]
    if evaluated:
        header.append("Quantization contributor")
    sample_rows = []
    for sample in samples:
        row = [
            _value_text(sample.get("query_index")),
            _value_text(sample.get("label")),
            _value_text(sample.get("cause")),
        ]
        if show_true_distance:
            row.append(_value_text(sample.get("true_distance")))
        row += [
            _value_text(sample.get("quantized_distance")),
            _value_text(sample.get("visited_at_hop")),
        ]
        if evaluated:
            row.append("yes" if sample.get("quantization_contributor") is True else "no")
        sample_rows.append(row)

    return {
        "state": "ok",
        "reason": "",
        "rows": rows,
        "caveat": caveat,
        "causes": causes,
        "missed_total": missed_total,
        "expected_total": expected_total,
        "quantization_evaluated": evaluated,
        "samples": {
            "header": header,
            "rows": sample_rows,
            "true_distance": show_true_distance,
        },
    }


def _count_value(value) -> int:
    """Return ``value`` as a non-negative count, or ``0`` when it is not a number."""
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        return 0
    number = float(value)
    if not math.isfinite(number):
        return 0
    return max(int(number), 0)


def _as_mapping_list(value):
    """Return the mapping entries of ``value`` (an empty list for anything else)."""
    if not isinstance(value, (list, tuple)):
        return []
    return [item for item in value if isinstance(item, dict)]


#: Compact column widths of the plain-text sample table; the names are spelled
#: out in the Markdown/HTML tables instead so that the text stays 96 columns wide.
_TEXT_SAMPLE_WIDTHS = (5, 5, 23, 13, 14, 4, 8)
#: The widths without the true_distance column, for samples of an approximate reference.
_TEXT_SAMPLE_WIDTHS_NO_TRUE = _TEXT_SAMPLE_WIDTHS[:3] + _TEXT_SAMPLE_WIDTHS[4:]


def _text_sample_line(cells, widths=_TEXT_SAMPLE_WIDTHS):
    """Format one row of the plain-text sample table."""
    padded = "  ".join("%-*s" % (width, cell) for width, cell in zip(widths, cells))
    return "  " + padded.rstrip()


def _text_missed_recall_lines(report: Report):
    """Return the plain-text ``Missed recall`` section, or ``[]`` when absent."""
    view = _missed_recall_view(report)
    if view["state"] == "absent":
        return []
    title = "Missed recall"
    lines = [title, "-" * len(title)]
    if view["state"] == "skipped":
        lines.extend(_wrap("not evaluated: %s" % view["reason"]))
        return lines

    lines.extend(_text_kv_rows(view["rows"]))
    if view["caveat"]:
        lines.append("")
        lines.extend(_wrap("warning: %s" % view["caveat"]))
    if view["missed_total"] == 0:
        lines.append("")
        lines.extend(
            _wrap("no misses: the search returned every expected reference neighbor.")
        )
        return lines

    lines.append("")
    lines.append("causes (share of %d misses)" % view["missed_total"])
    for cause, count, share in view["causes"]:
        lines.append("  %-23s %6d  %s" % (cause, count, share))

    sample_rows = view["samples"]["rows"]
    if sample_rows:
        lines.append("")
        header = ["query", "label", "cause"]
        if view["samples"]["true_distance"]:
            header.append("true_distance")
        header += ["quant_dist", "hop"]
        if view["quantization_evaluated"]:
            header.append("qcontrib")
            lines.append("samples (qcontrib: quantization_contributor)")
        else:
            lines.append("samples")
        widths = (
            _TEXT_SAMPLE_WIDTHS if view["samples"]["true_distance"] else _TEXT_SAMPLE_WIDTHS_NO_TRUE
        )
        lines.append(_text_sample_line(header, widths))
        for row in sample_rows:
            lines.append(_text_sample_line(row, widths))
    return lines


def _markdown_missed_recall_lines(report: Report):
    """Return the Markdown ``Missed recall`` section, or ``[]`` when absent."""
    view = _missed_recall_view(report)
    if view["state"] == "absent":
        return []
    lines = ["## Missed recall", ""]
    if view["state"] == "skipped":
        lines.append("not evaluated: %s" % _cell(view["reason"]))
        lines.append("")
        return lines

    lines.extend(_markdown_table(("Field", "Value"), view["rows"]))
    lines.append("")
    if view["caveat"]:
        lines.append("**Warning:** %s" % view["caveat"])
        lines.append("")
    if view["missed_total"] == 0:
        lines.append("No misses: the search returned every expected reference neighbor.")
        lines.append("")
        return lines

    lines.extend(["### Causes", ""])
    lines.extend(
        _markdown_table(
            ("Cause", "Count", "Share"),
            [(cause, str(count), share) for cause, count, share in view["causes"]],
        )
    )
    lines.append("")
    if view["samples"]["rows"]:
        lines.extend(["### Samples", ""])
        lines.extend(_markdown_table(view["samples"]["header"], view["samples"]["rows"]))
        lines.append("")
    return lines


def _html_missed_recall_lines(report: Report):
    """Return the HTML ``Missed recall`` section, or ``[]`` when absent."""
    view = _missed_recall_view(report)
    if view["state"] == "absent":
        return []
    lines = ["<section>", "<h2>Missed recall</h2>"]
    if view["state"] == "skipped":
        lines.append('<p class="muted">not evaluated: %s</p>' % _esc(view["reason"]))
        lines.append("</section>")
        return lines

    lines.extend(_html_table(("Field", "Value"), view["rows"]))
    if view["caveat"]:
        lines.append("<p><strong>Warning:</strong> %s</p>" % _esc(view["caveat"]))
    if view["missed_total"] == 0:
        lines.append(
            '<p class="muted">No misses: the search returned every expected reference '
            "neighbor.</p>"
        )
        lines.append("</section>")
        return lines

    lines.append("<h3>Causes</h3>")
    lines.extend(
        _html_table(
            ("Cause", "Count", "Share"),
            [(cause, str(count), share) for cause, count, share in view["causes"]],
        )
    )
    if view["samples"]["rows"]:
        lines.append("<h3>Samples</h3>")
        lines.extend(_html_table(view["samples"]["header"], view["samples"]["rows"]))
    lines.append("</section>")
    return lines


def _ai_text(report: Report):
    try:
        return json.dumps(report.ai, indent=2, sort_keys=True, default=str)
    except (TypeError, ValueError):
        return str(report.ai)


# ---------------------------------------------------------------------------
# Public dispatch
# ---------------------------------------------------------------------------


def render_report(report: Report, fmt: str = "text") -> str:
    """Render ``report`` in ``fmt``, one of :data:`FORMATS`."""
    normalized = fmt.strip().lower() if isinstance(fmt, str) else ""
    renderers = {
        "text": render_text,
        "json": render_json,
        "markdown": render_markdown,
        "html": render_html,
    }
    renderer = renderers.get(normalized)
    if renderer is None:
        raise ValueError(
            "unsupported format: %s (supported: %s)" % (fmt, ", ".join(FORMATS))
        )
    return renderer(report)


# ---------------------------------------------------------------------------
# JSON
# ---------------------------------------------------------------------------


def render_json(report: Report) -> str:
    return json.dumps(report.to_dict(), indent=2, sort_keys=False) + "\n"


# ---------------------------------------------------------------------------
# Plain text
# ---------------------------------------------------------------------------


def _text_kv_rows(rows):
    """Return the ``label : value`` lines of a key-value block."""
    lines = []
    for label, value in rows:
        text = "%-*s : %s" % (_LABEL_WIDTH, label, value)
        if len(text) <= _TEXT_WIDTH:
            lines.append(text)
        else:
            lines.append("%-*s :" % (_LABEL_WIDTH, label))
            lines.extend(_wrap(value, indent=" " * (_LABEL_WIDTH + 3)))
    return lines


def _text_kv_section(title, rows):
    lines = [title, "-" * len(title)]
    lines.extend(_text_kv_rows(rows))
    return lines


def render_text(report: Report) -> str:
    title = "VSAG index diagnosis report"
    lines = [title, "=" * len(title), ""]
    lines.extend(_text_kv_section("Index and summary", _summary_rows(report)))
    lines.append("")

    lines.extend(["Findings", "--------"])
    findings = report.sorted_findings()
    if not findings:
        lines.append("No findings. The index looks healthy.")
    for severity in _ORDERED_SEVERITIES:
        group = [finding for finding in findings if finding.severity == severity]
        if not group:
            continue
        lines.append("")
        lines.append("%s (%d)" % (_SEVERITY_LABELS[severity], len(group)))
        for finding in group:
            lines.extend(
                _wrap(
                    "[%s] %s: %s" % (_SEVERITY_LABELS[severity], finding.code, finding.title)
                )
            )
            lines.extend(_wrap("detail: %s" % finding.detail, indent="      "))
            if finding.recommendation:
                lines.extend(_wrap("recommendation: %s" % finding.recommendation, indent="      "))
            evidence = _evidence_text(finding.evidence)
            if evidence:
                lines.extend(_wrap("evidence: %s" % evidence, indent="      "))
    lines.append("")

    metric_rows = _metric_rows(report)
    lines.extend(_text_kv_section("Metrics", metric_rows or [("(none)", "no metrics available")]))
    lines.append("")

    skipped_rows = _skipped_rows(report)
    if skipped_rows:
        lines.extend(_text_kv_section("Not evaluated", skipped_rows))
        lines.append("")

    missed_lines = _text_missed_recall_lines(report)
    if missed_lines:
        lines.extend(missed_lines)
        lines.append("")

    if getattr(report, "ai", None) is not None:
        heading = "AI analysis (generated by a model; verify independently)"
        lines.extend([heading, "-" * len(heading), ""])
        lines.extend(_hard_lines(_ai_text(report)))
        lines.append("")

    text = "\n".join(lines).rstrip() + "\n"
    # Guarantee the plain-text renderer only ever emits ASCII.
    return text.encode("ascii", "backslashreplace").decode("ascii")


# ---------------------------------------------------------------------------
# Markdown
# ---------------------------------------------------------------------------


def _cell(value) -> str:
    text = " ".join(str(value).split())
    return text.replace("|", "\\|")


def _markdown_table(header, rows):
    lines = ["| " + " | ".join(_cell(cell) for cell in header) + " |"]
    lines.append("| " + " | ".join("---" for _ in header) + " |")
    for row in rows:
        lines.append("| " + " | ".join(_cell(cell) for cell in row) + " |")
    return lines


def render_markdown(report: Report) -> str:
    lines = ["# VSAG index diagnosis report", ""]
    lines.extend(["## Summary", ""])
    lines.extend(_markdown_table(("Field", "Value"), _summary_rows(report)))
    lines.append("")

    lines.extend(["## Findings", ""])
    findings = report.sorted_findings()
    if not findings:
        lines.append("No findings. The index looks healthy.")
    else:
        rows = []
        for finding in findings:
            rows.append(
                (
                    "**%s**" % _SEVERITY_LABELS[finding.severity],
                    "`%s`" % finding.code,
                    "%s - %s" % (finding.title, finding.detail),
                    finding.recommendation or "",
                )
            )
        lines.extend(_markdown_table(("Severity", "Code", "Finding", "Recommendation"), rows))
    lines.append("")

    lines.extend(["## Metrics", ""])
    metric_rows = _metric_rows(report)
    if metric_rows:
        lines.extend(_markdown_table(("Metric", "Value"), metric_rows))
    else:
        lines.append("No metrics available.")
    lines.append("")

    skipped_rows = _skipped_rows(report)
    if skipped_rows:
        lines.extend(["## Not evaluated", ""])
        for key, value in skipped_rows:
            lines.append("- `%s`: %s" % (_cell(key), _cell(value)))
        lines.append("")

    lines.extend(_markdown_missed_recall_lines(report))

    if getattr(report, "ai", None) is not None:
        lines.extend(["## AI analysis", ""])
        lines.append(
            "_The following section was generated by a model; verify it independently._"
        )
        lines.append("")
        lines.append("```json")
        lines.append(_ai_text(report))
        lines.append("```")
        lines.append("")

    return "\n".join(lines).rstrip() + "\n"


# ---------------------------------------------------------------------------
# HTML
# ---------------------------------------------------------------------------

_HTML_STYLE = """
body { margin: 0; padding: 24px; background: #f6f7f9; color: #1f2328;
       font-family: -apple-system, "Segoe UI", Roboto, Arial, sans-serif;
       font-size: 14px; line-height: 1.5; }
main { max-width: 960px; margin: 0 auto; background: #ffffff; padding: 24px 32px;
       border: 1px solid #d0d7de; border-radius: 6px; }
h1 { font-size: 22px; margin: 0 0 16px 0; }
h2 { font-size: 17px; margin: 24px 0 8px 0; border-bottom: 1px solid #d0d7de;
     padding-bottom: 4px; }
table { border-collapse: collapse; width: 100%; margin: 8px 0; }
th, td { text-align: left; vertical-align: top; padding: 6px 8px;
         border: 1px solid #d0d7de; }
th { background: #f6f8fa; font-weight: 600; }
code { font-family: ui-monospace, SFMono-Regular, Menlo, Consolas, monospace;
       font-size: 12px; }
.finding { border-left: 4px solid #d0d7de; padding: 8px 12px; margin: 8px 0; }
.finding p { margin: 4px 0; }
.severity { font-weight: 700; margin-right: 8px; }
.severity-critical { border-left-color: #cf222e; }
.severity-warning { border-left-color: #bf8700; }
.severity-info { border-left-color: #0969da; }
.severity-critical .severity { color: #cf222e; }
.severity-warning .severity { color: #bf8700; }
.severity-info .severity { color: #0969da; }
.muted { color: #57606a; }
pre { background: #f6f8fa; border: 1px solid #d0d7de; padding: 12px;
      overflow-x: auto; font-size: 12px; }
""".strip()


def _esc(value) -> str:
    return html.escape(str(value), quote=True)


def _html_table(header, rows):
    lines = ["<table>"]
    lines.append("<thead><tr>%s</tr></thead>" % "".join("<th>%s</th>" % _esc(c) for c in header))
    lines.append("<tbody>")
    for row in rows:
        lines.append("<tr>%s</tr>" % "".join("<td>%s</td>" % _esc(c) for c in row))
    lines.append("</tbody>")
    lines.append("</table>")
    return lines


def render_html(report: Report) -> str:
    lines = [
        "<!DOCTYPE html>",
        '<html lang="en">',
        "<head>",
        '<meta charset="utf-8">',
        "<title>VSAG index diagnosis report</title>",
        "<style>",
        _HTML_STYLE,
        "</style>",
        "</head>",
        "<body>",
        "<main>",
        "<h1>VSAG index diagnosis report</h1>",
        "<section>",
        "<h2>Index and summary</h2>",
    ]
    lines.extend(_html_table(("Field", "Value"), _summary_rows(report)))
    lines.append("</section>")

    lines.append("<section>")
    lines.append("<h2>Findings</h2>")
    findings = report.sorted_findings()
    if not findings:
        lines.append('<p class="muted">No findings. The index looks healthy.</p>')
    for finding in findings:
        severity = finding.severity
        lines.append('<div class="finding severity-%s">' % html.escape(severity, quote=True))
        lines.append(
            '<h3><span class="severity">%s</span><code>%s</code> %s</h3>'
            % (
                _esc(_SEVERITY_LABELS.get(severity, severity)),
                _esc(finding.code),
                _esc(finding.title),
            )
        )
        lines.append("<p><strong>Detail:</strong> %s</p>" % _esc(finding.detail))
        if finding.recommendation:
            lines.append(
                "<p><strong>Recommendation:</strong> %s</p>" % _esc(finding.recommendation)
            )
        evidence = _evidence_text(finding.evidence)
        if evidence:
            lines.append('<p class="muted"><strong>Evidence:</strong> %s</p>' % _esc(evidence))
        lines.append("</div>")
    lines.append("</section>")

    lines.append("<section>")
    lines.append("<h2>Metrics</h2>")
    metric_rows = _metric_rows(report)
    if metric_rows:
        lines.extend(_html_table(("Metric", "Value"), metric_rows))
    else:
        lines.append('<p class="muted">No metrics available.</p>')
    lines.append("</section>")

    skipped_rows = _skipped_rows(report)
    if skipped_rows:
        lines.append("<section>")
        lines.append("<h2>Not evaluated</h2>")
        lines.extend(_html_table(("Item", "Status"), skipped_rows))
        lines.append("</section>")

    lines.extend(_html_missed_recall_lines(report))

    if getattr(report, "ai", None) is not None:
        lines.append("<section>")
        lines.append("<h2>AI analysis</h2>")
        lines.append(
            '<p class="muted">Generated by a model; verify these statements independently.</p>'
        )
        lines.append("<pre>%s</pre>" % html.escape(_ai_text(report), quote=True))
        lines.append("</section>")

    lines.extend(["</main>", "</body>", "</html>"])
    return "\n".join(lines) + "\n"
