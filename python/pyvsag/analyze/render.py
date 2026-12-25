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
import unicodedata

from .i18n import label, normalize_lang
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


def _report_lang(report) -> str:
    """Return the normalised language the report was built with."""
    return normalize_lang(getattr(report, "lang", "en"))


def _char_width(ch) -> int:
    """Return the display width of one character (CJK wide characters count as 2)."""
    return 2 if unicodedata.east_asian_width(ch) in ("W", "F") else 1


def _display_width(text) -> int:
    """Return the terminal display width of ``text``.

    For pure-ASCII text the display width equals ``len(text)``.
    """
    return sum(_char_width(ch) for ch in str(text))


def _pad(text, width) -> str:
    """Left-align ``text`` in a column of ``width`` display cells."""
    gap = width - _display_width(text)
    return text if gap <= 0 else text + " " * gap


def _split_display(text, limit):
    """Split ``text`` into ``(head, tail)``; ``head`` fits in ``limit`` display cells."""
    if limit < 1:
        limit = 1
    width = 0
    for position, ch in enumerate(text):
        step = _char_width(ch)
        if width + step > limit and position > 0:
            return text[:position], text[position:]
        width += step
    return text, ""


def _split_to_width(text, limit):
    """Split ``text`` into chunks of at most ``limit`` display cells each."""
    chunks = []
    remaining = text
    while remaining:
        head, remaining = _split_display(remaining, limit)
        chunks.append(head)
    return chunks


def _cjk_segments(word):
    """Split ``word`` into wide characters and runs of narrow characters.

    Lines may break between any two segments, so identifiers such as
    ``ef_search`` inside Chinese prose are never cut.
    """
    segments = []
    run = ""
    for ch in word:
        if _char_width(ch) == 2:
            if run:
                segments.append(run)
                run = ""
            segments.append(ch)
        else:
            run += ch
    if run:
        segments.append(run)
    return segments


def _number_text(value) -> str:
    """Format a scalar value for display."""
    if isinstance(value, int):
        return "%d" % value
    number = float(value)
    if number.is_integer() and abs(number) < 1e15:
        return "%d" % int(number)
    return "%.6g" % number


def _value_text(value, lang="en") -> str:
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
        return label("%d entries", lang) % len(value)
    if isinstance(value, dict):
        try:
            return _truncate(json.dumps(value, sort_keys=True, ensure_ascii=(lang == "en")), 60)
        except (TypeError, ValueError):
            return _truncate(str(value), 60)
    return _truncate(str(value), 60)


def _truncate(text, limit) -> str:
    """Return ``text`` cut to ``limit`` characters, marking a cut with ``...``."""
    if len(text) <= limit:
        return text
    return text[: limit - 3] + "..."


def _evidence_text(evidence, lang="en") -> str:
    if not isinstance(evidence, dict) or not evidence:
        return ""
    return ", ".join(
        "%s=%s" % (key, _value_text(evidence[key], lang)) for key in sorted(evidence)
    )


def _wrap(text, width=_TEXT_WIDTH, indent="  "):
    """Wrap ``text`` on whitespace so that every line stays within ``width``.

    Widths are display widths: CJK wide characters count as two columns.  A
    non-ASCII word that is wider than a line on its own is broken by display
    width; pure-ASCII input wraps exactly as whitespace-separated words.
    """
    words = str(text).split()
    if not words:
        return []
    avail = max(width - _display_width(indent), 1)
    pieces = []
    for word in words:
        if word.isascii() or not any(_char_width(ch) == 2 for ch in word):
            if word.isascii() or _display_width(word) <= avail:
                pieces.append((word, False))
                continue
            chunks = _split_to_width(word, avail)
        else:
            chunks = []
            for segment in _cjk_segments(word):
                chunks.extend(_split_to_width(segment, avail))
        pieces.append((chunks[0], False))
        pieces.extend((chunk, True) for chunk in chunks[1:])
    lines = []
    current = indent + pieces[0][0]
    current_width = _display_width(current)
    for piece, glue in pieces[1:]:
        piece_width = _display_width(piece)
        if glue:
            if current_width + piece_width <= width:
                current += piece
                current_width += piece_width
            else:
                lines.append(current)
                current = indent + piece
                current_width = _display_width(current)
        elif current_width + 1 + piece_width <= width:
            current += " " + piece
            current_width += 1 + piece_width
        else:
            lines.append(current)
            current = indent + piece
            current_width = _display_width(current)
    lines.append(current)
    return lines


def _hard_lines(text, width=_TEXT_WIDTH, indent="  "):
    """Split ``text`` verbatim into lines of at most ``width`` display cells."""
    lines = []
    raw_lines = str(text).splitlines() or [""]
    for raw in raw_lines:
        remaining = indent + raw
        while _display_width(remaining) > width:
            head, tail = _split_display(remaining, width)
            lines.append(head)
            remaining = indent + tail
        lines.append(remaining)
    return lines


def _summary_rows(report: Report, lang="en"):
    """Return the index/summary key-value rows shared by the renderers."""
    meta = _as_mapping(getattr(report, "analysis_meta", None))
    index = _as_mapping(getattr(report, "index", None))
    reference = _as_mapping(getattr(report, "reference", None))

    reference_type = reference.get("type") or "unknown"
    reference_source = reference.get("source") or "unknown"
    reference_text = "%s (%s)" % (
        _value_text(reference_type, lang),
        _value_text(reference_source, lang),
    )
    if reference.get("note"):
        reference_text += " - " + _value_text(reference["note"], lang)

    counts = report.summary_counts()
    rows = [
        (label("index type", lang), report.index_type or "unknown"),
        (label("analysis type", lang), _value_text(meta.get("analysis_type", "unknown"), lang)),
        (label("status", lang), _value_text(meta.get("status", "unknown"), lang)),
        (label("consistency", lang), _value_text(meta.get("consistency", "unknown"), lang)),
        (label("reference", lang), reference_text),
        (label("report version", lang), str(REPORT_VERSION)),
    ]
    if meta.get("dataset") is not None:
        rows.append((label("dataset", lang), _value_text(meta["dataset"], lang)))
    for key, row_label in (
        ("index_name", "index name"),
        ("dim", "dim"),
        ("data_type", "data type"),
        ("metric_type", "metric type"),
        ("num_elements", "num elements"),
        ("vsag_version", "vsag version"),
    ):
        if key in index and index[key] is not None:
            rows.append((label(row_label, lang), _value_text(index[key], lang)))
    if meta.get("sample_count") is not None:
        rows.append((label("sample count", lang), _value_text(meta["sample_count"], lang)))
    if meta.get("topk") is not None:
        rows.append(("topk", _value_text(meta["topk"], lang)))
    if meta.get("query_source") == "base_sample":
        sample = _as_mapping(meta.get("query_sample"))
        rows.append(
            (
                label("queries", lang),
                label("%d sampled from the base (seed %d)", lang)
                % (sample.get("count", 0), sample.get("seed", 0)),
            )
        )
    if meta.get("groundtruth_cache") in ("hit", "miss"):
        rows.append((label("ground truth cache", lang), str(meta["groundtruth_cache"])))
    rows.append(
        (
            label("findings", lang),
            label("%d critical, %d warning, %d info", lang)
            % (counts.get("critical", 0), counts.get("warning", 0), counts.get("info", 0)),
        )
    )
    return rows


def _metric_rows(report: Report, lang="en"):
    """Return the numeric metric rows present in the stats and analysis dicts."""
    # A key may appear in both scopes with different meanings (hgraph reports the
    # base-sample and the query latency as time_cost_query), so both rows are kept.
    collected = {}
    sources = (
        (_as_mapping(getattr(report, "stats", None)), ""),
        (_as_mapping(getattr(report, "analysis", None)), label(" (analysis)", lang)),
    )
    for scope, (data, suffix) in enumerate(sources):
        for key, value in data.items():
            if not isinstance(key, str) or key.startswith("_"):
                continue
            if key == "missed_recall":
                # Rendered by the dedicated "Missed recall" section instead.
                continue
            collected[(key, scope)] = (key + suffix, _value_text(value, lang))
    order = {key: position for position, key in enumerate(_METRIC_PRIORITY)}
    keys = sorted(collected, key=lambda item: (order.get(item[0], len(order)), item))
    return [collected[key] for key in keys]


def _skipped_rows(report: Report, lang="en"):
    meta = _as_mapping(getattr(report, "analysis_meta", None))
    skipped = meta.get("skipped")
    if not isinstance(skipped, dict):
        return []
    return [(key, _value_text(skipped[key], lang)) for key in sorted(skipped)]


def _missed_recall_view(report: Report, lang="en") -> dict:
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
            return {"state": "skipped", "reason": _value_text(reason, lang)}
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
        quantization_text = label("evaluated, contributor count: %s", lang) % _value_text(
            quantization.get("contributor_count", 0), lang
        )
    else:
        reason = quantization.get("reason") or label("the analyzer did not record a reason", lang)
        quantization_text = label("not evaluated: %s", lang) % _value_text(reason, lang)

    rows = [
        (
            label("reference type", lang),
            "%s (%s)"
            % (_value_text(reference_type, lang), _value_text(reference_source, lang)),
        ),
        (label("queries analyzed", lang), "%d" % queries_analyzed),
        (label("expected total", lang), "%d" % expected_total),
        (label("missed total", lang), "%d" % missed_total),
        (label("excluded (removed)", lang), "%d" % _count_value(excluded.get("removed"))),
        (
            label("excluded (filtered out)", lang),
            "%d" % _count_value(excluded.get("filtered_out")),
        ),
        (label("quantization", lang), quantization_text),
    ]

    caveat = ""
    if str(reference_type).strip().lower() == "approximate":
        caveat = label(
            "the reference is approximate (source=%s); the causes below are relative to an "
            "approximate reference, not to exact ground truth.",
            lang,
        ) % _value_text(reference_source, lang)

    causes = []
    if missed_total > 0:
        causes = [
            (cause, count, "%.1f%%" % (ratio * 100.0))
            for cause, count, ratio in missed_cause_rows(block)
        ]

    samples = _as_mapping_list(block.get("samples"))
    # An approximate reference has no exact distances, so its samples carry no true_distance.
    show_true_distance = any("true_distance" in sample for sample in samples)
    header = [label("Query index", lang), label("Label", lang), label("Cause", lang)]
    if show_true_distance:
        header.append(label("True distance", lang))
    header += [label("Quantized distance", lang), label("Visited at hop", lang)]
    if evaluated:
        header.append(label("Quantization contributor", lang))
    sample_rows = []
    for sample in samples:
        row = [
            _value_text(sample.get("query_index"), lang),
            _value_text(sample.get("label"), lang),
            _value_text(sample.get("cause"), lang),
        ]
        if show_true_distance:
            row.append(_value_text(sample.get("true_distance"), lang))
        row += [
            _value_text(sample.get("quantized_distance"), lang),
            _value_text(sample.get("visited_at_hop"), lang),
        ]
        if evaluated:
            contributor = sample.get("quantization_contributor") is True
            row.append(label("yes", lang) if contributor else label("no", lang))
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
    padded = "  ".join(_pad(cell, width) for width, cell in zip(widths, cells))
    return "  " + padded.rstrip()


def _text_missed_recall_lines(report: Report, lang="en"):
    """Return the plain-text ``Missed recall`` section, or ``[]`` when absent."""
    view = _missed_recall_view(report, lang)
    if view["state"] == "absent":
        return []
    title = label("Missed recall", lang)
    lines = [title, "-" * _display_width(title)]
    if view["state"] == "skipped":
        lines.extend(_wrap(label("not evaluated: %s", lang) % view["reason"]))
        return lines

    lines.extend(_text_kv_rows(view["rows"]))
    if view["caveat"]:
        lines.append("")
        lines.extend(_wrap(label("warning: %s", lang) % view["caveat"]))
    if view["missed_total"] == 0:
        lines.append("")
        lines.extend(
            _wrap(
                label(
                    "no misses: the search returned every expected reference neighbor.", lang
                )
            )
        )
        return lines

    lines.append("")
    lines.append(label("causes (share of %d misses)", lang) % view["missed_total"])
    for cause, count, share in view["causes"]:
        lines.append("  %s %6d  %s" % (_pad(cause, 23), count, share))

    sample_rows = view["samples"]["rows"]
    if sample_rows:
        lines.append("")
        header = [label("query", lang), label("label", lang), label("cause", lang)]
        if view["samples"]["true_distance"]:
            header.append(label("true_distance", lang))
        header += [label("quant_dist", lang), label("hop", lang)]
        if view["quantization_evaluated"]:
            header.append(label("qcontrib", lang))
            lines.append(label("samples (qcontrib: quantization_contributor)", lang))
        else:
            lines.append(label("samples", lang))
        widths = (
            _TEXT_SAMPLE_WIDTHS if view["samples"]["true_distance"] else _TEXT_SAMPLE_WIDTHS_NO_TRUE
        )
        lines.append(_text_sample_line(header, widths))
        for row in sample_rows:
            lines.append(_text_sample_line(row, widths))
    return lines


def _markdown_missed_recall_lines(report: Report, lang="en"):
    """Return the Markdown ``Missed recall`` section, or ``[]`` when absent."""
    view = _missed_recall_view(report, lang)
    if view["state"] == "absent":
        return []
    lines = ["## " + label("Missed recall", lang), ""]
    if view["state"] == "skipped":
        lines.append(label("not evaluated: %s", lang) % _cell(view["reason"]))
        lines.append("")
        return lines

    lines.extend(_markdown_table((label("Field", lang), label("Value", lang)), view["rows"]))
    lines.append("")
    if view["caveat"]:
        lines.append("**%s** %s" % (label("Warning:", lang), view["caveat"]))
        lines.append("")
    if view["missed_total"] == 0:
        lines.append(
            label("No misses: the search returned every expected reference neighbor.", lang)
        )
        lines.append("")
        return lines

    lines.extend(["### " + label("Causes", lang), ""])
    lines.extend(
        _markdown_table(
            (label("Cause", lang), label("Count", lang), label("Share", lang)),
            [(cause, str(count), share) for cause, count, share in view["causes"]],
        )
    )
    lines.append("")
    if view["samples"]["rows"]:
        lines.extend(["### " + label("Samples", lang), ""])
        lines.extend(_markdown_table(view["samples"]["header"], view["samples"]["rows"]))
        lines.append("")
    return lines


def _html_missed_recall_lines(report: Report, lang="en"):
    """Return the HTML ``Missed recall`` section, or ``[]`` when absent."""
    view = _missed_recall_view(report, lang)
    if view["state"] == "absent":
        return []
    lines = ["<section>", "<h2>%s</h2>" % _esc(label("Missed recall", lang))]
    if view["state"] == "skipped":
        lines.append(
            '<p class="muted">%s</p>' % _esc(label("not evaluated: %s", lang) % view["reason"])
        )
        lines.append("</section>")
        return lines

    lines.extend(
        _html_table((label("Field", lang), label("Value", lang)), view["rows"])
    )
    if view["caveat"]:
        lines.append(
            "<p><strong>%s</strong> %s</p>"
            % (_esc(label("Warning:", lang)), _esc(view["caveat"]))
        )
    if view["missed_total"] == 0:
        lines.append(
            '<p class="muted">%s</p>'
            % _esc(label("No misses: the search returned every expected reference neighbor.", lang))
        )
        lines.append("</section>")
        return lines

    lines.append("<h3>%s</h3>" % _esc(label("Causes", lang)))
    lines.extend(
        _html_table(
            (label("Cause", lang), label("Count", lang), label("Share", lang)),
            [(cause, str(count), share) for cause, count, share in view["causes"]],
        )
    )
    if view["samples"]["rows"]:
        lines.append("<h3>%s</h3>" % _esc(label("Samples", lang)))
        lines.extend(_html_table(view["samples"]["header"], view["samples"]["rows"]))
    lines.append("</section>")
    return lines


def _ai_shape(report: Report):
    """Return ``("ok", model, content)`` or ``("error", "", error)``, else ``None``."""
    ai = getattr(report, "ai", None)
    if not isinstance(ai, dict):
        return None
    status = ai.get("status")
    if status == "ok" and isinstance(ai.get("content"), str):
        model = ai.get("model")
        return ("ok", model if isinstance(model, str) else "", ai["content"])
    if status == "error":
        error = ai.get("error")
        return ("error", "", error if isinstance(error, str) else str(error))
    return None


def _ai_legacy_json(report: Report, lang="en"):
    try:
        return json.dumps(
            report.ai, indent=2, sort_keys=True, default=str, ensure_ascii=(lang == "en")
        )
    except (TypeError, ValueError):
        return str(report.ai)


def _strip_terminal_controls(text) -> str:
    """Drop C0 (including ESC), DEL and C1 control characters except newline and tab."""
    return "".join(
        ch for ch in str(text) if ch in "\n\t" or (0x20 <= ord(ch) < 0x7F or ord(ch) > 0x9F)
    )


def _markdown_inline(text) -> str:
    """Strip control characters and escape raw HTML in untrusted Markdown text."""
    return _strip_terminal_controls(text).replace("&", "&amp;").replace("<", "&lt;")


def _markdown_ai_paragraphs(content) -> list:
    """Escape raw HTML in ``content`` and return plain paragraphs."""
    escaped = _markdown_inline(content)
    paragraphs = []
    current = []
    for line in escaped.replace("\r\n", "\n").replace("\r", "\n").split("\n"):
        if line.strip() == "":
            if current:
                paragraphs.append("\n".join(current))
                current = []
        else:
            current.append(line)
    if current:
        paragraphs.append("\n".join(current))
    return paragraphs


def _ai_text(report: Report, lang="en"):
    shaped = _ai_shape(report)
    if shaped is None:
        return _ai_legacy_json(report, lang)
    kind, model, text = shaped
    if kind == "error":
        return "%s: %s" % (label("AI analysis failed", lang), _strip_terminal_controls(text))
    return "%s: %s\n%s" % (
        label("Model", lang),
        _strip_terminal_controls(model),
        _strip_terminal_controls(text),
    )


# ---------------------------------------------------------------------------
# Public dispatch
# ---------------------------------------------------------------------------


def render_report(report: Report, fmt: str = "text", lang=None) -> str:
    """Render ``report`` in ``fmt``, one of :data:`FORMATS`.

    The report language is fixed when the report is built (see
    ``build_report(..., lang=...)``).  ``lang`` optionally restates it for
    callers that want to be sure; asking for a language other than the one the
    report was built with raises :class:`ValueError`, because the finding texts
    are produced at build time.
    """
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
    report_lang = _report_lang(report)
    if lang is not None:
        requested = normalize_lang(lang)
        if requested != report_lang:
            raise ValueError(
                "report was built with lang=%r; rebuild it with build_report(..., lang=%r) "
                "to render it in that language" % (report_lang, requested)
            )
    return renderer(report)


# ---------------------------------------------------------------------------
# JSON
# ---------------------------------------------------------------------------


def render_json(report: Report) -> str:
    lang = _report_lang(report)
    return (
        json.dumps(report.to_dict(), indent=2, sort_keys=False, ensure_ascii=(lang == "en"))
        + "\n"
    )


# ---------------------------------------------------------------------------
# Plain text
# ---------------------------------------------------------------------------


def _text_kv_rows(rows):
    """Return the ``label : value`` lines of a key-value block."""
    lines = []
    for row_label, value in rows:
        text = "%s : %s" % (_pad(row_label, _LABEL_WIDTH), value)
        if _display_width(text) <= _TEXT_WIDTH:
            lines.append(text)
        else:
            lines.append("%s :" % _pad(row_label, _LABEL_WIDTH))
            lines.extend(_wrap(value, indent=" " * (_LABEL_WIDTH + 3)))
    return lines


def _text_kv_section(title, rows):
    lines = [title, "-" * _display_width(title)]
    lines.extend(_text_kv_rows(rows))
    return lines


def render_text(report: Report) -> str:
    lang = _report_lang(report)
    title = label("VSAG index diagnosis report", lang)
    lines = [title, "=" * _display_width(title), ""]
    lines.extend(_text_kv_section(label("Index and summary", lang), _summary_rows(report, lang)))
    lines.append("")

    findings_heading = label("Findings", lang)
    lines.extend([findings_heading, "-" * _display_width(findings_heading)])
    findings = report.sorted_findings()
    if not findings:
        lines.append(label("No findings. The index looks healthy.", lang))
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
            lines.extend(
                _wrap(label("detail: %s", lang) % finding.detail, indent="      ")
            )
            if finding.recommendation:
                lines.extend(
                    _wrap(
                        label("recommendation: %s", lang) % finding.recommendation,
                        indent="      ",
                    )
                )
            evidence = _evidence_text(finding.evidence, lang)
            if evidence:
                lines.extend(_wrap(label("evidence: %s", lang) % evidence, indent="      "))
    lines.append("")

    metric_rows = _metric_rows(report, lang)
    lines.extend(
        _text_kv_section(
            label("Metrics", lang),
            metric_rows or [(label("(none)", lang), label("no metrics available", lang))],
        )
    )
    lines.append("")

    skipped_rows = _skipped_rows(report, lang)
    if skipped_rows:
        lines.extend(_text_kv_section(label("Not evaluated", lang), skipped_rows))
        lines.append("")

    missed_lines = _text_missed_recall_lines(report, lang)
    if missed_lines:
        lines.extend(missed_lines)
        lines.append("")

    if getattr(report, "ai", None) is not None:
        heading = label("AI analysis (generated by a model; verify independently)", lang)
        lines.extend([heading, "-" * _display_width(heading), ""])
        lines.extend(_hard_lines(_ai_text(report, lang)))
        lines.append("")

    text = "\n".join(lines).rstrip() + "\n"
    if lang == "en":
        # Guarantee the English plain-text renderer only ever emits ASCII.
        return text.encode("ascii", "backslashreplace").decode("ascii")
    return text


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
    lang = _report_lang(report)
    lines = ["# " + label("VSAG index diagnosis report", lang), ""]
    lines.extend(["## " + label("Summary", lang), ""])
    lines.extend(
        _markdown_table((label("Field", lang), label("Value", lang)), _summary_rows(report, lang))
    )
    lines.append("")

    lines.extend(["## " + label("Findings", lang), ""])
    findings = report.sorted_findings()
    if not findings:
        lines.append(label("No findings. The index looks healthy.", lang))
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
        lines.extend(
            _markdown_table(
                (
                    label("Severity", lang),
                    label("Code", lang),
                    label("Finding", lang),
                    label("Recommendation", lang),
                ),
                rows,
            )
        )
    lines.append("")

    lines.extend(["## " + label("Metrics", lang), ""])
    metric_rows = _metric_rows(report, lang)
    if metric_rows:
        lines.extend(
            _markdown_table((label("Metric", lang), label("Value", lang)), metric_rows)
        )
    else:
        lines.append(label("No metrics available.", lang))
    lines.append("")

    skipped_rows = _skipped_rows(report, lang)
    if skipped_rows:
        lines.extend(["## " + label("Not evaluated", lang), ""])
        for key, value in skipped_rows:
            lines.append("- `%s`: %s" % (_cell(key), _cell(value)))
        lines.append("")

    lines.extend(_markdown_missed_recall_lines(report, lang))

    if getattr(report, "ai", None) is not None:
        lines.extend(["## " + label("AI analysis", lang), ""])
        lines.append(
            label(
                "_The following section was generated by a model; verify it independently._",
                lang,
            )
        )
        lines.append("")
        shaped = _ai_shape(report)
        if shaped is None:
            lines.append("```json")
            lines.append(_ai_legacy_json(report, lang))
            lines.append("```")
            lines.append("")
        elif shaped[0] == "error":
            lines.append(
                "%s: %s"
                % (
                    label("AI analysis failed", lang),
                    _markdown_inline(shaped[2]),
                )
            )
            lines.append("")
        else:
            lines.append("%s: %s" % (label("Model", lang), _markdown_inline(shaped[1])))
            lines.append("")
            for paragraph in _markdown_ai_paragraphs(shaped[2]):
                lines.append(paragraph)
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

#: Extra style added only when the AI answer is rendered (keeps other pages unchanged).
_AI_HTML_STYLE = "pre.ai { white-space: pre-wrap; overflow-wrap: anywhere; }"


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
    lang = _report_lang(report)
    title = label("VSAG index diagnosis report", lang)
    shaped_ai = _ai_shape(report)
    style = _HTML_STYLE
    if shaped_ai is not None and shaped_ai[0] == "ok":
        style = _HTML_STYLE + "\n" + _AI_HTML_STYLE
    lines = [
        "<!DOCTYPE html>",
        '<html lang="%s">' % lang,
        "<head>",
        '<meta charset="utf-8">',
        "<title>%s</title>" % _esc(title),
        "<style>",
        style,
        "</style>",
        "</head>",
        "<body>",
        "<main>",
        "<h1>%s</h1>" % _esc(title),
        "<section>",
        "<h2>%s</h2>" % _esc(label("Index and summary", lang)),
    ]
    lines.extend(
        _html_table((label("Field", lang), label("Value", lang)), _summary_rows(report, lang))
    )
    lines.append("</section>")

    lines.append("<section>")
    lines.append("<h2>%s</h2>" % _esc(label("Findings", lang)))
    findings = report.sorted_findings()
    if not findings:
        lines.append(
            '<p class="muted">%s</p>'
            % _esc(label("No findings. The index looks healthy.", lang))
        )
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
        lines.append(
            "<p><strong>%s</strong> %s</p>"
            % (_esc(label("Detail:", lang)), _esc(finding.detail))
        )
        if finding.recommendation:
            lines.append(
                "<p><strong>%s</strong> %s</p>"
                % (_esc(label("Recommendation:", lang)), _esc(finding.recommendation))
            )
        evidence = _evidence_text(finding.evidence, lang)
        if evidence:
            lines.append(
                '<p class="muted"><strong>%s</strong> %s</p>'
                % (_esc(label("Evidence:", lang)), _esc(evidence))
            )
        lines.append("</div>")
    lines.append("</section>")

    lines.append("<section>")
    lines.append("<h2>%s</h2>" % _esc(label("Metrics", lang)))
    metric_rows = _metric_rows(report, lang)
    if metric_rows:
        lines.extend(
            _html_table((label("Metric", lang), label("Value", lang)), metric_rows)
        )
    else:
        lines.append(
            '<p class="muted">%s</p>' % _esc(label("No metrics available.", lang))
        )
    lines.append("</section>")

    skipped_rows = _skipped_rows(report, lang)
    if skipped_rows:
        lines.append("<section>")
        lines.append("<h2>%s</h2>" % _esc(label("Not evaluated", lang)))
        lines.extend(_html_table((label("Item", lang), label("Status", lang)), skipped_rows))
        lines.append("</section>")

    lines.extend(_html_missed_recall_lines(report, lang))

    if getattr(report, "ai", None) is not None:
        lines.append("<section>")
        lines.append("<h2>%s</h2>" % _esc(label("AI analysis", lang)))
        lines.append(
            '<p class="muted">%s</p>'
            % _esc(label("Generated by a model; verify these statements independently.", lang))
        )
        shaped = _ai_shape(report)
        if shaped is None:
            lines.append(
                "<pre>%s</pre>" % html.escape(_ai_legacy_json(report, lang), quote=True)
            )
        elif shaped[0] == "error":
            lines.append(
                '<p class="ai-error">%s: %s</p>'
                % (
                    _esc(label("AI analysis failed", lang)),
                    _esc(_strip_terminal_controls(shaped[2])),
                )
            )
        else:
            lines.append(
                "<p><strong>%s:</strong> %s</p>"
                % (_esc(label("Model", lang)), _esc(_strip_terminal_controls(shaped[1])))
            )
            lines.append(
                '<pre class="ai">%s</pre>'
                % html.escape(_strip_terminal_controls(shaped[2]), quote=True)
            )
        lines.append("</section>")

    lines.extend(["</main>", "</body>", "</html>"])
    return "\n".join(lines) + "\n"
