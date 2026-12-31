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

"""Build the chat messages sent to the model from a diagnosis report.

Only a sanitized projection of the report is sent: the ``ai`` section is
dropped, the duplicate ``analysis.missed_recall.samples`` copy is removed,
values under ``*path*`` keys and known absolute paths are reduced to their
basenames, and the payload is capped in size by dropping the missed-recall
samples when it exceeds :data:`MAX_REQUEST_BYTES`.
"""

import copy
import json
import os

from .client import AIError, encode_body

#: Maximum size of the serialized request body, in UTF-8 bytes.
MAX_REQUEST_BYTES = 200_000

_SYSTEM_PROMPT = (
    "You are a VSAG HGraph index diagnosis expert. Answer using only the evidence in "
    "the report; do not invent values. Reply in Markdown with exactly these sections: "
    "'Recall assessment', 'Likely causes of missed recall', and 'Suggested changes'. "
    "Name concrete parameter names and values. When the evidence is insufficient to "
    "support a conclusion, say so explicitly."
)

_ZH_INSTRUCTION = (
    "Answer in Simplified Chinese. Keep metric names, parameter names, finding names "
    "and cause names in English."
)

_USER_INTRO = {
    "en": "Diagnose this VSAG HGraph index report (JSON):",
    "zh": "请诊断以下 VSAG HGraph 索引报告（JSON）：",
}


def _basename(value: str) -> str:
    """Return the last path component of ``value``, using ``/`` or ``\\`` separators."""
    trimmed = value.rstrip("/\\")
    for index in range(len(trimmed) - 1, -1, -1):
        if trimmed[index] in "/\\":
            return trimmed[index + 1 :]
    return trimmed or value


def _known_path_map(known_paths):
    mapping = {}
    for path in known_paths or ():
        if not path:
            continue
        try:
            path = os.fspath(path)
        except TypeError:
            continue
        if not isinstance(path, str) or len(path) < 2:
            continue
        replacements = {path}
        try:
            absolute = os.path.abspath(path)
        except OSError:
            absolute = path
        if len(absolute) >= 2:
            replacements.add(absolute)
        for value in replacements:
            mapping[value] = _basename(value)
    return mapping


def _sanitize_string(value, replacements):
    for needle in sorted(replacements, key=len, reverse=True):
        if needle in value:
            value = value.replace(needle, replacements[needle])
    return value


#: Replaces serialized values that are too deeply nested to sanitize safely.
TOO_DEEP_PLACEHOLDER = "[redacted: nesting too deep to sanitize]"

_TOO_DEEP = object()


def _decode_json_container(value):
    """Return the object or array encoded in ``value``, ``None`` if it is not one, or
    ``_TOO_DEEP`` if it looks like one but is nested too deeply to decode."""
    stripped = value.strip()
    if not stripped or stripped[0] not in "{[":
        return None
    try:
        decoded = json.loads(stripped)
    except RecursionError:
        return _TOO_DEEP
    except ValueError:
        return None
    return decoded if isinstance(decoded, (dict, list)) else None


def _sanitize(value, replacements, key=None):
    if isinstance(value, dict):
        result = {}
        for name, item in value.items():
            result[name] = _sanitize(item, replacements, name)
        return result
    if isinstance(value, list):
        return [_sanitize(item, replacements, key) for item in value]
    if isinstance(value, tuple):
        return [_sanitize(item, replacements, key) for item in value]
    if isinstance(value, str):
        decoded = _decode_json_container(value)
        if decoded is _TOO_DEEP:
            return TOO_DEEP_PLACEHOLDER
        if decoded is not None:
            # Serialized parameters (build_params, inner_params) can hold file paths under
            # keys such as file_path; sanitize the decoded object, not just the string.
            try:
                return json.dumps(
                    _sanitize(decoded, replacements, key),
                    separators=(",", ":"),
                    ensure_ascii=False,
                )
            except RecursionError:
                # Fail closed: the raw string may still hold unsanitized inner paths.
                return TOO_DEEP_PLACEHOLDER
        text = _sanitize_string(value, replacements)
        if key is not None and "path" in str(key).lower():
            return _basename(text)
        return text
    return value


def _report_dict(report) -> dict:
    if hasattr(report, "to_dict"):
        data = report.to_dict()
    elif isinstance(report, dict):
        data = copy.deepcopy(report)
    else:
        raise TypeError("report must be a Report or a mapping")
    return data if isinstance(data, dict) else {}


def _projection(report, known_paths, include_samples) -> dict:
    data = _report_dict(report)
    data.pop("ai", None)
    analysis = data.get("analysis")
    if isinstance(analysis, dict):
        analysis_block = analysis.get("missed_recall")
        if isinstance(analysis_block, dict):
            analysis_block.pop("samples", None)
    if not include_samples:
        missed = data.get("missed_recall")
        if isinstance(missed, dict):
            missed.pop("samples", None)
        data["context_truncated"] = True
    return _sanitize(data, _known_path_map(known_paths))


def build_messages(report, known_paths=(), include_samples=True):
    """Return the ``messages`` list for ``report``.

    ``known_paths`` are absolute paths the caller knows about; any occurrence
    of them in a string is replaced by their basename.  With
    ``include_samples=False`` the missed-recall samples are dropped and
    ``context_truncated`` is set in the projection.
    """
    lang = getattr(report, "lang", "en") if not isinstance(report, dict) else report.get("lang")
    lang = "zh" if lang == "zh" else "en"
    system = _SYSTEM_PROMPT + (" " + _ZH_INSTRUCTION if lang == "zh" else "")
    projection = _projection(report, known_paths, include_samples)
    context = json.dumps(
        projection,
        separators=(",", ":"),
        sort_keys=True,
        ensure_ascii=False,
        default=str,
    )
    intro = _USER_INTRO.get(lang, _USER_INTRO["en"])
    return [
        {"role": "system", "content": system},
        {"role": "user", "content": intro + "\n" + context},
    ]


def fit_messages(report, model, known_paths=(), max_bytes=MAX_REQUEST_BYTES):
    """Return messages whose serialized request body fits in ``max_bytes``.

    Raises :class:`AIError` when the body is still too large after dropping
    the missed-recall samples.
    """
    messages = build_messages(report, known_paths=known_paths)
    if len(encode_body(model, messages)) <= max_bytes:
        return messages
    messages = build_messages(report, known_paths=known_paths, include_samples=False)
    if len(encode_body(model, messages)) > max_bytes:
        raise AIError("diagnostic context too large to send")
    return messages
