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

"""Minimal OpenAI-compatible chat-completions client (standard library only).

The client targets ``POST {base_url}/chat/completions``.  Redirects are never
followed (a 3xx is reported as an error), response reads are bounded, and the
API key is redacted from everything returned to the caller.
"""

import http.client
import json
import socket
import urllib.error
import urllib.request

#: Maximum number of bytes read from a successful response body.
MAX_RESPONSE_BYTES = 4 * 1024 * 1024
#: Maximum number of bytes read from an HTTP error body.
MAX_ERROR_BODY_BYTES = 64 * 1024
#: Maximum length of the server error text quoted in an error message.
MAX_ERROR_TEXT = 200


class AIError(RuntimeError):
    """Raised when the model call fails for any reason."""


class _NoRedirectHandler(urllib.request.HTTPRedirectHandler):
    """Turn redirects into errors instead of following them."""

    def redirect_request(self, req, fp, code, msg, headers, newurl):
        return None


def build_endpoint(base_url: str) -> str:
    """Return the chat-completions endpoint for ``base_url``."""
    return str(base_url).rstrip("/") + "/chat/completions"


def encode_body(model, messages) -> bytes:
    """Serialize the request body exactly as it is sent over the wire."""
    payload = {"model": model, "messages": messages}
    return json.dumps(payload, ensure_ascii=False).encode("utf-8")


def _user_agent() -> str:
    try:
        from ..._version import __version__
    except Exception:  # pragma: no cover - only when the package is incomplete
        __version__ = "unknown"
    return "pyvsag/%s" % (__version__,)


def _redact(text, key):
    if not key or not isinstance(text, str):
        return text
    return text.replace(key, "***")


def _format_timeout(timeout) -> str:
    return "%g" % (float(timeout),) if timeout is not None else "unknown"


def _timeout_message(url, timeout):
    return "request to %s timed out after %s s" % (url, _format_timeout(timeout))


def _error_text(error: urllib.error.HTTPError, key):
    try:
        raw = error.read(MAX_ERROR_BODY_BYTES)
    except Exception:
        raw = b""
    text = ""
    if raw:
        try:
            data = json.loads(raw.decode("utf-8", "replace"))
        except ValueError:
            data = None
        if isinstance(data, dict):
            inner = data.get("error")
            if isinstance(inner, dict) and isinstance(inner.get("message"), str):
                text = inner["message"]
            elif isinstance(inner, str):
                text = inner
        if not text:
            try:
                text = raw.decode("utf-8", "replace")
            except Exception:
                text = ""
    text = _redact(text, key).strip()
    return text[:MAX_ERROR_TEXT]


def _http_error_message(error: urllib.error.HTTPError, url, config) -> str:
    code = error.code
    key = config.api_key
    if code in (401, 403):
        where = config.path or "the configuration"
        return (
            "authentication failed (HTTP %d) at %s; check api_key in %s or "
            "VSAG_AI_API_KEY" % (code, url, where)
        )
    if 300 <= code < 400:
        return "endpoint returned a redirect (HTTP %d); refusing to follow" % (code,)
    detail = _error_text(error, key)
    return "HTTP %d from %s: %s" % (code, url, detail)


def _bounded(detail):
    detail = str(detail)
    if len(detail) > MAX_ERROR_TEXT:
        detail = detail[:MAX_ERROR_TEXT] + "..."
    return detail


def _malformed(url, detail):
    return AIError("malformed response from %s: %s" % (url, _bounded(detail)))


def _parse_response(raw: bytes, url, config):
    try:
        data = json.loads(raw.decode("utf-8"))
    except (UnicodeDecodeError, ValueError) as error:
        raise _malformed(url, "not JSON (%s)" % (error,)) from None
    if not isinstance(data, dict):
        raise _malformed(url, "expected a JSON object")
    try:
        choices = data["choices"]
        if not isinstance(choices, list) or not choices:
            raise ValueError("choices is empty")
        first = choices[0]
        if not isinstance(first, dict):
            raise ValueError("choices[0] is not an object")
        message = first["message"]
        if not isinstance(message, dict):
            raise ValueError("choices[0].message is not an object")
        content = message["content"]
        if not isinstance(content, str):
            raise ValueError("choices[0].message.content is not a string")
    except (KeyError, IndexError, TypeError, ValueError) as error:
        raise _malformed(url, error) from None
    model = data.get("model")
    if not isinstance(model, str) or not model:
        model = config.model
    return _redact(content, config.api_key), _redact(model, config.api_key)


def chat_completion(config, messages):
    """Send ``messages`` to the configured endpoint; return ``(content, model)``."""
    url = build_endpoint(config.base_url)
    body = encode_body(config.model, messages)
    headers = {
        "Content-Type": "application/json",
        "User-Agent": _user_agent(),
    }
    if config.api_key:
        headers["Authorization"] = "Bearer %s" % (config.api_key,)
    request = urllib.request.Request(url, data=body, headers=headers, method="POST")
    opener = urllib.request.build_opener(_NoRedirectHandler)
    timeout = config.timeout
    try:
        with opener.open(request, timeout=timeout) as response:
            raw = response.read(MAX_RESPONSE_BYTES + 1)
    except urllib.error.HTTPError as error:
        raise AIError(_http_error_message(error, url, config)) from None
    except urllib.error.URLError as error:
        reason = getattr(error, "reason", error)
        if isinstance(reason, (socket.timeout, TimeoutError)):
            raise AIError(_timeout_message(url, timeout)) from None
        reason_text = _bounded(_redact(str(reason), config.api_key))
        raise AIError("cannot reach %s: %s" % (url, reason_text)) from None
    except (socket.timeout, TimeoutError):
        raise AIError(_timeout_message(url, timeout)) from None
    except (
        http.client.HTTPException,
        OSError,
        UnicodeDecodeError,
        json.JSONDecodeError,
    ) as error:
        raise _malformed(url, _redact(str(error) or type(error).__name__, config.api_key)) from None
    except AIError:
        raise
    except Exception as error:  # pragma: no cover - defensive catch-all
        raise _malformed(url, _redact(str(error) or type(error).__name__, config.api_key)) from None
    if len(raw) > MAX_RESPONSE_BYTES:
        raise _malformed(url, "response exceeds %d bytes" % (MAX_RESPONSE_BYTES,))
    return _parse_response(raw, url, config)
