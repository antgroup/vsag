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

"""Tests for the opt-in AI analysis modules (``pyvsag.analyze.ai``)."""

import json
import os
import stat
import sys
import threading
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

import pytest

from pyvsag.analyze.ai import (
    AIConfig,
    AIConfigError,
    AIError,
    build_request,
    chat_completion,
    config_path,
    explain,
    load_config,
)
from pyvsag.analyze.ai import config as config_module
from pyvsag.analyze.ai import context as context_module
from pyvsag.analyze.render import render_report
from pyvsag.analyze.report import Report

KEY = "sk-test-secret-key-123456"
PROXY_KEYS = (
    "http_proxy",
    "https_proxy",
    "HTTP_PROXY",
    "HTTPS_PROXY",
    "all_proxy",
    "ALL_PROXY",
)


class _MockOpenAI:
    """A loopback HTTP server with deterministic OpenAI-compatible routes."""

    def __init__(self):
        self.requests = []
        self.release = threading.Event()
        owner = self

        class Handler(BaseHTTPRequestHandler):
            def log_message(self, *args):
                pass

            def _send(self, code, payload, content_type="application/json"):
                if isinstance(payload, (dict, list)):
                    data = json.dumps(payload).encode("utf-8")
                elif isinstance(payload, str):
                    data = payload.encode("utf-8")
                else:
                    data = payload
                self.send_response(code)
                self.send_header("Content-Type", content_type)
                self.send_header("Content-Length", str(len(data)))
                self.end_headers()
                try:
                    self.wfile.write(data)
                except OSError:
                    pass

            def do_POST(self):
                length = int(self.headers.get("Content-Length", 0))
                raw = self.rfile.read(length)
                try:
                    body = json.loads(raw.decode("utf-8"))
                except ValueError:
                    body = None
                owner.requests.append(
                    {"path": self.path, "headers": dict(self.headers), "body": body}
                )
                route = self.path.strip("/").split("/")[0]
                if route == "ok":
                    self._send(
                        200,
                        {
                            "model": "mock-returned-model",
                            "choices": [
                                {"message": {"content": "Check ef_search and max_degree."}}
                            ],
                        },
                    )
                elif route == "echo":
                    auth = self.headers.get("Authorization", "")
                    self._send(
                        200,
                        {
                            "model": "mock-echo",
                            "choices": [{"message": {"content": "auth=" + auth}}],
                        },
                    )
                elif route == "auth401":
                    self._send(401, {"error": {"message": "bad key"}})
                elif route == "auth403":
                    self._send(403, {"error": {"message": "forbidden"}})
                elif route == "error500":
                    self._send(500, {"error": {"message": "server exploded"}})
                elif route == "errorlong":
                    self._send(500, "x" * 500, "text/plain")
                elif route == "slow":
                    owner.release.wait(10)
                    self._send(
                        200,
                        {"model": "slow", "choices": [{"message": {"content": "late"}}]},
                    )
                elif route == "nonjson":
                    self._send(200, "this is not json", "text/plain")
                elif route == "missing":
                    self._send(200, {"choices": []})
                elif route == "redirect":
                    self.send_response(302)
                    self.send_header("Location", owner.redirect_target)
                    self.send_header("Content-Length", "0")
                    self.end_headers()
                else:
                    self._send(404, {"error": {"message": "unknown route"}})

        self.server = ThreadingHTTPServer(("127.0.0.1", 0), Handler)
        self.server.daemon_threads = True
        self.thread = threading.Thread(target=self.server.serve_forever, daemon=True)
        self.thread.start()
        self.redirect_target = "http://127.0.0.1:1/never"

    @property
    def port(self):
        return self.server.server_address[1]

    def url(self, route="ok"):
        return "http://127.0.0.1:%d/%s/v1" % (self.port, route)

    def close(self):
        self.release.set()
        self.server.shutdown()
        self.server.server_close()
        self.thread.join(timeout=5)


@pytest.fixture(autouse=True)
def _no_proxy_environment(monkeypatch):
    monkeypatch.setenv("NO_PROXY", "127.0.0.1,localhost")
    monkeypatch.setenv("no_proxy", "127.0.0.1,localhost")
    for key in PROXY_KEYS:
        monkeypatch.delenv(key, raising=False)
    for key in list(os.environ):
        if key.startswith("VSAG_AI_"):
            monkeypatch.delenv(key, raising=False)


@pytest.fixture
def server():
    mock = _MockOpenAI()
    try:
        yield mock
    finally:
        mock.close()


@pytest.fixture
def redirect_target():
    mock = _MockOpenAI()
    try:
        yield mock
    finally:
        mock.close()


def _config(base_url, model="test-model", api_key=KEY, timeout=5.0, path=None):
    return AIConfig(
        base_url=base_url,
        model=model,
        api_key=api_key,
        timeout=timeout,
        path=path,
    )


def _write_config(tmp_path, text, mode=0o600):
    directory = tmp_path / "pyvsag"
    directory.mkdir(parents=True, exist_ok=True)
    path = directory / "config.toml"
    path.write_text(text, encoding="utf-8")
    os.chmod(str(path), mode)
    return path


CONFIG_TEXT = """[ai]
base_url = "http://127.0.0.1:9999/v1"
api_key = "sk-file-key"
model = "file-model"
timeout = 5
"""


# ---------------------------------------------------------------------------
# Configuration
# ---------------------------------------------------------------------------


def test_config_path_uses_xdg_config_home(tmp_path):
    env = {"XDG_CONFIG_HOME": str(tmp_path)}
    assert config_path(env) == os.path.join(str(tmp_path), "pyvsag", "config.toml")


def test_config_path_defaults_to_home_config():
    expected = os.path.join(os.path.expanduser("~"), ".config", "pyvsag", "config.toml")
    assert config_path({}) == expected
    assert config_path({"XDG_CONFIG_HOME": ""}) == expected


def test_load_config_reads_file(tmp_path):
    path = _write_config(tmp_path, CONFIG_TEXT)
    cfg = load_config(environ={}, path=str(path))
    assert cfg.base_url == "http://127.0.0.1:9999/v1"
    assert cfg.model == "file-model"
    assert cfg.api_key == "sk-file-key"
    assert cfg.timeout == 5.0
    assert cfg.path == str(path)
    assert cfg.warnings == ()


def test_load_config_env_overrides_each_key(tmp_path):
    path = _write_config(tmp_path, CONFIG_TEXT)
    environ = {
        "VSAG_AI_BASE_URL": "https://env.example/v1/",
        "VSAG_AI_MODEL": "env-model",
        "VSAG_AI_API_KEY": "sk-env-key",
        "VSAG_AI_TIMEOUT": "7.5",
    }
    cfg = load_config(environ=environ, path=str(path))
    assert cfg.base_url == "https://env.example/v1"
    assert cfg.model == "env-model"
    assert cfg.api_key == "sk-env-key"
    assert cfg.timeout == 7.5


def test_load_config_ignores_openai_variables(tmp_path):
    path = str(tmp_path / "missing.toml")
    environ = {
        "OPENAI_API_KEY": "sk-openai",
        "OPENAI_BASE_URL": "https://api.openai.com/v1",
        "OPENAI_MODEL": "gpt",
        "OPENAI_TIMEOUT": "3",
    }
    cfg = load_config(environ=environ, path=path, require=False)
    assert cfg.base_url is None
    assert cfg.model is None
    assert cfg.api_key is None
    assert cfg.timeout == config_module.DEFAULT_TIMEOUT


def test_load_config_require_false_returns_partial(tmp_path):
    path = str(tmp_path / "missing.toml")
    cfg = load_config(environ={}, path=path, require=False)
    assert cfg.base_url is None
    assert cfg.model is None
    assert cfg.path == path


def test_load_config_missing_required_fields_names_file_and_envs(tmp_path):
    path = _write_config(tmp_path, "[ai]\ntimeout = 5\n")
    with pytest.raises(AIConfigError) as excinfo:
        load_config(environ={}, path=str(path))
    message = str(excinfo.value)
    assert str(path) in message
    assert "VSAG_AI_BASE_URL" in message
    assert "VSAG_AI_MODEL" in message


def test_load_config_warns_for_permissive_file_with_key(tmp_path):
    path = _write_config(tmp_path, CONFIG_TEXT, mode=0o644)
    cfg = load_config(environ={}, path=str(path))
    assert any("readable by other users" in warning for warning in cfg.warnings)


def test_load_config_no_warning_for_private_file(tmp_path):
    path = _write_config(tmp_path, CONFIG_TEXT, mode=0o600)
    cfg = load_config(environ={}, path=str(path))
    assert cfg.warnings == ()


def test_load_config_missing_tomli(tmp_path, monkeypatch):
    path = _write_config(tmp_path, CONFIG_TEXT)
    monkeypatch.setitem(sys.modules, "tomllib", None)
    monkeypatch.setitem(sys.modules, "tomli", None)
    with pytest.raises(AIConfigError) as excinfo:
        load_config(environ={}, path=str(path))
    assert "pip install 'pyvsag[ai]'" in str(excinfo.value)


def test_repr_hides_api_key(tmp_path):
    path = _write_config(tmp_path, CONFIG_TEXT)
    cfg = load_config(environ={}, path=str(path))
    assert KEY not in repr(cfg)
    assert "sk-file-key" not in repr(cfg)
    assert "***" in repr(cfg)


@pytest.mark.parametrize(
    "base_url",
    [
        "ftp://example.com/v1",
        "http://user:pass@example.com/v1",
        "http://user@example.com/v1",
        "https://example.com/v1?x=1",
        "https://example.com/v1#frag",
        "https:///v1",
        "http://example.com:notaport/v1",
    ],
)
def test_load_config_rejects_invalid_base_url(tmp_path, base_url):
    path = tmp_path / "config.toml"
    environ = {"VSAG_AI_BASE_URL": base_url, "VSAG_AI_MODEL": "m"}
    with pytest.raises(AIConfigError) as excinfo:
        load_config(environ=environ, path=str(path))
    message = str(excinfo.value)
    assert "base_url" in message
    assert KEY not in message


@pytest.mark.parametrize("api_key", ["bad key", "bad\nkey", "sk-\x1b[0m", "clé"])
def test_load_config_rejects_invalid_api_key(tmp_path, api_key):
    environ = {
        "VSAG_AI_BASE_URL": "http://127.0.0.1:1/v1",
        "VSAG_AI_MODEL": "m",
        "VSAG_AI_API_KEY": api_key,
    }
    with pytest.raises(AIConfigError) as excinfo:
        load_config(environ=environ, path=str(tmp_path / "missing.toml"))
    assert "api_key contains invalid characters" in str(excinfo.value)
    assert api_key not in str(excinfo.value)


def test_load_config_rejects_empty_api_key_in_file(tmp_path):
    path = _write_config(
        tmp_path,
        '[ai]\nbase_url = "http://127.0.0.1:1/v1"\nmodel = "m"\napi_key = ""\n',
    )
    with pytest.raises(AIConfigError) as excinfo:
        load_config(environ={}, path=str(path))
    assert "api_key contains invalid characters" in str(excinfo.value)


@pytest.mark.parametrize("value", ["0", "-1", "nan", "inf", "abc", "true"])
def test_load_config_rejects_invalid_timeout(tmp_path, value):
    environ = {
        "VSAG_AI_BASE_URL": "http://127.0.0.1:1/v1",
        "VSAG_AI_MODEL": "m",
        "VSAG_AI_TIMEOUT": value,
    }
    with pytest.raises(AIConfigError) as excinfo:
        load_config(environ=environ, path=str(tmp_path / "missing.toml"))
    assert "timeout" in str(excinfo.value)


def test_load_config_rejects_toml_nan_timeout(tmp_path):
    path = _write_config(
        tmp_path,
        '[ai]\nbase_url = "http://127.0.0.1:1/v1"\nmodel = "m"\ntimeout = nan\n',
    )
    with pytest.raises(AIConfigError) as excinfo:
        load_config(environ={}, path=str(path))
    assert "timeout" in str(excinfo.value)


def test_load_config_warns_about_plain_http_with_key():
    environ = {
        "VSAG_AI_BASE_URL": "http://example.com/v1",
        "VSAG_AI_MODEL": "m",
        "VSAG_AI_API_KEY": KEY,
    }
    cfg = load_config(environ=environ, path="/nonexistent/config.toml")
    assert any("unencrypted HTTP" in warning for warning in cfg.warnings)
    assert all(KEY not in warning for warning in cfg.warnings)


def test_load_config_plain_http_loopback_has_no_warning():
    for host in ("127.0.0.1", "localhost", "[::1]"):
        environ = {
            "VSAG_AI_BASE_URL": "http://%s:9999/v1" % host,
            "VSAG_AI_MODEL": "m",
            "VSAG_AI_API_KEY": KEY,
        }
        cfg = load_config(environ=environ, path="/nonexistent/config.toml")
        assert cfg.warnings == ()


def test_load_config_https_with_key_has_no_warning():
    environ = {
        "VSAG_AI_BASE_URL": "https://example.com/v1",
        "VSAG_AI_MODEL": "m",
        "VSAG_AI_API_KEY": KEY,
    }
    cfg = load_config(environ=environ, path="/nonexistent/config.toml")
    assert cfg.warnings == ()


# ---------------------------------------------------------------------------
# Client
# ---------------------------------------------------------------------------


def test_chat_completion_success(server):
    cfg = _config(server.url("ok"))
    content, model = chat_completion(cfg, [{"role": "user", "content": "hi"}])
    assert content == "Check ef_search and max_degree."
    assert model == "mock-returned-model"
    recorded = server.requests[-1]
    assert recorded["path"] == "/ok/v1/chat/completions"
    assert recorded["headers"]["Authorization"] == "Bearer " + KEY
    assert recorded["headers"]["Content-Type"] == "application/json"
    assert recorded["headers"]["User-Agent"].startswith("pyvsag/")
    assert recorded["body"]["model"] == "test-model"
    assert recorded["body"]["messages"] == [{"role": "user", "content": "hi"}]
    assert "temperature" not in recorded["body"]


def test_chat_completion_without_key_omits_authorization(server):
    cfg = _config(server.url("ok"), api_key=None)
    chat_completion(cfg, [{"role": "user", "content": "hi"}])
    assert "Authorization" not in server.requests[-1]["headers"]


def test_chat_completion_redacts_key_from_content(server):
    cfg = _config(server.url("echo"))
    content, _ = chat_completion(cfg, [{"role": "user", "content": "hi"}])
    assert KEY not in content
    assert "***" in content


def test_chat_completion_auth_errors(server):
    for route, code in (("auth401", 401), ("auth403", 403)):
        cfg = _config(server.url(route), path="/tmp/myconfig.toml")
        with pytest.raises(AIError) as excinfo:
            chat_completion(cfg, [{"role": "user", "content": "hi"}])
        message = str(excinfo.value)
        assert "authentication failed (HTTP %d)" % code in message
        assert "/tmp/myconfig.toml" in message
        assert "VSAG_AI_API_KEY" in message
        assert KEY not in message


def test_chat_completion_http_error(server):
    cfg = _config(server.url("error500"))
    with pytest.raises(AIError) as excinfo:
        chat_completion(cfg, [{"role": "user", "content": "hi"}])
    message = str(excinfo.value)
    assert "HTTP 500 (Internal Server Error) from" in message
    assert "server exploded" not in message
    assert KEY not in message


def test_chat_completion_http_error_long_body_is_bounded(server):
    cfg = _config(server.url("errorlong"))
    with pytest.raises(AIError) as excinfo:
        chat_completion(cfg, [{"role": "user", "content": "hi"}])
    message = str(excinfo.value)
    assert "HTTP 500 (Internal Server Error) from" in message
    assert len(message) < 400


def test_chat_completion_timeout(server):
    cfg = _config(server.url("slow"), timeout=0.5)
    with pytest.raises(AIError) as excinfo:
        chat_completion(cfg, [{"role": "user", "content": "hi"}])
    assert "timed out after 0.5 s" in str(excinfo.value)


def test_chat_completion_malformed_responses(server):
    for route in ("nonjson", "missing"):
        cfg = _config(server.url(route))
        with pytest.raises(AIError) as excinfo:
            chat_completion(cfg, [{"role": "user", "content": "hi"}])
        assert "malformed response from" in str(excinfo.value)


def test_chat_completion_unreachable():
    import socket

    # Bound but not listening: connections are refused, and nobody else can take the port.
    with socket.socket() as sock:
        sock.bind(("127.0.0.1", 0))
        port = sock.getsockname()[1]
        cfg = _config("http://127.0.0.1:%d/v1" % port, timeout=1.0)
        with pytest.raises(AIError) as excinfo:
            chat_completion(cfg, [{"role": "user", "content": "hi"}])
    assert "cannot reach" in str(excinfo.value)


def test_chat_completion_bypasses_proxy_for_loopback(server, redirect_target, monkeypatch):
    # The "proxy" is another mock server; a proxied request reaches it with an
    # absolute-URI path, which it does not route.
    proxy = "http://127.0.0.1:%d" % redirect_target.port
    for key in ("NO_PROXY", "no_proxy"):
        monkeypatch.delenv(key, raising=False)
    for key in PROXY_KEYS:
        monkeypatch.setenv(key, proxy)
    content, model = chat_completion(_config(server.url("ok")), [])
    assert content == "Check ef_search and max_degree."


def test_is_loopback_host():
    for host in ("localhost", "LOCALHOST", "127.0.0.1", "127.8.9.10", "::1", "[::1]"):
        assert config_module.is_loopback_host(host)
    for host in (None, "", "example.com", "10.0.0.1", "localhost.example.com"):
        assert not config_module.is_loopback_host(host)


def test_chat_completion_refuses_redirect(server, redirect_target):
    server.redirect_target = redirect_target.url("ok")
    cfg = _config(server.url("redirect"))
    with pytest.raises(AIError) as excinfo:
        chat_completion(cfg, [{"role": "user", "content": "hi"}])
    assert "redirect (HTTP 302)" in str(excinfo.value)
    assert redirect_target.requests == []


def test_explain_refuses_redirect(server, redirect_target):
    server.redirect_target = redirect_target.url("ok")
    cfg = _config(server.url("redirect"))
    with pytest.raises(AIError):
        explain({"index": {}}, cfg)
    assert redirect_target.requests == []


def test_explain_success_returns_status_dict(server):
    cfg = _config(server.url("ok"))
    result = explain({"index": {}, "stats": {"recall_query": 0.9}}, cfg)
    assert result["status"] == "ok"
    assert result["model"] == "mock-returned-model"
    assert "ef_search" in result["content"]


# ---------------------------------------------------------------------------
# Context projection
# ---------------------------------------------------------------------------


def _report(**kwargs):
    defaults = {
        "index": {"index_name": "hgraph", "path": "/abs/secret/index.bin"},
        "stats": {"recall_query": 0.9},
        "analysis": {
            "missed_recall": {
                "samples": [{"label": "dup"}],
                "missed_total": 3,
            },
            "note": "loaded /abs/secret/base.bin and /abs/secret/index.bin",
        },
        "missed_recall": {
            "missed_total": 3,
            "samples": [{"label": "keep", "path": "/abs/secret/gt.bin"}],
        },
        "ai": {"status": "ok", "model": "m", "content": "old"},
    }
    defaults.update(kwargs)
    return Report(**defaults)


def test_build_messages_sanitizes_and_deduplicates_samples():
    report = _report()
    messages = context_module.build_messages(
        report,
        known_paths=[
            "/abs/secret/base.bin",
            "/abs/secret/gt.bin",
            "/abs/secret/index.bin",
        ],
    )
    assert messages[0]["role"] == "system"
    assert messages[1]["role"] == "user"
    context_text = messages[1]["content"]
    payload = json.loads(context_text.split("\n", 1)[1])
    assert "ai" not in payload
    assert "samples" not in payload["analysis"]["missed_recall"]
    assert payload["missed_recall"]["samples"][0]["label"] == "keep"
    assert payload["index"]["path"] == "index.bin"
    assert payload["missed_recall"]["samples"][0]["path"] == "gt.bin"
    assert "/abs/secret" not in context_text
    assert "secret" not in context_text


def test_build_messages_does_not_mutate_a_mapping_report():
    samples = [{"query": 0, "missed": [1]}]
    report = {
        "lang": "en",
        "analysis": {"missed_recall": {"samples": list(samples)}},
        "missed_recall": {"samples": list(samples)},
    }
    context_module.build_messages(report, include_samples=False)
    assert report["analysis"]["missed_recall"]["samples"] == samples
    assert report["missed_recall"]["samples"] == samples
    assert "context_truncated" not in report


def test_build_messages_sanitizes_paths_in_serialized_parameters():
    build_params = json.dumps(
        {"index_param": {"base_codes": {"io_params": {"file_path": "/secret/store/codes.bin"}}}}
    )
    report = {
        "lang": "en",
        "index": {"build_params": build_params, "inner_params": "[{\"file_path\": \"/secret/x\"}]"},
    }
    messages = context_module.build_messages(report)
    user = messages[1]["content"]
    assert "/secret" not in user
    assert "codes.bin" in user
    assert report["index"]["build_params"] == build_params


def test_build_messages_reduces_json_arrays_under_path_keys():
    report = {"lang": "en", "index": {"index_path": '["/secret/a.bin", "/secret/b.bin"]'}}
    user = context_module.build_messages(report)[1]["content"]
    assert "/secret" not in user
    assert "a.bin" in user and "b.bin" in user


def test_build_messages_redacts_json_strings_too_deep_to_decode():
    nested = "[" * 100000 + "]" * 100000
    report = {"lang": "en", "index": {"build_params": nested}}
    messages = context_module.build_messages(report)
    content = messages[1]["content"]
    assert context_module.TOO_DEEP_PLACEHOLDER in content
    assert "[[[[" not in content


def test_build_messages_redacts_json_strings_too_deep_to_sanitize(monkeypatch):
    deep = {"file_path": "/secret/dir/idx.bin"}
    for _ in range(100000):
        deep = [deep]
    raw = '{"file_path": "/secret/dir/idx.bin"}'
    real_decode = context_module._decode_json_container
    monkeypatch.setattr(
        context_module,
        "_decode_json_container",
        lambda value: deep if value == raw else real_decode(value),
    )
    report = {"lang": "en", "index": {"build_params": raw}}
    content = context_module.build_messages(report)[1]["content"]
    assert context_module.TOO_DEEP_PLACEHOLDER in content
    assert "/secret" not in content


def test_build_messages_zh_instruction():
    report = _report(lang="zh")
    messages = context_module.build_messages(report)
    assert "Simplified Chinese" in messages[0]["content"]
    assert "English" in messages[0]["content"]


def test_build_messages_en_has_no_language_instruction():
    messages = context_module.build_messages(_report(lang="en"))
    assert "Simplified Chinese" not in messages[0]["content"]


def test_build_request_caps_samples_and_marks_truncated():
    big = {"samples": [{"blob": "a" * 1000} for _ in range(300)], "missed_total": 300}
    report = _report(missed_recall=big, analysis={})
    request = build_request(
        report, AIConfig(base_url="http://127.0.0.1:1/v1", model="m")
    )
    assert request["endpoint"] == "http://127.0.0.1:1/v1/chat/completions"
    assert request["model"] == "m"
    user = request["messages"][1]["content"]
    payload = json.loads(user.split("\n", 1)[1])
    assert payload.get("context_truncated") is True
    assert "samples" not in payload["missed_recall"]


def test_build_request_rejects_oversized_context():
    report = _report(stats={"blob": "x" * 250_000}, analysis={}, missed_recall=None)
    with pytest.raises(AIError) as excinfo:
        build_request(report, AIConfig(base_url="http://127.0.0.1:1/v1", model="m"))
    assert "diagnostic context too large to send" in str(excinfo.value)


def test_build_request_without_config_returns_nulls(tmp_path, monkeypatch):
    monkeypatch.setenv("XDG_CONFIG_HOME", str(tmp_path))
    request = build_request({"index": {}})
    assert request["endpoint"] is None
    assert request["model"] is None
    assert len(request["messages"]) == 2


# ---------------------------------------------------------------------------
# Rendering
# ---------------------------------------------------------------------------

AI_OK = {
    "status": "ok",
    "model": "mock-model",
    "content": "Use ef_search=200.\n\n<script>alert(1)</script> \x1b[31mred\x1b[0m",
}
AI_ERROR = {"status": "error", "error": "bad key <b>sk</b>"}
AI_LEGACY = {"custom": {"nested": 1}}


def test_render_ai_ok_text():
    report = Report(ai=AI_OK)
    text = render_report(report, "text")
    assert "AI analysis (generated by a model; verify independently)" in text
    assert "Model: mock-model" in text
    assert "Use ef_search=200." in text
    assert "\x1b" not in text
    assert "red" in text


def test_render_ai_ok_markdown():
    report = Report(ai=AI_OK)
    text = render_report(report, "markdown")
    assert "## AI analysis" in text
    assert "Model: mock-model" in text
    assert "<script>" not in text
    assert "&lt;script>" in text
    assert "```json" not in text
    assert "\x1b" not in text


def test_render_ai_strips_del_and_c1_controls_and_escapes_ampersand():
    report = Report(ai={"status": "ok", "model": "m", "content": "a\x7fb\x9b31mc &lt; d\u00e9"})
    text = render_report(report, "text")
    assert "\x7f" not in text and "\x9b" not in text
    assert "ab31mc" in text
    markdown = render_report(report, "markdown")
    assert "&amp;lt; d" in markdown


def test_render_ai_markdown_escapes_model_name():
    report = Report(ai={"status": "ok", "model": "<img src=x onerror=1>&", "content": "ok"})
    text = render_report(report, "markdown")
    assert "<img" not in text
    assert "Model: &lt;img src=x onerror=1>&amp;" in text


def test_render_ai_ok_html():
    report = Report(ai=AI_OK)
    text = render_report(report, "html")
    assert '<pre class="ai">' in text
    assert "white-space: pre-wrap" in text
    assert "<script>" not in text
    assert "&lt;script&gt;" in text
    assert "Model:</strong> mock-model" in text
    assert "\x1b" not in text


def test_render_ai_ok_json():
    report = Report(ai=AI_OK)
    payload = json.loads(render_report(report, "json"))
    assert payload["ai"] == AI_OK


def test_render_ai_error_all_formats():
    report = Report(ai=AI_ERROR)
    text = render_report(report, "text")
    assert "AI analysis failed: bad key <b>sk</b>" in text
    markdown = render_report(report, "markdown")
    assert "AI analysis failed: bad key &lt;b>sk&lt;/b>" in markdown
    html = render_report(report, "html")
    assert "AI analysis failed:" in html
    assert "&lt;b&gt;sk&lt;/b&gt;" in html
    payload = json.loads(render_report(report, "json"))
    assert payload["ai"] == AI_ERROR


def test_render_ai_error_zh_labels():
    report = Report(ai=AI_ERROR, lang="zh")
    text = render_report(report, "text")
    assert "AI 分析失败" in text
    html = render_report(report, "html")
    assert "AI 分析失败" in html
    ok = Report(ai={"status": "ok", "model": "m", "content": "内容"}, lang="zh")
    assert "模型: m" in render_report(ok, "text")


def test_render_ai_legacy_dict_still_json_dump():
    report = Report(ai=AI_LEGACY)
    text = render_report(report, "text")
    assert '"custom"' in text
    assert '"nested": 1' in text
    markdown = render_report(report, "markdown")
    assert "```json" in markdown
    assert '"nested": 1' in markdown
    html = render_report(report, "html")
    assert "&quot;nested&quot;: 1" in html
    payload = json.loads(render_report(report, "json"))
    assert payload["ai"] == AI_LEGACY
