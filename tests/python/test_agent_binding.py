# Copyright 2026 the vsag project
# SPDX-License-Identifier: Apache-2.0

"""Exercise the OSS and custom-store constructors at the C ABI boundary."""

import json
from unittest.mock import patch

import pytest

from pyvsag._lib import ffi, lib
from pyvsag.agent import AgentInputError, OSSConfig, PersonAgent


def check_error(error, code, tag=0):
    assert error != ffi.NULL
    try:
        assert lib.vsag_error_code(error) == code
        assert lib.vsag_agent_callback_tag(error) == tag
    finally:
        lib.vsag_error_destroy(error)


def test_agent_invalid_configuration():
    @ffi.callback("vsag_agent_callback_fn")
    def unused(*args):
        return -1

    out = ffi.new("vsag_agent_t**")
    for config in (ffi.NULL, b"{", b"[]", b'{"segment_events":-1}', b'{"model":1}'):
        check_error(lib.vsag_agent_create(config, unused, ffi.NULL, out), lib.VSAG_INVALID_ARGUMENT)
        assert out[0] == ffi.NULL
    check_error(lib.vsag_agent_create(b"{}", ffi.NULL, ffi.NULL, out), lib.VSAG_INVALID_ARGUMENT)
    check_error(lib.vsag_agent_create(b"{}", unused, ffi.NULL, ffi.NULL), lib.VSAG_INVALID_ARGUMENT)
    assert lib.vsag_agent_callback_tag(ffi.NULL) == 0
    lib.vsag_agent_destroy(ffi.NULL)


def test_native_oss_constructor(monkeypatch):
    monkeypatch.setenv("OSS_ACCESS_KEY_ID", "test-id")
    monkeypatch.setenv("OSS_ACCESS_KEY_SECRET", "test-secret")
    out = ffi.new("vsag_agent_t**")
    location = {"bucket": "test-bucket", "region": "cn-hangzhou"}
    for options in (
        {}, {"oss": None}, {"oss": {}}, {"oss": {"region": "cn-hangzhou"}},
        {"oss": dict(location, prefix=123)}, {"oss": dict(location, endpoint=[])},
        {"oss": location, "embed": True},  # No embedding callback.
    ):
        error = lib.vsag_agent_create_oss(json.dumps(options).encode(), ffi.NULL, ffi.NULL, out)
        check_error(error, lib.VSAG_INVALID_ARGUMENT)
        assert out[0] == ffi.NULL

    # A vector-only C client needs no host callback. Creation itself performs no network I/O.
    for config in (location, dict(location, endpoint=None)):
        options = json.dumps({"oss": config}).encode()
        assert lib.vsag_agent_create_oss(options, ffi.NULL, ffi.NULL, out) == ffi.NULL
        lib.vsag_agent_destroy(out[0])


def test_python_hands_off_location_without_credentials(monkeypatch):
    monkeypatch.setenv("OSS_ACCESS_KEY_ID", "test-id")
    monkeypatch.setenv("OSS_ACCESS_KEY_SECRET", "test-secret")
    monkeypatch.setenv("OSS_SESSION_TOKEN", "test-token")
    location = OSSConfig("test-bucket", "cn-hangzhou", "个人/记录/", "https://oss.example")
    with patch.object(lib, "vsag_agent_create_oss", wraps=lib.vsag_agent_create_oss) as create:
        agent = PersonAgent(oss=location)
        agent.wait_for_background()
    assert create.call_count == 1
    options = create.call_args.args[0]
    assert json.loads(options)["oss"] == {
        "bucket": "test-bucket", "region": "cn-hangzhou",
        "prefix": "个人/记录", "endpoint": "https://oss.example",
    }
    assert all(value not in options for value in (b"test-id", b"test-secret", b"test-token"))


def test_python_rejects_invalid_location_before_native_dispatch():
    with patch.object(lib, "vsag_agent_create_oss") as create:
        with pytest.raises(AgentInputError, match="OSSConfig"):
            PersonAgent(oss={"bucket": "test-bucket", "region": "cn-hangzhou"})
        create.assert_not_called()


def test_python_reports_outdated_native_library():
    with patch("pyvsag.agent._native.lib", object()):
        with pytest.raises(ImportError, match="libvsag_c"):
            PersonAgent(oss=OSSConfig("test-bucket", "cn-hangzhou"))


def test_agent_invalid_requests_do_not_reach_storage():
    callbacks = []

    @ffi.callback("vsag_agent_callback_fn")
    def unexpected(*args):
        callbacks.append(ffi.string(args[1]))
        return -1

    agent = ffi.new("vsag_agent_t**")
    assert lib.vsag_agent_create(b"{}", unexpected, ffi.NULL, agent) == ffi.NULL
    try:
        values = ffi.new("float[]", [1., 0.])
        result = ffi.new("char**")
        for request, data, rows, dim in (
            (ffi.NULL, ffi.NULL, 0, 0),
            (b"{", ffi.NULL, 0, 0),
            (b'{"op":"unknown"}', ffi.NULL, 0, 0),
            (b'{"op":"get","id":"x"}', values, 1, 2),
            (b'{"op":"list","offset":-1}', ffi.NULL, 0, 0),
            (b'{"op":"wait","timeout_ms":9223372036854775807}', ffi.NULL, 0, 0),
            (b'{"op":"search_vector"}', values, 2, 1),
            (b'{"op":"add_batch"}', ffi.NULL, 1, 2),
            (b'{"op":"add_batch"}', values, 2**63, 2),
            (b'{"op":"add_batch","ids":[]}', values, 1, 2),
            (b'{"op":"add_batch","texts":[null]}', values, 2, 1),
            (b'{"op":"add_batch","metadatas":[{}]}', values, 1, 2),
        ):
            error = lib.vsag_agent_call(agent[0], request, data, rows, dim, result)
            check_error(error, lib.VSAG_INVALID_ARGUMENT)
            assert result[0] == ffi.NULL
        assert not callbacks
    finally:
        lib.vsag_agent_destroy(agent[0])


@pytest.mark.parametrize("reply_mode", ["missing", "twice", "null", "failure"])
def test_agent_rejects_invalid_host_replies(reply_mode):
    @ffi.callback("vsag_agent_callback_fn")
    def callback(_, op, key, offset, data, length, reply, context):
        if reply_mode == "null":
            reply(context, ffi.NULL, 1, 0)
        elif reply_mode == "twice":
            reply(context, ffi.NULL, 0, 0)
            reply(context, ffi.NULL, 0, 0)
        elif reply_mode == "failure":
            reply(context, ffi.NULL, 0, 37)
            return -1
        return 0

    agent = ffi.new("vsag_agent_t**")
    assert lib.vsag_agent_create(b"{}", callback, ffi.NULL, agent) == ffi.NULL
    try:
        out = ffi.new("char**")
        error = lib.vsag_agent_call(agent[0], b'{"op":"list"}', ffi.NULL, 0, 0, out)
        check_error(error, lib.VSAG_AGENT_CALLBACK_ERROR, 37 if reply_mode == "failure" else 0)
        assert out[0] == ffi.NULL
    finally:
        lib.vsag_agent_destroy(agent[0])
