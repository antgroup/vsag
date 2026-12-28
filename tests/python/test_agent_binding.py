# Copyright 2026 the vsag project
# SPDX-License-Identifier: Apache-2.0

"""Check raw CFFI requests that the public Python adapter rejects before dispatch."""

import pytest

from pyvsag._lib import ffi, lib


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
