# Copyright 2026 the vsag project
# SPDX-License-Identifier: Apache-2.0

"""Run the native OSS transport test on loopback. If installed, use the Python SDK as signer oracle."""

import base64
import hashlib
import os
import subprocess
import sys
from contextlib import contextmanager
from datetime import datetime, timezone
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from threading import Lock, Thread
from urllib.parse import parse_qs, unquote, urlsplit

try:
    from alibabacloud_oss_v2.signer.v4 import SignerV4
    from alibabacloud_oss_v2.types import Credentials, HttpRequest, SigningContext
except ModuleNotFoundError:
    SignerV4 = None


def signed(request, key):
    headers = request.headers
    now = datetime.strptime(headers["x-oss-date"], "%Y%m%dT%H%M%SZ").replace(tzinfo=timezone.utc)
    token = headers.get("x-oss-security-token")
    if token not in ("test-token", None) or headers.get("x-oss-content-sha256") != "UNSIGNED-PAYLOAD":
        return False
    if not SignerV4:
        scope = now.strftime("%Y%m%d") + "/cn-hangzhou/oss/aliyun_v4_request"
        return headers["Authorization"].startswith(f"OSS4-HMAC-SHA256 Credential=test-id/{scope},")
    unsigned = HttpRequest(request.command, "http://127.0.0.1" + request.path, dict(headers.items()))
    del unsigned.headers["Authorization"]
    SignerV4().sign(SigningContext(
        product="oss", region="cn-hangzhou", bucket="test-bucket", key=key, request=unsigned,
        credentials=Credentials("test-id", "test-secret", token), signing_time=now,
    ))
    return unsigned.headers["Authorization"] == headers["Authorization"]


@contextmanager
def bucket(expected_token=None):
    objects, requests, appendable = {}, [], set()
    lock = Lock()

    class Handler(BaseHTTPRequestHandler):
        def log_message(self, *args):
            pass

        def reply(self, status, body=b"", **headers):
            self.send_response(status)
            self.send_header("Content-Length", str(len(body)))
            for name, value in headers.items():
                self.send_header(name, str(value))
            self.end_headers()
            if self.command != "HEAD":
                self.wfile.write(body)

        def error(self, status, code):
            self.reply(status, f"<Error><Code>{code}</Code></Error>".encode())

        def serve(self):
            url = urlsplit(self.path)
            path = unquote(url.path)
            key = path[len("/test-bucket/"):]
            if (not path.startswith("/test-bucket/") or not signed(self, key)
                    or (expected_token and self.headers.get("x-oss-security-token") != expected_token)):
                return self.error(403, "SignatureDoesNotMatch")
            data = self.rfile.read(int(self.headers.get("Content-Length", 0)))
            if "Content-MD5" in self.headers:
                if base64.b64decode(self.headers["Content-MD5"]) != hashlib.md5(data).digest():
                    return self.error(400, "BadDigest")
            with lock:
                self.dispatch(key, data, url.query)

        def dispatch(self, key, data, query):
            method = self.command
            span = self.headers.get("Range")
            requests.append((method, key, span))
            if key.endswith("/bad-bucket"):
                return self.error(404, "NoSuchBucket")
            if key.endswith("/denied"):
                return self.error(403, "AccessDenied")
            if key.endswith("/truncated"):
                self.send_response(200)
                self.send_header("Content-Length", "100")
                self.end_headers()
                self.wfile.write(b"incomplete")
                return
            if method == "PUT":
                objects[key] = data
                appendable.discard(key)
                return self.reply(200)
            if method == "DELETE":
                appendable.discard(key)
                if objects.pop(key, None) is None:
                    return self.error(404, "NoSuchKey")
                return self.reply(204)
            if method == "POST":
                prev = objects.get(key, b"")
                if key in objects and key not in appendable:
                    return self.error(409, "ObjectNotAppendable")
                if parse_qs(query, keep_blank_values=True) != {"append": [""], "position": [str(len(prev))]}:
                    return self.error(409, "PositionNotEqualToLength")
                objects[key] = prev + data
                appendable.add(key)
                if key.endswith("/missing-ack"):
                    return self.reply(200)
                if key.endswith("/duplicate-ack"):
                    return self.reply(200, **{"x-oss-next-append-position": len(objects[key]),
                                              "X-Oss-Next-Append-Position": 0})
                end = 0 if key.endswith("/bad-ack") else len(objects[key])
                return self.reply(200, **{"x-oss-next-append-position": end})
            if key not in objects:
                return self.error(404, "NoSuchKey")
            value = objects[key]
            if not span or key.endswith("/ignored-range"):
                return self.reply(200, value)
            if self.headers.get("x-oss-range-behavior") != "standard":
                return self.error(400, "InvalidArgument")
            start, end = span[len("bytes="):].split("-")
            offset = int(start) if start else max(0, len(value) - int(end))
            if offset >= len(value):
                return self.error(416, "InvalidRange")
            total = len(value) + int(key.endswith("/wrong-range"))
            content_range = f"bytes {offset}-{len(value) - 1}/{total}"
            return self.reply(206, value[offset:], **{"Content-Range": content_range})

        do_GET = do_HEAD = do_PUT = do_POST = do_DELETE = serve

    with ThreadingHTTPServer(("127.0.0.1", 0), Handler) as server:
        worker = Thread(target=server.serve_forever)
        worker.start()
        try:
            yield f"http://127.0.0.1:{server.server_port}", objects, requests
        finally:
            server.shutdown()
            worker.join()


if __name__ == "__main__":
    env = dict(os.environ, OSS_ACCESS_KEY_ID="test-id", OSS_ACCESS_KEY_SECRET="test-secret",
               OSS_SESSION_TOKEN="test-token")
    with bucket("test-token") as (endpoint, objects, requests):
        subprocess.run([sys.argv[1], endpoint], env=env, check=True, timeout=30)
        assert ("GET", "agents/茶 +%/events", "bytes=-3") in requests
        assert sum(method == "POST" and key.endswith("/events") for method, key, _ in requests) == 3
