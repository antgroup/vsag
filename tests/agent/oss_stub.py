# Copyright 2026 the vsag project
# SPDX-License-Identifier: Apache-2.0

"""Loopback OSS server with independent verification of OSS V4 and V1 requests."""

import base64
import hashlib
import hmac
import os
import struct
import subprocess
import sys
from contextlib import contextmanager
from datetime import datetime
from email.utils import format_datetime, parsedate_to_datetime
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from threading import Lock, Thread
from urllib.parse import parse_qs, parse_qsl, quote, unquote, urlsplit


def signed(request, key):
    headers = {k.lower(): v.strip() for k, v in request.headers.items()}
    query = parse_qsl(urlsplit(request.path).query, keep_blank_values=True)
    if headers.get("authorization", "").startswith("OSS "):
        date = headers.get("date", "")
        try:
            if format_datetime(parsedate_to_datetime(date), usegmt=True) != date:
                return False
        except ValueError:
            return False
        fields = "".join(f"{k}:{v}\n" for k, v in sorted(headers.items()) if k.startswith("x-oss-"))
        resource = "/test-bucket/" + key
        # V1 signs only recognized subresources. This client uses AppendObject.
        subresources = sorted((k, v) for k, v in query if k in {"append", "position"})
        if subresources:
            resource += "?" + "&".join(f"{k}={v}" if v else k for k, v in subresources)
        message = "\n".join([request.command, headers.get("content-md5", ""),
                             headers.get("content-type", ""), date, fields + resource])
        signature = base64.b64encode(hmac.digest(b"test-secret", message.encode(), "sha1")).decode()
        return hmac.compare_digest(headers["authorization"], "OSS test-id:" + signature)

    timestamp = headers.get("x-oss-date", "")
    try:
        day = datetime.strptime(timestamp, "%Y%m%dT%H%M%SZ").strftime("%Y%m%d")
    except ValueError:
        return False
    if headers.get("x-oss-content-sha256") != "UNSIGNED-PAYLOAD":
        return False
    parameters = sorted(quote(k, safe="") + ("=" + quote(v, safe="") if v else "") for k, v in query)
    fields = "".join(f"{k}:{v}\n" for k, v in sorted(headers.items())
                     if k.startswith("x-oss-") or k in ("content-md5", "content-type"))
    canonical = "\n".join([request.command, "/test-bucket/" + quote(key), "&".join(parameters),
                           fields, "", "UNSIGNED-PAYLOAD"])
    scope = [day, "cn-hangzhou", "oss", "aliyun_v4_request"]
    algorithm = "OSS4-HMAC-SHA256"
    message = "\n".join([algorithm, timestamp, "/".join(scope),
                         hashlib.sha256(canonical.encode()).hexdigest()])
    signing_key = b"aliyun_v4test-secret"
    for section in scope:
        signing_key = hmac.digest(signing_key, section.encode(), "sha256")
    signature = hmac.digest(signing_key, message.encode(), "sha256").hex()
    expected = f"{algorithm} Credential=test-id/{'/'.join(scope)},Signature={signature}"
    return hmac.compare_digest(headers.get("authorization", ""), expected)


@contextmanager
def bucket(expected_token=None, *, intercept=None):
    """Allow tests to block or answer selected requests outside the bucket lock."""
    objects, requests, appendable = {}, [], set()
    failures = []
    lock = Lock()

    class Handler(BaseHTTPRequestHandler):
        def log_message(self, *args):
            pass

        def reply(self, status, body=b"", **headers):
            self.send_response(status)
            headers.setdefault("Content-Length", len(body))
            for name, value in headers.items():
                self.send_header(name, str(value))
            self.end_headers()
            if self.command != "HEAD":
                self.wfile.write(body)
            return True

        def error(self, status, code):
            return self.reply(status, f"<Error><Code>{code}</Code></Error>".encode())

        def serve(self):
            url = urlsplit(self.path)
            path = unquote(url.path)
            key = path[len("/test-bucket/"):]
            if (not path.startswith("/test-bucket/") or not signed(self, key)
                    or self.headers.get("x-oss-security-token") != expected_token):
                return self.error(403, "SignatureDoesNotMatch")
            data = self.rfile.read(int(self.headers.get("Content-Length", 0)))
            if "Content-MD5" in self.headers:
                if base64.b64decode(self.headers["Content-MD5"]) != hashlib.md5(data).digest():
                    return self.error(400, "BadDigest")
            with lock:
                requests.append((self.command, key, self.headers.get("Range")))
            if intercept:
                try:
                    if intercept(self, key, data):
                        return
                except Exception as exc:
                    failures.append(exc)
                    return self.error(500, "InternalError")
            with lock:
                self.dispatch(key, data, url.query)

        def dispatch(self, key, data, query):
            method = self.command
            span = self.headers.get("Range")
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
                if key.endswith("/raced-output"):
                    objects[key] = b"winner"
                if key in objects and self.headers.get("x-oss-forbid-overwrite") == "true":
                    return self.error(409, "FileAlreadyExists")
                if key.endswith("/ivf/corrupt.fbin"):
                    # Change a payload byte after PUT validation. Size and subsequent ETags agree.
                    data = data[:-1] + bytes([data[-1] ^ 1])
                if key.endswith("/ivf/truncated.fbin"):
                    data = data[:-1]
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
            tag = '"' + hashlib.md5(value).hexdigest() + '"'
            if self.headers.get("If-Match", tag) != tag:
                return self.error(412, "PreconditionFailed")
            headers = {} if key.endswith("/missing-etag") else {"ETag": tag}
            if not span or key.endswith("/ignored-range"):
                return self.reply(200, value, **headers)
            if self.headers.get("x-oss-range-behavior") != "standard":
                return self.error(400, "InvalidArgument")
            start, end = span[len("bytes="):].split("-")
            offset = int(start) if start else max(0, len(value) - int(end))
            stop = min(len(value), int(end) + 1) if start and end else len(value)
            if offset >= stop:
                return self.error(416, "InvalidRange")
            if key.endswith("/shard") and "If-Match" not in self.headers:
                return self.error(400, "MissingPrecondition")
            total = len(value) + int(key.endswith("/wrong-range"))
            headers["Content-Range"] = f"bytes {offset}-{stop - 1}/{total}"
            if key.endswith("/wrong-etag"):
                headers["ETag"] = '"other"'
            if key.endswith("/short-range"):
                stop -= 1
            return self.reply(206, value[offset:stop], **headers)

        do_GET = do_HEAD = do_PUT = do_POST = do_DELETE = serve

    with ThreadingHTTPServer(("127.0.0.1", 0), Handler) as server:
        worker = Thread(target=server.serve_forever, kwargs={"poll_interval": 0.01})
        worker.start()
        try:
            yield f"http://127.0.0.1:{server.server_port}", objects, requests
        finally:
            server.shutdown()
            worker.join()
            if failures:
                raise failures[0]


if __name__ == "__main__":
    env = dict(os.environ, OSS_ACCESS_KEY_ID="test-id", OSS_ACCESS_KEY_SECRET="test-secret",
               OSS_SESSION_TOKEN="test-token")
    with bucket("test-token") as (endpoint, objects, requests):
        prefix = "agents/茶 +%/ivf/"
        objects[prefix + "small.fbin"] = struct.pack("<II2f", 1, 2, 0, 0)
        objects[prefix + "large.fbin"] = struct.pack("<II6f", 3, 2, 4, 8, 8, 16, 12, 24)
        objects[prefix + "bad.fbin"] = struct.pack("<II2f", 2, 2, 0, 0)  # One row missing.
        subprocess.run([sys.argv[1], endpoint], env=env, check=True, timeout=30)
        assert ("GET", "agents/茶 +%/events", "bytes=-3") in requests
        assert sum(method == "POST" and key.endswith("/events") for method, key, _ in requests) == 3
        assert objects[prefix + "centroids.fbin"] == struct.pack("<II2f", 1, 2, 6, 12)
        reads = [span for method, key, span in requests
                 if method == "GET" and key == prefix + "large.fbin"]
        assert reads == ["bytes=0-7", "bytes=8-15", "bytes=16-23", "bytes=24-31"]
        assert ("PUT", prefix + "unpublished.fbin", None) not in requests
        assert prefix + "unpublished.fbin" not in objects
        assert len(objects[prefix + "truncated.fbin"]) == 15
        for key in ("corrupt.fbin", "short-range"):
            assert any(method == "GET" and name == prefix + key for method, name, _ in requests)
