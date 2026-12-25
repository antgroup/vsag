# Copyright 2026 The VSAG Authors. All Rights Reserved.
# Licensed under the Apache License, Version 2.0.

"""Alibaba Cloud OSS storage for personal agent data."""

import re
from dataclasses import dataclass


@dataclass(frozen=True)
class OSSConfig:
    """OSS location. Credentials come from the SDK's environment provider."""

    bucket: str
    region: str
    prefix: str = "vsag-person-agent"
    endpoint: str | None = None

    def __post_init__(self):
        if not isinstance(self.bucket, str) or not re.fullmatch(
            r"[a-z0-9][a-z0-9-]{1,61}[a-z0-9]", self.bucket
        ):
            raise ValueError("Invalid OSS bucket name")
        if not isinstance(self.region, str) or not re.fullmatch(r"[a-z0-9-]+", self.region):
            raise ValueError("Invalid OSS region")
        if self.endpoint is not None and (
            not isinstance(self.endpoint, str)
            or not re.fullmatch(r"(?:https?://)?[\w.-]+(?::\d+)?/?", self.endpoint)
        ):
            raise ValueError("Invalid OSS endpoint")
        if not isinstance(self.prefix, str) or not self.prefix.strip():
            raise ValueError("OSS prefix must be a non-empty relative path")
        prefix = self.prefix.rstrip("/")
        if "\\" in prefix or any(part.strip() in ("", ".", "..") for part in prefix.split("/")):
            raise ValueError("Invalid OSS prefix")
        object.__setattr__(self, "prefix", prefix)


class AppendConflict(RuntimeError):
    """The object changed length or a compactor replaced it with a non-appendable marker."""


class InvalidOffset(OSError):
    """An offset from a previous HEAD no longer exists in the object."""


class OSSStore:
    def __init__(self, config: OSSConfig):
        try:
            import alibabacloud_oss_v2 as oss
        except ImportError as exc:
            raise ImportError("Install pyvsag[agent] to use Alibaba Cloud OSS") from exc

        options = oss.config.load_default()
        options.credentials_provider = oss.credentials.EnvironmentVariableCredentialsProvider()
        options.region = config.region
        options.endpoint = config.endpoint
        self._sdk = oss
        self._client = oss.Client(options)
        self._config = config

    def _object(self, key):
        return {"bucket": self._config.bucket, "key": f"{self._config.prefix}/{key}"}

    def size(self, key: str) -> int | None:
        oss = self._sdk
        try:
            result = self._client.head_object(oss.HeadObjectRequest(**self._object(key)))
        except oss.exceptions.OperationError as exc:
            error = exc.unwrap()
            if not isinstance(error, oss.exceptions.ServiceError) or error.status_code != 404:
                raise
            if error.code == "NoSuchKey":
                return None
            # A bodyless HEAD can mask a missing bucket. GET supplies the OSS error code.
            if error.code not in ("BadErrorResponse", "", None):
                raise
            data = self.get(key)
            return None if data is None else len(data)
        if result.content_length is None or result.content_length < 0:
            raise OSError("Invalid OSS object length")
        return result.content_length

    def get(self, key: str, offset: int = 0) -> bytes | None:
        if offset < 0:
            raise ValueError("OSS offset must be non-negative")
        result = self._download(key, offset=offset)
        return None if result is None else result[0]

    def tail(self, key: str, length: int) -> tuple[bytes, int] | None:
        """Read exactly the last length bytes and the object size in one GET."""
        if type(length) is not int or length <= 0:
            raise ValueError("OSS tail length must be a positive integer")
        return self._download(key, suffix=length)

    def _download(self, key: str, *, offset=0, suffix=0) -> tuple[bytes, int] | None:
        oss = self._sdk
        request = oss.GetObjectRequest(**self._object(key))
        if offset or suffix:
            request.range_header = f"bytes=-{suffix}" if suffix else f"bytes={offset}-"
            request.range_behavior = "standard"
        try:
            result = self._client.get_object(request)
        except oss.exceptions.OperationError as exc:
            error = exc.unwrap()
            if isinstance(error, oss.exceptions.ServiceError) and error.code == "NoSuchKey":
                return None
            if offset and isinstance(error, oss.exceptions.ServiceError) and error.status_code == 416:
                raise InvalidOffset("OSS offset is no longer readable") from exc
            raise
        with result.body as body:
            if result.status_code != (206 if offset or suffix else 200):
                raise OSError("Unexpected OSS download status")
            if suffix and result.content_length is not None and result.content_length != suffix:
                raise OSError("Unexpected OSS suffix length")
            data = body.read()
        if result.content_length is not None and len(data) != result.content_length:
            raise OSError("Incomplete OSS download")
        if offset or suffix:
            match = re.fullmatch(r"bytes ([0-9]+)-([0-9]+)/([0-9]+)", result.content_range or "")
            if not match:
                raise OSError("Invalid OSS content range")
            first, last, total = map(int, match.groups())
            expected = total - suffix if suffix else offset
            if not data or first != expected or last != total - 1 or len(data) != total - first:
                raise OSError("Invalid OSS content range")
            return data, total
        return data, len(data)

    def append(self, key: str, position: int, data: bytes) -> None:
        oss = self._sdk
        request = oss.AppendObjectRequest(**self._object(key), position=position, body=data)
        try:
            result = self._client.append_object(request)
        except oss.exceptions.OperationError as exc:
            error = exc.unwrap()
            if isinstance(error, oss.exceptions.ServiceError) and error.code in (
                "PositionNotEqualToLength", "ObjectNotAppendable",
            ):
                raise AppendConflict("OSS append position or object type changed") from exc
            raise
        if result.next_position != position + len(data):
            raise OSError("Unexpected OSS append position")

    def put(self, key: str, data: bytes) -> None:
        self._client.put_object(self._sdk.PutObjectRequest(**self._object(key), body=data))

    def delete(self, key: str) -> None:
        oss = self._sdk
        try:
            self._client.delete_object(oss.DeleteObjectRequest(**self._object(key)))
        except oss.exceptions.OperationError as exc:
            error = exc.unwrap()
            if not isinstance(error, oss.exceptions.ServiceError) or error.code != "NoSuchKey":
                raise
