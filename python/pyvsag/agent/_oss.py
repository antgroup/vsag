# Copyright 2026 The VSAG Authors. All Rights Reserved.
# Licensed under the Apache License, Version 2.0.

"""Alibaba Cloud OSS location for the native personal agent client."""

import re
from dataclasses import dataclass


@dataclass(frozen=True)
class OSSConfig:
    """OSS location. The native client reads credentials from the environment."""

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
