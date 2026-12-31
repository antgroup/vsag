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

"""Configuration for the opt-in AI analysis of ``pyvsag analyze``.

The configuration lives in ``$XDG_CONFIG_HOME/pyvsag/config.toml`` (default
``~/.config/pyvsag/config.toml``) in the ``[ai]`` table, and every key can be
overridden by a ``VSAG_AI_*`` environment variable.  ``OPENAI_*`` variables are
deliberately ignored.
"""

import ipaddress
import math
import os
import stat
from dataclasses import dataclass
from typing import Optional, Tuple
from urllib.parse import urlsplit

#: Environment variable overriding ``ai.base_url``.
ENV_BASE_URL = "VSAG_AI_BASE_URL"
#: Environment variable overriding ``ai.api_key``.
ENV_API_KEY = "VSAG_AI_API_KEY"
#: Environment variable overriding ``ai.model``.
ENV_MODEL = "VSAG_AI_MODEL"
#: Environment variable overriding ``ai.timeout``.
ENV_TIMEOUT = "VSAG_AI_TIMEOUT"

#: Default request timeout in seconds.
DEFAULT_TIMEOUT = 120.0



class AIConfigError(ValueError):
    """Raised when the AI configuration is missing or invalid."""


@dataclass(frozen=True)
class AIConfig:
    """Resolved AI configuration; see :func:`load_config`.

    ``base_url`` and ``model`` are ``None`` only when the config was loaded
    with ``require=False`` (used by ``--ai-dry-run``).
    """

    base_url: Optional[str]
    model: Optional[str]
    api_key: Optional[str] = None
    timeout: float = DEFAULT_TIMEOUT
    path: Optional[str] = None
    warnings: Tuple[str, ...] = ()

    def __repr__(self) -> str:
        key = "'***'" if self.api_key else repr(self.api_key)
        return (
            "AIConfig(base_url=%r, model=%r, api_key=%s, timeout=%r, path=%r, "
            "warnings=%r)"
            % (self.base_url, self.model, key, self.timeout, self.path, self.warnings)
        )


def config_path(environ=None) -> str:
    """Return the configuration file path, honoring ``XDG_CONFIG_HOME``."""
    environ = os.environ if environ is None else environ
    base = environ.get("XDG_CONFIG_HOME") or ""
    if not base:
        base = os.path.join(os.path.expanduser("~"), ".config")
    return os.path.join(base, "pyvsag", "config.toml")


def _load_toml(path: str, text: str) -> dict:
    try:
        import tomllib
    except ImportError:
        try:
            import tomli as tomllib
        except ImportError:
            raise AIConfigError(
                "reading %s requires tomli on Python older than 3.11; install it with "
                "pip install 'pyvsag[ai]'" % (path,)
            ) from None
    try:
        return tomllib.loads(text)
    except ValueError as error:
        raise AIConfigError("%s: invalid TOML: %s" % (path, error)) from None


def _string_value(name: str, value, source: str) -> Optional[str]:
    if value is None:
        return None
    if not isinstance(value, str):
        raise AIConfigError("%s must be a string in %s" % (name, source))
    return value


def _validate_base_url(value: str) -> None:
    if not value.strip():
        raise AIConfigError("base_url is empty")
    try:
        parts = urlsplit(value)
        port = parts.port
    except ValueError:
        raise AIConfigError("base_url is not a valid URL") from None
    del port
    if parts.scheme not in ("http", "https"):
        raise AIConfigError("base_url must use the http or https scheme")
    if not parts.hostname:
        raise AIConfigError("base_url must include a host")
    if parts.username is not None or parts.password is not None:
        raise AIConfigError("base_url must not include user information")
    if parts.query:
        raise AIConfigError("base_url must not include a query string")
    if parts.fragment:
        raise AIConfigError("base_url must not include a fragment")


def _validate_api_key(key: str) -> None:
    if not key:
        raise AIConfigError("api_key contains invalid characters")
    for ch in key:
        code = ord(ch)
        if code < 0x21 or code > 0x7E:
            raise AIConfigError("api_key contains invalid characters")


def _validate_timeout(value, source: str) -> float:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise AIConfigError("timeout must be a number (%s)" % (source,))
    number = float(value)
    if not math.isfinite(number) or number <= 0:
        raise AIConfigError("timeout must be a finite positive number (%s)" % (source,))
    return number


def is_loopback_host(host: Optional[str]) -> bool:
    """Return whether ``host`` names the local machine (``localhost`` or a loopback IP)."""
    host = (host or "").strip("[]").lower()
    if host == "localhost":
        return True
    try:
        return ipaddress.ip_address(host).is_loopback
    except ValueError:
        return False


def _looks_like_http(value: Optional[str]) -> bool:
    if not value:
        return False
    try:
        parts = urlsplit(value)
    except ValueError:
        return False
    return parts.scheme == "http" and not is_loopback_host(parts.hostname)


def _file_is_readable_by_others(path: str) -> bool:
    try:
        info = os.stat(path)
    except OSError:
        return False
    return stat.S_IMODE(info.st_mode) & 0o077 != 0


def load_config(environ=None, path=None, require=True) -> AIConfig:
    """Load the AI configuration from the config file and the environment.

    ``environ`` defaults to :data:`os.environ`; ``path`` defaults to
    :func:`config_path`.  With ``require=True`` a missing ``base_url`` or
    ``model`` raises :class:`AIConfigError`; with ``require=False`` the missing
    fields are ``None`` (used by ``--ai-dry-run``).
    """
    environ = os.environ if environ is None else environ
    path = config_path(environ) if path is None else path
    file_table = {}
    file_exists = os.path.isfile(path)
    if file_exists:
        try:
            with open(path, "r", encoding="utf-8") as stream:
                text = stream.read()
        except OSError as error:
            raise AIConfigError("cannot read %s: %s" % (path, error)) from None
        except UnicodeDecodeError:
            raise AIConfigError("%s is not valid UTF-8" % (path,)) from None
        parsed = _load_toml(path, text)
        table = parsed.get("ai")
        if table is None:
            table = {}
        if not isinstance(table, dict):
            raise AIConfigError("%s: [ai] must be a table" % (path,))
        file_table = table

    base_url = _string_value("base_url", file_table.get("base_url"), path)
    model = _string_value("model", file_table.get("model"), path)
    api_key = _string_value("api_key", file_table.get("api_key"), path)
    raw_timeout = file_table.get("timeout")
    if raw_timeout is not None:
        timeout = _validate_timeout(raw_timeout, path)
    else:
        timeout = DEFAULT_TIMEOUT

    if environ.get(ENV_BASE_URL):
        base_url = environ[ENV_BASE_URL]
    if environ.get(ENV_MODEL):
        model = environ[ENV_MODEL]
    if environ.get(ENV_API_KEY):
        api_key = environ[ENV_API_KEY]
    if environ.get(ENV_TIMEOUT):
        try:
            env_timeout = float(environ[ENV_TIMEOUT])
        except (TypeError, ValueError):
            raise AIConfigError("timeout must be a number (%s)" % (ENV_TIMEOUT,)) from None
        timeout = _validate_timeout(env_timeout, ENV_TIMEOUT)

    warnings = []
    has_file_key = "api_key" in file_table
    if has_file_key and _file_is_readable_by_others(path):
        warnings.append(
            "AI config file %s is readable by other users; restrict it with "
            "chmod 600 or use %s" % (path, ENV_API_KEY)
        )

    if base_url is not None:
        if not isinstance(base_url, str):
            raise AIConfigError("base_url must be a string")
        _validate_base_url(base_url)
        base_url = base_url.rstrip("/")
    if model is not None:
        if not isinstance(model, str):
            raise AIConfigError("model must be a string")
        if not model.strip():
            raise AIConfigError("model is empty")
    if api_key is not None:
        _validate_api_key(api_key)

    if api_key and _looks_like_http(base_url):
        warnings.append(
            "api_key is sent over unencrypted HTTP to %s" % (urlsplit(base_url).hostname,)
        )

    missing = []
    if not base_url:
        missing.append("base_url (%s or %s)" % ("ai.base_url in " + path, ENV_BASE_URL))
    if not model:
        missing.append("model (%s or %s)" % ("ai.model in " + path, ENV_MODEL))
    if missing and require:
        raise AIConfigError(
            "AI configuration is incomplete: missing %s; set it in %s or with %s / %s"
            % (", ".join(missing), path, ENV_BASE_URL, ENV_MODEL)
        )

    return AIConfig(
        base_url=base_url or None,
        model=model or None,
        api_key=api_key or None,
        timeout=timeout,
        path=path,
        warnings=tuple(warnings),
    )
