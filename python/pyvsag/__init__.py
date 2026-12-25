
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

from pathlib import Path

from ._index import Index, MultiVectors, VsagError, _check
from ._lib import lib as _lib
from ._version import __version__

_LOG_LEVELS = {"off": "VSAG_LOG_OFF", "info": "VSAG_LOG_INFO", "debug": "VSAG_LOG_DEBUG"}


def _set_log_level(name):
    level = getattr(_lib, _LOG_LEVELS[name])
    _check(_lib.vsag_set_log_level(level), "set log level failed")


def set_logger_off():
    """Disable all logging output from the VSAG library."""
    _set_log_level("off")


def set_logger_info():
    """Set logger level to INFO. Only important information will be logged."""
    _set_log_level("info")


def set_logger_debug():
    """Set logger level to DEBUG. Detailed debug information will be logged."""
    _set_log_level("debug")


def get_skill_path() -> Path:
    """Return the directory containing the bundled ``vsag-usage`` AI agent skill (``SKILL.md``)."""
    pkg_dir = Path(__file__).resolve().parent
    candidates = (
        pkg_dir / "skills" / "vsag-usage",
        pkg_dir.parent.parent / "skills" / "vsag-usage",
    )
    for candidate in candidates:
        if (candidate / "SKILL.md").is_file():
            return candidate
    raise FileNotFoundError("pyvsag cannot find the bundled skills/vsag-usage/SKILL.md directory")


__all__ = [
    "Index",
    "MultiVectors",
    "VsagError",
    "set_logger_off",
    "set_logger_info",
    "set_logger_debug",
    "get_skill_path",
    "__version__",
]

