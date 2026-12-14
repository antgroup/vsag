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

"""Test native logging during the first pyvsag import in a fresh process."""

import os
import subprocess
import sys

import pytest


@pytest.mark.parametrize(
    "suppress_banner, log_level, shows_banner",
    [
        pytest.param(None, None, False, id="default"),
        pytest.param("0", None, True, id="opt-in"),
        pytest.param("1", "info", False, id="explicit-suppression"),
    ],
)
def test_import_banner(suppress_banner, log_level, shows_banner):
    env = os.environ.copy()
    for name, value in (
        ("VSAG_SUPPRESS_INIT_BANNER", suppress_banner),
        ("VSAG_LOG_LEVEL", log_level),
    ):
        if value is None:
            env.pop(name, None)
        else:
            env[name] = value

    result = subprocess.run(
        [
            sys.executable,
            "-c",
            "import os; "
            "before = os.environ.get('VSAG_SUPPRESS_INIT_BANNER'); "
            "import pyvsag; "
            "assert os.environ.get('VSAG_SUPPRESS_INIT_BANNER') == before",
        ],
        env=env,
        capture_output=True,
        text=True,
        timeout=30,
    )

    assert result.returncode == 0, result.stdout + result.stderr
    if shows_banner:
        assert "====vsag start init====" in result.stdout
        assert "====vsag init done====" in result.stdout
    else:
        assert result.stdout == ""
