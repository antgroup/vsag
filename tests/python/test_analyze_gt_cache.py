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

"""Unit tests for ``pyvsag.analyze._gt_cache``."""

import os

import numpy as np

from pyvsag.analyze import _gt_cache
from pyvsag.analyze.readers import write_groundtruth


def test_cache_key_is_stable_and_sensitive_to_every_input():
    index = {"path": "/i", "size": 20, "mtime_ns": 0, "head_tail_sha256": "cc"}
    base = {"path": "/b", "size": 10, "mtime_ns": 1, "head_tail_sha256": "aa"}
    queries = {"path": "/q", "size": 4, "mtime_ns": 2, "head_tail_sha256": "bb"}
    options = {
        "index": index,
        "base": base,
        "queries": queries,
        "k": 10,
        "metric": "l2",
        "dtype": "float32",
        "max_queries": None,
    }
    key = _gt_cache.cache_key(**options)
    assert key == _gt_cache.cache_key(**dict(options))
    assert len(key) == 64
    assert _gt_cache.cache_key(**dict(options, k=20)) != key
    assert _gt_cache.cache_key(**dict(options, metric="ip")) != key
    assert _gt_cache.cache_key(**dict(options, dtype="int8")) != key
    assert _gt_cache.cache_key(**dict(options, max_queries=5)) != key
    assert _gt_cache.cache_key(**dict(options, queries={"sample": 5, "seed": 0})) != key
    changed_base = dict(base, mtime_ns=3)
    assert _gt_cache.cache_key(**dict(options, base=changed_base)) != key
    changed_index = dict(index, mtime_ns=4)
    assert _gt_cache.cache_key(**dict(options, index=changed_index)) != key


def test_fingerprint_hashes_whole_small_files(tmp_path):
    path = tmp_path / "data.bin"
    path.write_bytes(b"0123456789")
    first = _gt_cache.fingerprint(str(path))
    assert first["path"] == str(path.resolve())
    assert first["size"] == 10
    assert set(first) == {"path", "size", "mtime_ns", "head_tail_sha256"}
    path.write_bytes(b"012345678X")
    assert _gt_cache.fingerprint(str(path))["head_tail_sha256"] != first["head_tail_sha256"]


def test_cache_dir_precedence(tmp_path, monkeypatch):
    monkeypatch.setenv("PYVSAG_CACHE_DIR", str(tmp_path / "direct"))
    assert _gt_cache.cache_dir() == str(tmp_path / "direct")
    monkeypatch.delenv("PYVSAG_CACHE_DIR")
    monkeypatch.setenv("XDG_CACHE_HOME", str(tmp_path / "xdg"))
    assert _gt_cache.cache_dir() == os.path.join(str(tmp_path / "xdg"), "pyvsag", "gt")
    monkeypatch.delenv("XDG_CACHE_HOME")
    assert _gt_cache.cache_dir().endswith(os.path.join(".cache", "pyvsag", "gt"))


def test_store_load_round_trip_and_shape_check(tmp_path, monkeypatch, capsys):
    monkeypatch.setenv("PYVSAG_CACHE_DIR", str(tmp_path / "cache"))
    ids = np.array([[1, 2, 3], [4, 5, 6]], dtype=np.int64)
    distances = np.zeros((2, 3), dtype=np.float32)
    source = tmp_path / "source.gt"
    write_groundtruth(str(source), ids, distances)
    _gt_cache.store("key", str(source), "pyvsag analyze")
    assert (tmp_path / "cache" / "key.gt").is_file()
    loaded = _gt_cache.load("key", 2, 3, "pyvsag analyze")
    assert loaded is not None
    np.testing.assert_array_equal(loaded[0], ids)
    assert _gt_cache.load("key", 2, 5, "pyvsag analyze") is None
    assert "ignoring corrupt ground truth cache" in capsys.readouterr().err
    assert not (tmp_path / "cache" / "key.gt").exists()
    assert _gt_cache.load("key", 2, 3, "pyvsag analyze") is None


def test_store_skips_a_replaced_source(tmp_path, monkeypatch, capsys):
    cache = tmp_path / "cache"
    monkeypatch.setenv("PYVSAG_CACHE_DIR", str(cache))
    ids = np.array([[1, 2, 3]], dtype=np.int64)
    distances = np.zeros((1, 3), dtype=np.float32)
    source = tmp_path / "saved.gt"
    write_groundtruth(str(source), ids, distances)
    published = os.stat(str(source))
    # Another writer replaces the published name with an equal-shaped result.
    replacement = tmp_path / "other.gt"
    write_groundtruth(str(replacement), ids + 10, distances)
    os.replace(str(replacement), str(source))
    _gt_cache.store("key", str(source), "pyvsag analyze", expected=published)
    assert "was replaced after it was written" in capsys.readouterr().err
    assert not (cache / "key.gt").exists()
    assert [path.name for path in cache.iterdir()] == []
    _gt_cache.store("key", str(source), "pyvsag analyze", expected=os.stat(str(source)))
    np.testing.assert_array_equal(_gt_cache.load("key", 1, 3, "pyvsag analyze")[0], ids + 10)
