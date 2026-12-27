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

"""Ground-truth cache for the ``pyvsag analyze`` command line tool.

The exact ground truth computed from a base file depends on the index file
(ids are index labels), the base, the queries, the top-k and the index metric
and dtype, so it is cached as a standard ground truth file named after a
SHA-256 key under ``$PYVSAG_CACHE_DIR`` (or ``$XDG_CACHE_HOME/pyvsag/gt``, or
``~/.cache/pyvsag/gt``).

The index, base and query fingerprints are cheap on purpose: path, size, mtime
and the SHA-256 of the first and last 1 MiB (not a full-file hash), so rewrites
that change the edges or the metadata miss the cache while a byte edit in the
middle of a large file with a preserved mtime would not.
"""

import hashlib
import json
import os
import shutil
import sys
import tempfile

from .readers import read_groundtruth

#: Number of leading and trailing bytes hashed for a file fingerprint.
_HASH_BLOCK = 1024 * 1024

#: Version of the cache key payload; bumping it invalidates every entry. Version 4
#: keeps sampled queries in seeded random order instead of sorted row order.
_CACHE_VERSION = 4


def fingerprint(path):
    """Return the cache fingerprint of a dataset file."""
    info = os.stat(path)
    size = info.st_size
    digest = hashlib.sha256()
    with open(path, "rb") as handle:
        if size <= 2 * _HASH_BLOCK:
            digest.update(handle.read())
        else:
            digest.update(handle.read(_HASH_BLOCK))
            handle.seek(size - _HASH_BLOCK)
            digest.update(handle.read(_HASH_BLOCK))
    return {
        "path": os.path.realpath(path),
        "size": size,
        "mtime_ns": info.st_mtime_ns,
        "head_tail_sha256": digest.hexdigest(),
    }


def cache_key(*, index, base, queries, k, metric, dtype, max_queries, layouts=None):
    """Return the cache key (SHA-256 hex) of one ground-truth computation.

    ``index`` and ``base`` are file fingerprints, ``queries`` is a file
    fingerprint or ``{"sample": count, "seed": seed}`` for sampled queries.
    The index file is part of the key because the cached ground truth stores
    index labels, which are only meaningful for that index. ``layouts`` maps the
    base and query files to the layouts they were decoded with, since one file can
    decode differently under another layout.
    """
    payload = {
        "v": _CACHE_VERSION,
        "index": index,
        "base": base,
        "queries": queries,
        "k": int(k),
        "metric": metric,
        "dtype": dtype,
        "max_queries": max_queries,
        "layouts": layouts,
    }
    encoded = json.dumps(payload, sort_keys=True).encode("utf-8")
    return hashlib.sha256(encoded).hexdigest()


def cache_dir():
    """Return the directory that holds cached ground truth files."""
    override = os.environ.get("PYVSAG_CACHE_DIR")
    if override:
        return override
    base = os.environ.get("XDG_CACHE_HOME")
    if base:
        return os.path.join(base, "pyvsag", "gt")
    return os.path.join(os.path.expanduser("~"), ".cache", "pyvsag", "gt")


def _entry_path(key):
    return os.path.join(cache_dir(), key + ".gt")


def _remove(path):
    try:
        os.unlink(path)
    except OSError:
        pass


def load(key, rows, k, prog):
    """Return the cached ``(ids, distances)`` of ``rows`` queries and ``k``, or None.

    A missing entry returns None without a warning. A file that cannot be
    parsed, or whose shape does not hold ``rows`` queries with at least ``k``
    columns, is removed best-effort and reported as a warning before None is
    returned, so the caller recomputes the ground truth.
    """
    path = _entry_path(key)
    if not os.path.exists(path):
        return None
    try:
        ids, distances = read_groundtruth(path)
        if ids.shape[0] != rows or ids.shape[1] < k:
            raise ValueError(
                "shape (%d, %d) does not match %d queries with top-k %d"
                % (ids.shape[0], ids.shape[1], rows, k)
            )
    except FileNotFoundError:
        return None
    except (OSError, ValueError) as error:
        _remove(path)
        sys.stderr.write(
            "%s: warning: ignoring corrupt ground truth cache %s: %s\n" % (prog, path, error)
        )
        return None
    return ids, distances


def store(key, src_path, prog, expected=None):
    """Copy the ground truth file ``src_path`` into the cache atomically.

    The file is written under a temporary name in the cache directory and
    moved into place with :func:`os.replace`, so a reader never sees a partial
    entry. An unwritable cache directory is reported as a warning and otherwise
    ignored. With ``expected`` (an ``os.stat_result``), the opened file must be
    that file, so a path another writer replaced meanwhile is never cached.
    """
    directory = cache_dir()
    target = os.path.join(directory, key + ".gt")
    temp = None
    try:
        os.makedirs(directory, exist_ok=True)
        descriptor, temp = tempfile.mkstemp(
            prefix="." + key[:16] + ".", suffix=".tmp", dir=directory
        )
        with os.fdopen(descriptor, "wb") as out:
            with open(src_path, "rb") as source:
                opened = os.fstat(source.fileno())
                if expected is not None and (opened.st_dev, opened.st_ino) != (
                    expected.st_dev,
                    expected.st_ino,
                ):
                    sys.stderr.write(
                        "%s: warning: %s was replaced after it was written; not writing the "
                        "ground truth cache\n" % (prog, src_path)
                    )
                    return
                shutil.copyfileobj(source, out)
            out.flush()
            os.fsync(out.fileno())
        os.replace(temp, target)
        temp = None
    except OSError as error:
        sys.stderr.write(
            "%s: warning: cannot write the ground truth cache %s: %s\n" % (prog, target, error)
        )
    finally:
        if temp is not None:
            _remove(temp)
