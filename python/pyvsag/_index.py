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

import json
import operator
import os
import secrets
import stat
import struct
import sys
import tempfile
from collections.abc import Mapping

import numpy as np

from ._lib import FILE_IO_PREFIX, ffi, lib

_DENSE_DTYPES = {
    # index dtype -> (numpy dtype name, description)
    "float32": ("float32", "numpy.float32"),
    "float16": ("float16", "numpy.float16"),
    "bfloat16": ("uint16", "numpy.uint16 (raw bfloat16 bits)"),
}

_FLOAT32 = np.dtype(np.float32)
_FLOAT16 = np.dtype(np.float16)
_MULTI_VECTOR_DTYPES = {
    "float32": (_FLOAT32, "numpy.float32"),
    "float16": (_FLOAT16, "numpy.float16"),
}
_MAX_ENCODED_PARAMETERS = 64
_INT64_MAX = (1 << 63) - 1
_INT64_MIN = -(1 << 63)
_UINT32_MAX = (1 << 32) - 1

# Keyed by constant name: ``lib`` opens libvsag_c lazily, so nothing reads it at import time.
_CREATE_ERRORS = {
    "VSAG_UNSUPPORTED_INDEX": "error type: UNSUPPORTED_INDEX",
    "VSAG_INVALID_ARGUMENT": "error type: invalid_parameter",
}


class VsagError(RuntimeError):
    """A native VSAG failure, with positive native code and public operation name."""

    def __init__(self, message, code, operation):
        super().__init__("%s failed (code %d): %s" % (operation, code, message))
        self.message = message
        self.code = int(code)
        self.operation = operation

    def __reduce__(self):
        # RuntimeError rebuilds from args alone, which holds only the formatted message.
        return self.__class__, (self.message, self.code, self.operation)


def _integer(value, name, minimum=0):
    value = operator.index(value)
    if value < minimum or value > _INT64_MAX:
        raise ValueError("%s is outside the int64 range" % name)
    return value


def _product(count, width):
    if count < 0 or width < 0 or (width and count > sys.maxsize // width):
        raise ValueError("array size product exceeds Python ssize range")
    return count * width


def _create_error_message(code):
    for name, message in _CREATE_ERRORS.items():
        if code == getattr(lib, name):
            return message
    return "error type: unexpectedError"


def _take_error(err):
    """Return (code, message) of a vsag_error_t* and release it; (0, "") for NULL."""
    if err == ffi.NULL:
        return lib.VSAG_SUCCESS, ""
    code = lib.vsag_error_code(err)
    message = ffi.string(lib.vsag_error_message(err)).decode("utf-8", "replace")
    lib.vsag_error_destroy(err)
    return code, message


def _check(err, operation, file_io=False):
    code, message = _take_error(err)
    if code != lib.VSAG_SUCCESS:
        if file_io and (message.startswith(FILE_IO_PREFIX) or code == lib.VSAG_MISSING_FILE):
            raise OSError("%s: %s" % (operation, message))
        raise VsagError(message, -int(code), operation)


def _check_argument(err, prefix):
    """Like _check, but report a rejected argument as ValueError, as pyvsag.eval does."""
    code, message = _take_error(err)
    if code != lib.VSAG_SUCCESS:
        error_type = ValueError if code == lib.VSAG_INVALID_ARGUMENT else RuntimeError
        raise error_type("%s: %s" % (prefix, message))


def _take_json(err, out, prefix):
    """Check a C API call that returned a JSON string in out[0] and parse it.

    The string is always released, including when it cannot be parsed.
    """
    _check_argument(err, prefix)
    text = out[0]
    if text == ffi.NULL:
        raise RuntimeError("%s: the library returned no JSON document" % prefix)
    try:
        return json.loads(ffi.string(text).decode("utf-8"))
    finally:
        lib.vsag_string_destroy(text)


def _positive_int(value, name):
    if isinstance(value, bool) or not isinstance(value, (int, np.integer)):
        raise TypeError("%s must be an integer, got %s" % (name, type(value).__name__))
    value = int(value)
    if value < 1:
        raise ValueError("%s must be at least 1" % name)
    return value


def _default_analyze_parameters(k):
    """Search parameters used by analyze when the caller passes none."""
    # HGraph rejects a parameter string without its own object holding a positive ef_search.
    return {"hgraph": {"ef_search": max(100, k)}}


def _is_path(value):
    return isinstance(value, (str, bytes, os.PathLike))


def _analyze_path(value, name):
    """Return an analyze path as a str, rejecting values that are not paths."""
    if not _is_path(value):
        raise TypeError("%s must be a filesystem path, got %s" % (name, type(value).__name__))
    return os.fsdecode(value)


def _merge_analyze_parameters(parameters, options):
    """Merge analyze paths into the search parameter JSON and return it as a str.

    Other keys, including other entries of the ``analyze`` object, are preserved. A path that
    ``parameters`` already sets raises ValueError instead of being silently overridden.
    """
    if parameters is None:
        merged = {}
    else:
        try:
            merged = json.loads(_parameters_to_json(parameters))
        except ValueError as error:
            raise ValueError("parameters must be a JSON object: %s" % error) from error
    if not isinstance(merged, Mapping):
        raise ValueError("parameters must be a JSON object")
    merged = dict(merged)
    analyze = merged.get("analyze")
    if analyze is None:
        analyze = {}
    elif isinstance(analyze, Mapping):
        analyze = dict(analyze)
    else:
        raise ValueError("parameters.analyze must be a JSON object")
    for name, value in options:
        if name in analyze:
            raise ValueError("parameters already set analyze.%s" % name)
        analyze[name] = value
    if analyze:
        merged["analyze"] = analyze
    return json.dumps(merged)


_DIRECTORY_FLAGS = os.O_RDONLY | getattr(os, "O_DIRECTORY", 0) | getattr(os, "O_CLOEXEC", 0)


def _exists(directory_fd, name):
    """Return whether ``name`` exists in ``directory_fd`` without following a symbolic link."""
    try:
        os.stat(name, dir_fd=directory_fd, follow_symlinks=False)
    except FileNotFoundError:
        return False
    return True


def _supports_hard_links(directory_fd, name):
    """Return whether ``name`` in ``directory_fd`` can be hard linked."""
    probe = name + ".link"
    try:
        os.link(name, probe, src_dir_fd=directory_fd, dst_dir_fd=directory_fd)
    except OSError:
        return False
    os.unlink(probe, dir_fd=directory_fd)
    return True


def _skip_save(report, reason):
    """Record why the ground truth was not saved."""
    skipped = report.setdefault("_analysis", {}).setdefault("skipped", {})
    skipped.setdefault("save_groundtruth_path", reason)


def _matching_identity(opened, protected):
    """Return the option whose recorded or current file is ``opened``, or ``None``.

    ``protected`` holds ``(option, path, stat_result_or_None)`` entries recorded when the
    arguments were validated. Both the recorded identity and the file the path names now are
    compared, so an input renamed onto an output name while the analysis runs is still found.
    """
    identity = (opened.st_dev, opened.st_ino)
    for option, path, recorded in protected:
        if recorded is not None and (recorded.st_dev, recorded.st_ino) == identity:
            return option
        try:
            current = os.stat(path)
        except OSError:
            continue
        if (current.st_dev, current.st_ino) == identity:
            return option
    return None


class _SaveDestination:
    """A ``save_groundtruth`` destination whose directory is pinned by an open descriptor.

    The directories of the path are resolved once, but not its last component, and the
    directory is opened at once. Staging, checks and publication all go through that
    descriptor, so a directory renamed or replaced by a link (for example to the directory of
    the index) after validation cannot redirect the write. ``os.replace`` on the last
    component replaces a symbolic or hard link itself and never writes through it. The
    parent is resolved with ``realpath`` before ``..`` is collapsed, so ``link/../name``
    follows the link like the command line alias check does.
    """

    def __init__(self, path):
        parent, name = os.path.split(os.fsdecode(path))
        if name in ("", os.curdir, os.pardir):
            raise ValueError("save_groundtruth must name a file: %s" % (path,))
        self.name = name
        self._protected = []
        # The identity of the ground truth once it is published, protected from later writes.
        self.published = None
        self._fd = None
        # Open the parent as given first: a missing component such as ``missing/..`` must fail
        # here, as opening the path would, instead of collapsing into another directory.
        self._fd = os.open(parent or os.curdir, _DIRECTORY_FLAGS)
        self.directory = os.path.realpath(parent or os.curdir)
        self.path = os.path.join(self.directory, name)
        opened = os.fstat(self._fd)
        try:
            resolved = os.stat(self.directory)
        except OSError:
            resolved = None
        if resolved is None or (opened.st_dev, opened.st_ino) != (
            resolved.st_dev,
            resolved.st_ino,
        ):
            self.close()
            raise ValueError("save_groundtruth directory changed while it was opened: %s" % (path,))

    def __fspath__(self):
        return self.path

    def __str__(self):
        return self.path

    def __del__(self):
        self.close()

    def close(self):
        fd, self._fd = getattr(self, "_fd", None), None
        if fd is not None:
            os.close(fd)

    def protect(self, option, path):
        """Never replace the file ``path`` names now, nor whatever it names at publication."""
        try:
            info = os.stat(path)
        except OSError:
            info = None
        self._protected.append((option, path, info))

    def check_regular(self):
        """Reject an existing destination that is not a regular file, such as a device node."""
        try:
            mode = os.stat(self.name, dir_fd=self._fd).st_mode
        except FileNotFoundError:
            return
        if not stat.S_ISREG(mode):
            raise ValueError("save_groundtruth must be a regular file: %s" % (self.path,))

    def reserve_staging(self):
        """Create the file the native writer fills before it replaces the destination.

        The file lives in a new private (mode 0700) directory next to the destination, so no
        other user can replace it while the analysis runs, and the final rename stays on one
        file system. The umask is never changed. Replacing an existing file starts from mode
        0600 and takes the destination's mode on publication; a new file is created with mode
        0666 under the process umask, which is the mode the destination would get anyway.
        """
        return _Staging(self)

    def publish(self, staging, rows, report):
        """Move the ground truth the analyzer wrote to ``staging`` onto the destination.

        The native writer truncates its output before it can fail, so it writes to the staging
        file instead of the destination. A missing or partial file leaves the destination
        unchanged and records the reason under ``_analysis.skipped.save_groundtruth_path``.
        """
        if not _is_saved_groundtruth(staging.fd, self.name, rows):
            skipped = report.setdefault("_analysis", {}).setdefault("skipped", {})
            skipped.setdefault(
                "save_groundtruth_path",
                "the analyzer did not write the ground truth (see the VSAG log); %s was left "
                "unchanged" % (self.path,),
            )
            return
        self.check_regular()
        # A free name is published with one atomic link that never replaces anything, so a
        # crash cannot strand a previous file; only an occupied name is moved aside below.
        try:
            os.link(self.name, self.name, src_dir_fd=staging.fd, dst_dir_fd=self._fd)
        except FileExistsError:
            pass
        except OSError as error:
            _skip_save(
                report,
                "%s could not be linked into place (%s), so it was left unchanged%s"
                % (self.path, error, self._keep_aside(staging, self.name, "groundtruth")),
            )
            return
        else:
            self.published = os.stat(self.name, dir_fd=staging.fd, follow_symlinks=False)
            return
        if not _supports_hard_links(staging.fd, self.name):
            # Without a no-replace primitive another file could be overwritten, so the
            # destination is left alone and the ground truth is kept beside it.
            _skip_save(
                report,
                "the file system of %s does not support hard links, so it was left unchanged%s"
                % (self.path, self._keep_aside(staging, self.name, "groundtruth")),
            )
            return
        # A protected file can be renamed onto the destination at any moment, so the current
        # entry is first moved into the private staging directory, where it can be checked
        # without racing, and the ground truth is then linked in without replacing anything.
        # The files the inputs name now are captured first: moving the destination aside can
        # leave a symbolic link to it dangling, which would hide that identity afterwards.
        current = []
        for option, path, _ in self._protected:
            try:
                current.append((option, path, os.stat(path)))
            except OSError:
                pass
        displaced = staging.displaced_name
        try:
            os.rename(self.name, displaced, src_dir_fd=self._fd, dst_dir_fd=staging.fd)
        except FileNotFoundError:
            displaced = None
        try:
            self._publish_moved(staging, displaced, report, self._protected + current)
        except BaseException:
            # A failure before the ground truth is linked must not lose the moved-aside file,
            # which staging cleanup would otherwise delete.
            if displaced is not None and _exists(staging.fd, displaced):
                self._restore(staging, displaced)
            raise

    def _publish_moved(self, staging, displaced, report, protected):
        """Check the moved-aside ``displaced`` file and link the ground truth in its place."""
        if displaced is not None:
            info = os.stat(displaced, dir_fd=staging.fd, follow_symlinks=False)
            option = _matching_identity(info, protected)
            reason = None
            if option is not None:
                reason = "%s now names the same file as %s" % (self.path, option)
            elif not (stat.S_ISREG(info.st_mode) or stat.S_ISLNK(info.st_mode)):
                reason = "save_groundtruth must be a regular file: %s" % (self.path,)
            if reason is not None:
                _skip_save(report, reason + self._restore(staging, displaced))
                return
            if stat.S_ISREG(info.st_mode):
                os.chmod(self.name, stat.S_IMODE(info.st_mode), dir_fd=staging.fd)
        try:
            os.link(self.name, self.name, src_dir_fd=staging.fd, dst_dir_fd=self._fd)
        except FileExistsError:
            # Another file took the name after it was moved aside; it is left in place.
            kept = "" if displaced is None else self._keep_aside(staging, displaced)
            _skip_save(
                report,
                "another file was created at %s; it was left unchanged%s" % (self.path, kept),
            )
            return
        except OSError:
            # A rename would replace whatever took the name, so both files are kept aside.
            kept = "" if displaced is None else self._keep_aside(staging, displaced)
            _skip_save(
                report,
                "%s could not be linked into place%s%s"
                % (self.path, self._keep_aside(staging, self.name, "groundtruth"), kept),
            )
            return
        self.published = os.stat(self.name, dir_fd=staging.fd, follow_symlinks=False)
        if displaced is not None:
            os.unlink(displaced, dir_fd=staging.fd)

    def _restore(self, staging, displaced):
        """Put the moved-aside file back; return a note when it had to be kept elsewhere."""
        try:
            os.link(
                displaced,
                self.name,
                src_dir_fd=staging.fd,
                dst_dir_fd=self._fd,
                follow_symlinks=False,
            )
        except FileExistsError:
            return "; it was left unchanged" + self._keep_aside(staging, displaced)
        except OSError:
            return "; it was left unchanged" + self._keep_aside(staging, displaced)
        os.unlink(displaced, dir_fd=staging.fd)
        return "; it was left unchanged"

    def _keep_aside(self, staging, staged, kind="displaced"):
        """Move a staged file next to the destination under a fresh name; describe where."""
        name = ".%s.%s.%s" % (self.name, secrets.token_hex(8), kind)
        os.rename(staged, name, src_dir_fd=staging.fd, dst_dir_fd=self._fd)
        what = "the ground truth" if kind == "groundtruth" else "the file previously at that name"
        return "; %s was kept as %s" % (what, os.path.join(self.directory, name))


class _Staging:
    """The private staging directory and file of a :class:`_SaveDestination`."""

    def __init__(self, destination):
        self._parent_fd = destination._fd
        self._name = destination.name
        for _ in range(100):
            directory = ".%s.%s.tmp" % (destination.name, secrets.token_hex(8))
            try:
                os.mkdir(directory, 0o700, dir_fd=self._parent_fd)
                break
            except FileExistsError:
                continue
        else:
            raise FileExistsError(
                "cannot create a staging directory in %s" % (destination.directory,)
            )
        self._directory = directory
        self.displaced_name = destination.name + ".displaced"
        self.fd = None
        try:
            self.fd = os.open(
                directory, _DIRECTORY_FLAGS | getattr(os, "O_NOFOLLOW", 0), dir_fd=self._parent_fd
            )
            # The unpublished file stays private only when it is to replace a regular file.
            try:
                existing = os.stat(destination.name, dir_fd=self._parent_fd, follow_symlinks=False)
                mode = 0o600 if stat.S_ISREG(existing.st_mode) else 0o666
            except FileNotFoundError:
                mode = 0o666
            flags = os.O_WRONLY | os.O_CREAT | os.O_EXCL | getattr(os, "O_CLOEXEC", 0)
            os.close(os.open(destination.name, flags, mode, dir_fd=self.fd))
        except BaseException:
            self.remove()
            raise
        # The native writer needs a path; if the directory is swapped while it runs, the write
        # misses the pinned staging file and publication finds nothing to publish.
        self.path = os.path.join(destination.directory, directory, destination.name)

    def remove(self):
        """Remove the staging file, if it is still there, and its private directory."""
        if self.fd is not None:
            try:
                os.unlink(self._name, dir_fd=self.fd)
            except FileNotFoundError:
                pass
            # A file moved aside by a publication that failed is never deleted.
            if _exists(self.fd, self.displaced_name):
                kept = ".%s.%s.displaced" % (self._name, secrets.token_hex(8))
                os.rename(
                    self.displaced_name, kept, src_dir_fd=self.fd, dst_dir_fd=self._parent_fd
                )
            os.close(self.fd)
            self.fd = None
        os.rmdir(self._directory, dir_fd=self._parent_fd)


def _is_saved_groundtruth(directory_fd, name, rows):
    """Return whether ``name`` in ``directory_fd`` holds a complete ``rows``-row ground truth."""
    try:
        fd = os.open(name, os.O_RDONLY | getattr(os, "O_CLOEXEC", 0), dir_fd=directory_fd)
    except FileNotFoundError:
        return False
    with os.fdopen(fd, "rb") as stream:
        size = os.fstat(stream.fileno()).st_size
        if size < 8:
            return False
        saved_rows, dim = struct.unpack("<II", stream.read(8))
    return saved_rows == rows and dim > 0 and size == 8 + 8 * saved_rows * dim
_MISSED_RECALL_KEYS = ("enable", "max_queries", "max_details")


#: The native analyzer caps both missed-recall counts at the uint32 range.
_MISSED_RECALL_MAX_COUNT = 2**32 - 1


def _missed_recall_option(value):
    """Return the ``analyze.missed_recall`` object of ``analyze``, or None for "do not run".

    ``None`` and ``False`` leave the option out, ``True`` enables attribution with the library
    defaults, and a mapping enables it while overriding ``enable``, ``max_queries`` or
    ``max_details``. Unknown keys, a non-boolean ``enable`` and non-integer or negative counts are
    rejected here so the error names the Python argument instead of the native parameter. Counts
    above ``2**32 - 1`` are capped there, as the native layer does.
    """
    if value is None or value is False:
        return None
    if value is True:
        return {"enable": True}
    if not isinstance(value, Mapping):
        raise TypeError(
            "missed_recall must be a bool or a mapping, got %s" % (type(value).__name__,)
        )
    option = {"enable": True}
    for key, item in value.items():
        if key not in _MISSED_RECALL_KEYS:
            raise ValueError(
                "missed_recall got an unknown key %r; expected one of %s"
                % (key, ", ".join(_MISSED_RECALL_KEYS))
            )
        if key == "enable":
            if not isinstance(item, bool):
                raise TypeError(
                    "missed_recall.enable must be a bool, got %s" % (type(item).__name__,)
                )
        else:
            if isinstance(item, bool) or not isinstance(item, (int, np.integer)):
                raise TypeError(
                    "missed_recall.%s must be an integer, got %s"
                    % (key, type(item).__name__)
                )
            item = int(item)
            if key == "max_queries" and item < 1:
                raise ValueError("missed_recall.max_queries must be at least 1")
            if key == "max_details" and item < 0:
                raise ValueError("missed_recall.max_details must not be negative")
            item = min(item, _MISSED_RECALL_MAX_COUNT)
        option[key] = item
    return option


def _write_dense_base(path, array):
    """Write a 2-D float32 matrix in the ``analyze.base_path`` dense layout."""
    array = np.ascontiguousarray(array)
    rows, dim = array.shape
    with open(path, "wb") as stream:
        np.array([rows, dim], dtype=np.uint32).tofile(stream)
        array.tofile(stream)


def _groundtruth_parts(groundtruth):
    """Split an ``(ids, distances)`` pair; an ids-only input yields distances=None."""
    if (
        isinstance(groundtruth, (tuple, list))
        and len(groundtruth) == 2
        and all(np.ndim(part) == 2 for part in groundtruth)
    ):
        return groundtruth[0], groundtruth[1]
    return groundtruth, None


def _write_groundtruth(path, ids, distances):
    """Write ids (and optional distances) in the ``analyze.groundtruth_path`` layout."""
    ids = _int_array(ids, np.int32, "groundtruth")
    if ids.ndim != 2:
        raise ValueError("groundtruth must be a 2-dimensional array of ids")
    rows, dim = ids.shape
    if distances is None:
        distances = np.zeros(ids.shape, dtype=np.float32)
    else:
        distances = np.asarray(distances)
        if distances.shape != ids.shape:
            raise ValueError(
                "groundtruth distances shape (%s) must equal the ids shape (%s)"
                % (distances.shape, ids.shape)
            )
        distances = np.ascontiguousarray(distances, dtype=np.float32)
    with open(path, "wb") as stream:
        np.array([rows, dim], dtype=np.uint32).tofile(stream)
        np.ascontiguousarray(ids, dtype=np.int32).tofile(stream)
        distances.tofile(stream)


def _int_array(values, dtype, name):
    """Convert to a contiguous integer array, rejecting input that would be altered."""
    array = np.asarray(values)
    if array.size == 0:
        return np.empty(array.shape, dtype=dtype)
    if array.dtype.kind not in "iu":
        raise ValueError("%s must be an integer array" % name)
    info = np.iinfo(dtype)
    if int(array.min()) < info.min or int(array.max()) > info.max:
        raise ValueError("%s has values outside the %s range" % (name, np.dtype(dtype).name))
    return np.ascontiguousarray(array, dtype=dtype)


def _json_default(obj):
    if isinstance(obj, Mapping):
        return dict(obj)
    raise TypeError("Object of type %s is not JSON serializable" % type(obj).__name__)


def _parameters_to_json(parameters):
    """Normalize a parameters argument to the JSON string the C ABI expects."""
    if type(parameters) is str:
        return parameters
    if isinstance(parameters, str):
        return str(parameters)
    if isinstance(parameters, Mapping):
        # Snapshot the caller's mapping immediately: later mutation must not change the index.
        source = parameters if type(parameters) is dict else dict(parameters)
        try:
            return json.dumps(source, default=_json_default)
        except TypeError as error:
            raise TypeError("parameters must be JSON serializable: %s" % error) from error
    raise TypeError(
        "parameters must be a JSON str or dict, got %s" % type(parameters).__name__
    )


def _parse_parameters(parameters):
    """Return a parameter JSON as a Mapping, or None when it is not a JSON object."""
    if isinstance(parameters, Mapping):
        return parameters
    try:
        parsed = json.loads(parameters)
    except (ValueError, TypeError):
        return None
    return parsed if isinstance(parsed, Mapping) else None


def _parse_dtype(parameters):
    parsed = _parse_parameters(parameters)
    dtype = parsed.get("dtype", "float32") if parsed is not None else "float32"
    return dtype if isinstance(dtype, str) else "float32"


#: Data type aliases the native index inspector accepts in a build parameter override.
_DTYPE_ALIASES = {"fp32": "float32", "float": "float32", "fp16": "float16", "bf16": "bfloat16"}


#: Index types whose analyzer reads ``analyze.groundtruth_path``.
_GROUNDTRUTH_READERS = frozenset(("hgraph",))


def _canonical_dtype(dtype):
    """Return the data type name the native index inspector resolves ``dtype`` to."""
    return _DTYPE_ALIASES.get(dtype, dtype)


def _routing_counts(parameters):
    """True if the parameters select IVF bucket routing, which yields bucket IDs, not k hits."""
    try:
        parsed = json.loads(parameters)
    except (ValueError, TypeError):
        return False
    if not isinstance(parsed, Mapping):
        return False
    ivf = parsed.get("ivf")
    if not isinstance(ivf, Mapping):
        return False
    return bool(ivf.get("disable_bucket_scan")) and "scan_buckets_count" in ivf


def _parse_dim(parameters):
    """Return the ``dim`` of a parameter JSON object, or None when it is not usable."""
    parsed = _parse_parameters(parameters)
    dim = parsed.get("dim") if parsed is not None else None
    if isinstance(dim, bool) or not isinstance(dim, (int, np.integer)):
        return None
    return int(dim) if dim > 0 else None


def _parse_name(parameters):
    """Return the index type a build parameter JSON records, or "" when it records none.

    The type is the top-level ``type`` entry, or ``index_param.type`` when the parameter nests
    its index settings.
    """
    parsed = _parse_parameters(parameters)
    if parsed is None:
        return ""
    name = parsed.get("type")
    if not isinstance(name, str) or not name:
        nested = parsed.get("index_param")
        name = nested.get("type") if isinstance(nested, Mapping) else None
    return name if isinstance(name, str) else ""


def _ptr(array, ctype="void*"):
    return ffi.cast(ctype, array.ctypes.data)


def _is_contiguous_1d(array):
    # numpy's own flag, so the validating path and the single-query fast path agree on one-element
    # views, whose stride is irrelevant.
    return array.flags.c_contiguous


def _int64_ids(ids, expected_size=None):
    array = _int_array(ids, np.int64, "ids")
    if array.ndim != 1:
        raise ValueError("ids must be 1-dimensional")
    if expected_size is not None and array.shape[0] != expected_size:
        raise ValueError(
            "ids length (%d) must equal num_elements (%d)" % (array.shape[0], expected_size)
        )
    return array


def _csr(index_pointers, indices, values):
    ptrs = _int_array(index_pointers, np.uint32, "index_pointers")
    idx = _int_array(indices, np.uint32, "indices")
    raw_values = np.asarray(values)
    if raw_values.dtype.kind == "c":
        raise ValueError("values must be real numbers")
    if raw_values.dtype.kind not in "biuf":
        try:
            raw_values = raw_values.astype(np.float64)
        except (TypeError, ValueError, OverflowError) as error:
            raise ValueError("values must be real numbers") from error
    with np.errstate(over="ignore", invalid="ignore"):
        vals = np.ascontiguousarray(raw_values, dtype=np.float32)
    if np.any(np.isfinite(raw_values) & ~np.isfinite(vals)):
        raise ValueError("values cannot be represented as float32")
    if ptrs.ndim != 1 or idx.ndim != 1 or vals.ndim != 1:
        raise ValueError("all inputs must be 1-dimensional")
    if ptrs.shape[0] < 1:
        raise ValueError("index_pointers length must be at least 1")
    if ptrs.shape[0] - 1 > _UINT32_MAX:
        raise ValueError("CSR row count exceeds uint32 range")
    nnz = int(ptrs[-1])
    if idx.shape[0] != nnz:
        raise ValueError(
            "Size of 'indices'(%d) must equal index_pointers[last](%d)" % (idx.shape[0], nnz)
        )
    if vals.shape[0] != nnz:
        raise ValueError(
            "Size of 'values'(%d) must equal index_pointers[last](%d)" % (vals.shape[0], nnz)
        )
    if ptrs[0] != 0:
        raise ValueError("index_pointers[0] must be 0")
    bad = np.nonzero(ptrs[1:] < ptrs[:-1])[0]
    if bad.size:
        i = int(bad[0]) + 1
        raise ValueError(
            "index_pointers[%d](%d) > index_pointers[%d](%d)" % (i - 1, ptrs[i - 1], i, ptrs[i])
        )
    return ptrs, idx, vals


def _multi_vector_offsets(offsets, total_tokens):
    arr = _int_array(offsets, np.uint64, "offsets")
    if arr.ndim != 1:
        raise ValueError("offsets must be 1-dimensional")
    if arr.shape[0] < 1:
        raise ValueError("offsets length must be at least 1")
    if int(arr[0]) != 0:
        raise ValueError("offsets[0] must be 0")
    bad = np.nonzero(arr[1:] < arr[:-1])[0]
    if bad.size:
        i = int(bad[0]) + 1
        raise ValueError(
            "offsets[%d](%d) > offsets[%d](%d)" % (i - 1, int(arr[i - 1]), i, int(arr[i]))
        )
    if int(arr[-1]) != total_tokens:
        raise ValueError(
            "offsets[-1] (%d) must equal total token count (%d)" % (int(arr[-1]), total_tokens)
        )
    if arr.shape[0] > 1:
        lengths = arr[1:] - arr[:-1]
        if int(lengths.max()) > _UINT32_MAX:
            raise ValueError("multi-vector document token count exceeds uint32 range")
    return arr


class MultiVectors:
    """Contiguous multi-vector documents represented as a 2-D token matrix plus offsets.

    Document ``i`` owns token rows ``vectors[offsets[i] : offsets[i + 1]]``.
    ``vectors`` must be a C-contiguous 2-D ``numpy.float32`` or ``numpy.float16`` matrix
    in native byte order with positive second dimension ``dim``. ``offsets`` is a 1-D
    non-decreasing integer array starting at ``0`` and ending at ``vectors.shape[0]``.
    """

    def __init__(self, vectors, offsets):
        arr = np.asarray(vectors)
        if arr.dtype != _FLOAT32 and arr.dtype != _FLOAT16:
            raise ValueError("vectors must be numpy.float32 or numpy.float16 array")
        if arr.ndim != 2:
            raise ValueError("vectors must be a 2-dimensional (num_tokens, dim) array")
        if not arr.flags.c_contiguous:
            raise ValueError("vectors must be contiguous in row-major order")
        if arr.shape[1] <= 0:
            raise ValueError("vectors second dimension (dim) must be positive")
        self._vectors = arr
        validated_offsets = _multi_vector_offsets(offsets, int(arr.shape[0])).copy()
        validated_offsets.setflags(write=False)
        self._offsets = validated_offsets

    @classmethod
    def from_list(cls, documents, *, dtype=None, dim=None):
        """Pack a sequence of 2-D per-document token matrices into one MultiVectors batch."""
        docs = list(documents)
        target_dtype = None
        if dtype is not None:
            target_dtype = np.dtype(dtype)
            if target_dtype != _FLOAT32 and target_dtype != _FLOAT16:
                raise ValueError("dtype must be numpy.float32 or numpy.float16")
        expected_dim = None if dim is None else _positive_int(dim, "dim")
        if not docs:
            if expected_dim is None:
                raise ValueError("dim must be provided when packing an empty document list")
            final_dtype = target_dtype if target_dtype is not None else _FLOAT32
            return cls(
                np.empty((0, expected_dim), dtype=final_dtype),
                np.zeros(1, dtype=np.uint64),
            )
        normalized = []
        offsets = np.empty(len(docs) + 1, dtype=np.uint64)
        offsets[0] = 0
        total = 0
        for idx, doc in enumerate(docs):
            if isinstance(doc, np.ndarray):
                arr = doc
                if target_dtype is None:
                    if arr.dtype != _FLOAT32 and arr.dtype != _FLOAT16:
                        raise ValueError(
                            "document %d must be numpy.float32 or numpy.float16 array" % idx
                        )
                    target_dtype = arr.dtype
                elif arr.dtype != target_dtype:
                    raise ValueError(
                        "document %d dtype (%s) does not match expected %s"
                        % (idx, arr.dtype, target_dtype)
                    )
            else:
                if target_dtype is None:
                    arr = np.asarray(doc)
                    if arr.dtype != _FLOAT32 and arr.dtype != _FLOAT16:
                        raise ValueError(
                            "document %d must be numpy.float32 or numpy.float16 array" % idx
                        )
                    target_dtype = arr.dtype
                else:
                    arr = np.asarray(doc, dtype=target_dtype)
            if arr.ndim != 2:
                raise ValueError(
                    "document %d must be a 2-dimensional (num_tokens, dim) array" % idx
                )
            if arr.shape[1] <= 0:
                raise ValueError("document %d second dimension (dim) must be positive" % idx)
            if expected_dim is None:
                expected_dim = int(arr.shape[1])
            elif int(arr.shape[1]) != expected_dim:
                raise ValueError(
                    "document %d second dimension (%d) must equal dim (%d)"
                    % (idx, int(arr.shape[1]), expected_dim)
                )
            count = int(arr.shape[0])
            if count > _UINT32_MAX:
                raise ValueError("document %d token count exceeds uint32 range" % idx)
            normalized.append(np.ascontiguousarray(arr, dtype=target_dtype))
            total += count
            offsets[idx + 1] = total
        if total == 0:
            packed = np.empty((0, expected_dim), dtype=target_dtype)
        else:
            packed = np.ascontiguousarray(np.concatenate(normalized, axis=0), dtype=target_dtype)
        return cls(packed, offsets)

    @property
    def vectors(self):
        return self._vectors

    @property
    def offsets(self):
        return self._offsets

    @property
    def num_documents(self):
        return int(self._offsets.shape[0] - 1)

    @property
    def num_tokens(self):
        return int(self._vectors.shape[0])

    @property
    def dim(self):
        return int(self._vectors.shape[1])

    @property
    def dtype(self):
        return self._vectors.dtype

    @property
    def lengths(self):
        return np.diff(self._offsets)

    def __len__(self):
        return self.num_documents

    def __getitem__(self, index):
        idx = operator.index(index)
        n = self.num_documents
        if idx < 0:
            idx += n
        if idx < 0 or idx >= n:
            raise IndexError("document index %d out of range for %d documents" % (index, n))
        start = int(self._offsets[idx])
        end = int(self._offsets[idx + 1])
        return self._vectors[start:end]


class _Dataset:
    """A vsag_dataset_t that borrows numpy buffers; it keeps them alive with the handle."""

    def __init__(self, num_elements, dim=None, ids=None, operation="dataset"):
        out = ffi.new("vsag_dataset_t**")
        _check(lib.vsag_dataset_create(out), operation)
        self.handle = ffi.gc(out[0], lib.vsag_dataset_destroy)
        self._keep = []
        self.operation = operation
        _check(lib.vsag_dataset_set_num_elements(self.handle, num_elements), operation)
        if dim is not None:
            _check(lib.vsag_dataset_set_dim(self.handle, dim), operation)
        if ids is not None:
            self._keep.append(ids)
            _check(lib.vsag_dataset_set_ids(self.handle, _ptr(ids, "int64_t*")), operation)

    def dense(self, array):
        self._keep.append(array)
        if array.dtype == np.float32:
            err = lib.vsag_dataset_set_float32_vectors(self.handle, _ptr(array, "float*"))
        else:
            err = lib.vsag_dataset_set_float16_vectors(self.handle, _ptr(array, "uint16_t*"))
        _check(err, self.operation)
        return self

    def sparse(self, ptrs, idx, vals):
        self._keep.extend((ptrs, idx, vals))
        err = lib.vsag_dataset_set_sparse_vectors(
            self.handle, _ptr(ptrs, "uint32_t*"), _ptr(idx, "uint32_t*"), _ptr(vals, "float*")
        )
        _check(err, self.operation)
        return self

    def multi_vector(self, offsets, vectors):
        self._keep.extend((offsets, vectors))
        if vectors.dtype == _FLOAT32:
            err = lib.vsag_dataset_set_float32_multi_vectors(
                self.handle,
                _ptr(offsets, "uint64_t*"),
                _ptr(vectors, "float*") if vectors.shape[0] > 0 else ffi.NULL,
            )
        elif vectors.dtype == _FLOAT16:
            err = lib.vsag_dataset_set_float16_multi_vectors(
                self.handle,
                _ptr(offsets, "uint64_t*"),
                _ptr(vectors, "uint16_t*") if vectors.shape[0] > 0 else ffi.NULL,
            )
        else:
            raise ValueError("vectors must be numpy.float32 or numpy.float16 array")
        _check(err, self.operation)
        return self


def _take_result(out):
    return ffi.gc(out[0], lib.vsag_search_result_destroy)


def _result_arrays(result, operation, maximum=None):
    if result is None:
        raise VsagError("core returned no search result", 2, operation)
    count = int(lib.vsag_search_result_count(result))
    if count < 0 or (maximum is not None and count > maximum):
        raise VsagError("core returned invalid search result size", 2, operation)
    _product(count, 8)
    if count and (lib.vsag_search_result_ids(result) == ffi.NULL or
                  lib.vsag_search_result_distances(result) == ffi.NULL):
        raise VsagError("core returned missing search result buffers", 2, operation)
    if count == 0:
        return np.empty(0, dtype=np.int64), np.empty(0, dtype=np.float32)
    ids = np.frombuffer(
        ffi.buffer(lib.vsag_search_result_ids(result), count * 8), dtype=np.int64
    ).copy()
    dists = np.frombuffer(
        ffi.buffer(lib.vsag_search_result_distances(result), count * 4), dtype=np.float32
    ).copy()
    return ids, dists


def _statistics(result):
    return ffi.string(lib.vsag_search_result_statistics(result)).decode("utf-8")


class Index:
    """Vector search index for efficient similarity search.

    Supported dense input types:
      - float32 indexes accept numpy.float32 vectors
      - float16 indexes accept numpy.float16 vectors
      - bfloat16 indexes accept numpy.uint16 arrays containing raw bfloat16 bits

    The methods are thread-safe in the same way as the underlying C++ index; the GIL is
    released while the C++ library runs.
    """

    def __init__(self, name, parameters):
        out = ffi.new("vsag_index_t**")
        self._parameters = _parameters_to_json(parameters)
        # Constructor failures keep the mainline legacy RuntimeError text (see #3296):
        # The C ABI rewrite deliberately left constructors out of the operation
        # contract that this PR adds for the search/write entry points.
        code, _ = _take_error(
            lib.vsag_index_create(name.encode(), self._parameters.encode(), out))
        if code != lib.VSAG_SUCCESS:
            raise RuntimeError(_create_error_message(code))
        self._handle = ffi.gc(out[0], lib.vsag_index_destroy)
        self._name = name
        # The caller's Mapping is read directly so dict input never costs a JSON round trip.
        self._dtype = _parse_dtype(parameters)
        self._dim = _parse_dim(parameters)
        self._encoded_parameters = {}
        self._routing_parameters = {}

    def _dense_kind(self, operation):
        kind = _DENSE_DTYPES.get(self._dtype)
        if kind is None:
            raise ValueError(
                "%s only supports indexes with dtype in [float32, float16, bfloat16]" % operation
            )
        return kind

    def _dense_array(self, array, operation, arg_name, expected_size=None, expected_dim=None):
        np_name, description = self._dense_kind(operation)
        array = np.asarray(array)
        # Comparing dtype objects also rejects non-native byte order, which dtype.name hides.
        if array.dtype != np.dtype(np_name):
            raise ValueError("%s must be %s array" % (arg_name, description))
        if expected_size is None:
            if array.ndim != 1:
                raise ValueError("%s must be 1-dimensional" % arg_name)
            if not _is_contiguous_1d(array):
                raise ValueError("%s must be contiguous" % arg_name)
            return array
        if array.ndim == 1:
            if not _is_contiguous_1d(array):
                raise ValueError("%s must be contiguous" % arg_name)
            size = array.shape[0]
        elif array.ndim == 2:
            if not array.flags.c_contiguous:
                raise ValueError("%s must be contiguous in row-major order" % arg_name)
            if expected_dim is not None and array.shape[1] != expected_dim:
                raise ValueError(
                    "%s second dimension (%d) must equal dim (%d)"
                    % (arg_name, array.shape[1], expected_dim)
                )
            size = array.shape[0] * array.shape[1]
        else:
            raise ValueError(
                "%s must be a 1-dimensional array or a 2-dimensional contiguous matrix"
                % arg_name
            )
        if size != expected_size:
            raise ValueError("%s size (%d) must equal %d" % (arg_name, size, expected_size))
        return array

    def _dense_dataset(self, operation, vectors, ids, num_elements, dim):
        num_elements = _integer(num_elements, "num_elements")
        dim = _integer(dim, "dim")
        size = _product(num_elements, dim)
        _product(size, np.dtype(self._dense_kind(operation)[0]).itemsize)
        array = self._dense_array(vectors, operation, "vectors", size, dim)
        ids = _int64_ids(ids, num_elements)
        return _Dataset(num_elements, dim, ids, operation).dense(array)

    @staticmethod
    def _sparse_dataset(index_pointers, indices, values, ids, operation):
        ptrs, idx, vals = _csr(index_pointers, indices, values)
        ids_arr = _int_array(ids, np.int64, "ids")
        if ids_arr.ndim != 1:
            raise ValueError("all inputs must be 1-dimensional")
        count = ptrs.shape[0] - 1
        if ids_arr.shape[0] != count:
            raise ValueError(
                "Length of 'ids'(%d) must match number of vectors(%d)" % (ids_arr.shape[0], count)
            )
        return _Dataset(count, None, ids_arr, operation).sparse(ptrs, idx, vals)

    @staticmethod
    def _bind(args, kwargs, dense, sparse):
        """Pick the dense or sparse overload from the argument names."""
        if "index_pointers" in kwargs:
            use_sparse = True
        elif len(dense) != len(sparse):
            use_sparse = len(args) + len(kwargs) == len(sparse)
        else:
            use_sparse = len(args) >= 3 and not isinstance(args[2], (int, np.integer))
            use_sparse = use_sparse or ("values" in kwargs)
        names = sparse if use_sparse else dense
        if len(args) > len(names):
            raise TypeError("too many positional arguments")
        bound = dict(zip(names, args))
        bound.update(kwargs)
        missing = [n for n in names if n not in bound]
        extra = [n for n in bound if n not in names]
        if missing or extra:
            raise TypeError("invalid arguments (missing %s, unexpected %s)" % (missing, extra))
        return names is sparse, [bound[n] for n in names]

    _DENSE_WRITE = ("vectors", "ids", "num_elements", "dim")
    _SPARSE_WRITE = ("index_pointers", "indices", "values", "ids")
    _MV_OBJ_WRITE = ("multi_vectors", "ids")
    _MV_RAW_WRITE = ("vectors", "offsets", "ids")

    def _is_multi_vector_index(self):
        return self._name.lower() in ("simq", "warp")

    def _multi_vector_kind(self, operation):
        kind = _MULTI_VECTOR_DTYPES.get(self._dtype)
        if kind is None:
            raise ValueError(
                "%s multi-vector input only supports indexes with dtype in [float32, float16]"
                % operation
            )
        return kind

    def _validate_multi_vectors(self, mv, operation):
        if not self._is_multi_vector_index():
            raise ValueError(
                "%s multi-vector input is only supported by multi-vector indexes (simq, warp), "
                "got %r" % (operation, self._name)
            )
        expected_dtype, description = self._multi_vector_kind(operation)
        vectors = np.asarray(mv.vectors)
        if vectors.dtype != expected_dtype:
            raise ValueError("vectors must be %s array" % description)
        if vectors.ndim != 2:
            raise ValueError("vectors must be a 2-dimensional (num_tokens, dim) array")
        if not vectors.flags.c_contiguous:
            raise ValueError("vectors must be contiguous in row-major order")
        dim = int(vectors.shape[1])
        if dim <= 0:
            raise ValueError("vectors second dimension (dim) must be positive")
        if self._dim is not None and dim != self._dim:
            raise ValueError(
                "vectors second dimension (%d) must equal dim (%d)" % (dim, self._dim)
            )
        offsets = _multi_vector_offsets(mv.offsets, int(vectors.shape[0])).copy()
        offsets.setflags(write=False)
        return vectors, offsets, int(offsets.shape[0] - 1), dim

    def _multi_vector_dataset(self, operation, mv, ids=None, *, single_query=False):
        vectors, offsets, num_documents, dim = self._validate_multi_vectors(mv, operation)
        if single_query and num_documents != 1:
            raise ValueError(
                "multi-vector query must contain exactly one document, got %d" % num_documents
            )
        ids_arr = None if ids is None else _int64_ids(ids, num_documents)
        return _Dataset(num_documents, dim, ids_arr, operation).multi_vector(
            offsets, vectors
        )

    @staticmethod
    def _bind_exact(args, kwargs, names):
        if len(args) > len(names):
            raise TypeError("too many positional arguments")
        bound = dict(zip(names, args))
        for k, v in kwargs.items():
            if k in bound:
                raise TypeError("got multiple values for argument %r" % k)
            bound[k] = v
        missing = [n for n in names if n not in bound]
        extra = [n for n in bound if n not in names]
        if missing or extra:
            raise TypeError("invalid arguments (missing %s, unexpected %s)" % (missing, extra))
        return [bound[n] for n in names]

    def _try_bind_multi_vector_write(self, args, kwargs, operation):
        has_mv_obj = (
            "multi_vectors" in kwargs
            or (len(args) >= 1 and isinstance(args[0], MultiVectors))
        )
        has_offsets = "offsets" in kwargs
        if has_mv_obj:
            mv, ids = self._bind_exact(args, kwargs, self._MV_OBJ_WRITE)
            if not isinstance(mv, MultiVectors):
                raise TypeError(
                    "multi_vectors must be a MultiVectors instance, got %s" % type(mv).__name__
                )
            return self._multi_vector_dataset(operation, mv, ids=ids)
        if has_offsets:
            vectors, offsets, ids = self._bind_exact(args, kwargs, self._MV_RAW_WRITE)
            mv = MultiVectors(vectors, offsets)
            return self._multi_vector_dataset(operation, mv, ids=ids)
        if self._is_multi_vector_index():
            total = len(args) + len(kwargs)
            if total == 2:
                mv, ids = self._bind_exact(args, kwargs, self._MV_OBJ_WRITE)
                if not isinstance(mv, MultiVectors):
                    raise TypeError(
                        "multi_vectors must be a MultiVectors instance, got %s" % type(mv).__name__
                    )
                return self._multi_vector_dataset(operation, mv, ids=ids)
            if total == 3:
                vectors, offsets, ids = self._bind_exact(args, kwargs, self._MV_RAW_WRITE)
                mv = MultiVectors(vectors, offsets)
                return self._multi_vector_dataset(operation, mv, ids=ids)
            raise TypeError(
                "SIMQ %s expects (multi_vectors, ids) or (vectors, offsets, ids)" % operation
            )
        return None

    def build(self, *args, **kwargs):
        """Build the index from dense, sparse CSR, or multi-vector documents.

        Dense:        build(vectors, ids, num_elements, dim)
        Sparse:       build(index_pointers, indices, values, ids)
        Multi-vector: build(multi_vectors, ids) or build(vectors, offsets, ids)
        Return the list of IDs that failed to insert; native failures raise VsagError.
        """
        dataset = self._try_bind_multi_vector_write(args, kwargs, "build")
        if dataset is None:
            is_sparse, values = self._bind(args, kwargs, self._DENSE_WRITE, self._SPARSE_WRITE)
            if is_sparse:
                dataset = self._sparse_dataset(*values, "build")
            else:
                dataset = self._dense_dataset("build", *values)
        return self._write(dataset, "build")

    def add(self, *args, **kwargs):
        """Add dense, CSR, or multi-vector documents; return failed IDs."""
        dataset = self._try_bind_multi_vector_write(args, kwargs, "add")
        if dataset is None:
            is_sparse, values = self._bind(args, kwargs, self._DENSE_WRITE, self._SPARSE_WRITE)
            if is_sparse:
                dataset = self._sparse_dataset(*values, "add")
            else:
                dataset = self._dense_dataset("add", *values)
        return self._write(dataset, "add")

    def _write(self, dataset, operation):
        out = ffi.new("vsag_id_list_t**")
        call = (lib.vsag_index_build_with_failed_ids if operation == "build"
                else lib.vsag_index_add_with_failed_ids)
        _check(call(self._handle, dataset.handle, out), operation)
        if out[0] == ffi.NULL:
            raise VsagError("core returned no failed-ID list", 2, operation)
        failed = ffi.gc(out[0], lib.vsag_id_list_destroy)
        count = int(lib.vsag_id_list_count(failed))
        _product(count, 8)
        if count == 0:
            return []
        data = lib.vsag_id_list_data(failed)
        if data == ffi.NULL:
            raise VsagError("core returned missing failed-ID data", 2, operation)
        return np.frombuffer(ffi.buffer(data, count * 8), dtype=np.int64).tolist()

    def remove(self, ids):
        """Remove ids from the index and return the number of removed vectors."""
        ids = _int_array(ids, np.int64, "ids")
        if ids.ndim != 1:
            raise ValueError("ids must be 1-dimensional")
        removed = ffi.new("uint64_t*")
        err = lib.vsag_index_remove(self._handle, _ptr(ids, "int64_t*"), ids.shape[0], removed)
        _check(err, "remove")
        return int(removed[0])

    _DENSE_KNN = ("vector", "k", "parameters")
    _SPARSE_KNN = ("index_pointers", "indices", "values", "k", "parameters")

    def _dense_knn(self, vector, k, parameters, operation):
        """Search one vector, preserving the native result count and failures."""
        vector = self._dense_array(vector, operation, "vector")
        k = _integer(k, "k", _INT64_MIN)
        dataset = _Dataset(1, vector.shape[0], operation=operation).dense(vector)
        out = ffi.new("vsag_search_result_t**")
        err = lib.vsag_index_knn_search(
            self._handle, dataset.handle, k, self._encode(parameters), ffi.NULL, out
        )
        result = _take_result(out) if out[0] != ffi.NULL else None
        _check(err, operation)
        ids, dists = _result_arrays(result, operation)
        return ids, dists, result

    def _encode(self, parameters):
        """UTF-8 encode a parameters string; callers pass the same few strings repeatedly."""
        if type(parameters) is not str:
            return _parameters_to_json(parameters).encode()
        encoded = self._encoded_parameters.get(parameters)
        if encoded is None:
            encoded = parameters.encode()
            if len(self._encoded_parameters) < _MAX_ENCODED_PARAMETERS:
                self._encoded_parameters[parameters] = encoded
        return encoded

    def _is_routing(self, parameters):
        """Bucket routing detection, memoized for the str parameters of the fast path."""
        if type(parameters) is not str:
            try:
                parameters = _parameters_to_json(parameters)
            except TypeError:
                return False
        cached = self._routing_parameters.get(parameters)
        if cached is None:
            cached = _routing_counts(parameters)
            if len(self._routing_parameters) < _MAX_ENCODED_PARAMETERS:
                self._routing_parameters[parameters] = cached
        return cached

    def _flat_knn(self, vector, k, parameters):
        """Single float32 query through the allocation-free C entry point."""
        k = _integer(k, "k")
        _product(k, 8)
        ids = np.empty(k, dtype=np.int64)
        dists = np.empty(k, dtype=np.float32)
        found = ffi.new("int64_t[1]")
        err = lib.vsag_index_knn_search_float32(
            self._handle,
            ffi.from_buffer("float[]", vector),
            1,
            vector.shape[0],
            k,
            self._encode(parameters),
            ffi.NULL,
            ffi.from_buffer("int64_t[]", ids, require_writable=True),
            ffi.from_buffer("float[]", dists, require_writable=True),
            found,
        )
        _check(err, "knn_search")
        count = int(found[0])
        if count < 0 or count > k:
            raise VsagError("core returned invalid search result size", 2, "knn_search")
        return ids[:count], dists[:count]

    _MV_OBJ_KNN = ("multi_vectors", "k", "parameters")
    _MV_RAW_KNN = ("vectors", "offsets", "k", "parameters")

    def _multi_vector_knn(self, mv, k, parameters, operation):
        dataset = self._multi_vector_dataset(operation, mv, single_query=True)
        k = _integer(k, "k", _INT64_MIN)
        out = ffi.new("vsag_search_result_t**")
        err = lib.vsag_index_knn_search(
            self._handle, dataset.handle, k, self._encode(parameters), ffi.NULL, out
        )
        result = _take_result(out) if out[0] != ffi.NULL else None
        _check(err, operation)
        ids, dists = _result_arrays(result, operation)
        return ids, dists, result

    def _try_bind_multi_vector_knn(self, args, kwargs, operation):
        has_mv_obj = (
            "multi_vectors" in kwargs
            or (len(args) >= 1 and isinstance(args[0], MultiVectors))
        )
        has_offsets = "offsets" in kwargs
        if has_mv_obj:
            mv, k, parameters = self._bind_exact(args, kwargs, self._MV_OBJ_KNN)
            if not isinstance(mv, MultiVectors):
                raise TypeError(
                    "multi_vectors must be a MultiVectors instance, got %s" % type(mv).__name__
                )
            return mv, k, parameters
        if has_offsets:
            vectors, offsets, k, parameters = self._bind_exact(args, kwargs, self._MV_RAW_KNN)
            return MultiVectors(vectors, offsets), k, parameters
        if self._is_multi_vector_index():
            query, k, parameters = self._bind_exact(args, kwargs, self._DENSE_KNN)
            if isinstance(query, MultiVectors):
                return query, k, parameters
            arr = np.asarray(query)
            if arr.ndim != 2:
                raise ValueError(
                    "multi-vector query must be a 2-dimensional (num_tokens, dim) array or "
                    "MultiVectors"
                )
            offsets = np.array([0, arr.shape[0]], dtype=np.uint64)
            return MultiVectors(arr, offsets), k, parameters
        return None

    def knn_search(self, *args, **kwargs):
        """k-nearest-neighbor search.

        Dense:        knn_search(vector, k, parameters) -> (ids, distances), shape (actual_count,)
        Sparse:       knn_search(index_pointers, indices, values, k, parameters)
        Multi-vector: knn_search(query_tokens, k, parameters),
                      knn_search(multi_vectors, k, parameters), or
                      knn_search(vectors=..., offsets=..., k=..., parameters=...)
        """
        if (
            len(args) == 3
            and not kwargs
            and self._dtype == "float32"
            and not self._is_multi_vector_index()
        ):
            # The common call, kept free of argument binding and re-validation.
            vector, k, parameters = args
            if (
                type(vector) is np.ndarray
                and vector.dtype == _FLOAT32
                and vector.ndim == 1
                and vector.shape[0] > 0
                and vector.flags.c_contiguous
                and type(k) is int
                and k > 0
                and type(parameters) is str
                # Bucket routing reports bucket IDs, whose count is scan_buckets_count rather
                # than k; the fixed k-wide flat ABI cannot represent that, so use the generic
                # path for every dtype and for the statistics variants alike.
                and not self._is_routing(parameters)
            ):
                return self._flat_knn(vector, k, parameters)
        mv_bound = self._try_bind_multi_vector_knn(args, kwargs, "knn_search")
        if mv_bound is not None:
            ids, dists, _ = self._multi_vector_knn(*mv_bound, "knn_search")
            return ids, dists
        is_sparse, values = self._bind(args, kwargs, self._DENSE_KNN, self._SPARSE_KNN)
        if is_sparse:
            return self._sparse_knn(*values, statistics=False)
        vector, k, parameters = values
        if (
            self._dtype == "float32"
            and _integer(k, "k", _INT64_MIN) > 0
            and not self._is_routing(parameters)
        ):
            array = self._dense_array(vector, "knn_search", "vector")
            if array.shape[0] > 0:
                return self._flat_knn(array, k, parameters)
        ids, dists, _ = self._dense_knn(vector, k, parameters, "knn_search")
        return ids, dists

    def knn_search_with_statistics(self, *args, **kwargs):
        """Same as knn_search, but also returns the statistics JSON of the search."""
        mv_bound = self._try_bind_multi_vector_knn(args, kwargs, "knn_search_with_statistics")
        if mv_bound is not None:
            ids, dists, result = self._multi_vector_knn(*mv_bound, "knn_search_with_statistics")
            return ids, dists, _statistics(result)
        is_sparse, values = self._bind(args, kwargs, self._DENSE_KNN, self._SPARSE_KNN)
        if is_sparse:
            return self._sparse_knn(*values, statistics=True)
        ids, dists, result = self._dense_knn(*values, "knn_search_with_statistics")
        return ids, dists, _statistics(result)

    def _sparse_knn(self, index_pointers, indices, values, k, parameters, statistics):
        ptrs, idx, vals = _csr(index_pointers, indices, values)
        k = _integer(k, "k")
        count = ptrs.shape[0] - 1
        _product(_product(count, k), 8)
        operation = "knn_search_with_statistics" if statistics else "knn_search"
        ids = np.full((count, k), -1, dtype=np.int64)
        dists = np.full((count, k), np.inf, dtype=np.float32)
        stats = []
        params = self._encode(parameters)
        for i in range(count):
            start, end = int(ptrs[i]), int(ptrs[i + 1])
            row_ptrs = np.array([0, end - start], dtype=np.uint32)
            dataset = _Dataset(1, operation=operation).sparse(row_ptrs, idx[start:end], vals[start:end])
            out = ffi.new("vsag_search_result_t**")
            err = lib.vsag_index_knn_search(self._handle, dataset.handle, k, params, ffi.NULL, out)
            result = _take_result(out) if out[0] != ffi.NULL else None
            _check(err, operation)
            if result is not None:
                found_ids, found_dists = _result_arrays(result, operation, k)
                n = found_ids.shape[0]
                ids[i, :n] = found_ids[:n]
                dists[i, :n] = found_dists[:n]
                if statistics:
                    stats.append(_statistics(result))
            else:
                raise VsagError("core returned no search result", 2, operation)
        if statistics:
            return ids, dists, stats
        return ids, dists

    def _range(self, point, threshold, parameters, operation):
        point = self._dense_array(point, operation, "point")
        dataset = _Dataset(1, point.shape[0], operation=operation).dense(point)
        out = ffi.new("vsag_search_result_t**")
        err = lib.vsag_index_range_search(
            self._handle, dataset.handle, float(threshold), -1, self._encode(parameters), ffi.NULL, out
        )
        result = _take_result(out) if out[0] != ffi.NULL else None
        _check(err, operation)
        return result

    def range_search(self, point, threshold, parameters):
        """Return (ids, distances) of all vectors within the distance threshold."""
        result = self._range(point, threshold, parameters, "range_search")
        return _result_arrays(result, "range_search")

    def range_search_with_statistics(self, point, threshold, parameters):
        """Same as range_search, but also returns the statistics JSON of the search."""
        result = self._range(point, threshold, parameters, "range_search_with_statistics")
        ids, dists = _result_arrays(result, "range_search_with_statistics")
        return ids, dists, _statistics(result)

    def calc_distances_by_id(self, query, ids):
        """Return the distances between the query and the vectors with the given ids."""
        query = np.ascontiguousarray(query, dtype=np.float32)
        ids = _int_array(ids, np.int64, "ids")
        if query.ndim != 1 or ids.ndim != 1:
            raise ValueError("query and ids must be 1-dimensional")
        if query.shape[0] == 0:
            raise VsagError("query must not be empty", 3, "calc_distances_by_id")
        dists = np.empty(ids.shape[0], dtype=np.float32)
        dataset = _Dataset(1, query.shape[0], operation="calc_distances_by_id").dense(query)
        err = lib.vsag_index_calc_distances_by_ids(
            self._handle, dataset.handle, _ptr(ids, "int64_t*"), ids.shape[0], _ptr(dists, "float*")
        )
        _check(err, "calc_distances_by_id")
        return dists

    cal_distance_by_id = calc_distances_by_id

    def get_num_elements(self):
        value = ffi.new("int64_t*")
        _check(lib.vsag_index_get_num_elements(self._handle, value), "get_num_elements")
        return int(value[0])

    def get_memory_usage(self):
        value = ffi.new("int64_t*")
        _check(lib.vsag_index_get_memory_usage(self._handle, value), "get_memory_usage")
        return int(value[0])

    def check_id_exist(self, id):
        exist = ffi.new("int32_t*")
        id = _integer(id, "id", _INT64_MIN)
        _check(lib.vsag_index_check_id_exist(self._handle, id, exist), "check_id_exist")
        return bool(exist[0])

    def get_min_max_id(self):
        """Return (min_id, max_id); native failures raise VsagError."""
        min_id, max_id = ffi.new("int64_t*"), ffi.new("int64_t*")
        _check(lib.vsag_index_get_min_max_id(self._handle, min_id, max_id), "get_min_max_id")
        return int(min_id[0]), int(max_id[0])

    def save(self, filename):
        """Save the index to a file."""
        _check(lib.vsag_index_serialize_file(self._handle, os.fsencode(filename)), "save", file_io=True)

    def load(self, filename):
        """Load the index from a file written by save."""
        _check(lib.vsag_index_deserialize_file(self._handle, os.fsencode(filename)), "load", file_io=True)

    def get_stats(self):
        """Return the static analysis of the index, rendered as a dict.

        The dict carries the index-specific metrics and an ``_analysis`` object describing the
        report (``analysis_type`` is ``"stats"``). Diagnosis supports HGraph indexes only; other
        indexes raise ``ValueError``.
        """
        self._require_diagnosis_support()
        out = ffi.new("char**")
        err = lib.vsag_index_get_stats(self._handle, out)
        return _take_json(err, out, "get_stats failed")

    def _require_diagnosis_support(self):
        if self._name.lower() != "hgraph":
            raise ValueError(
                "pyvsag diagnosis supports HGraph indexes only; this index is %s" % self._name
            )

    def supports(self, feature):
        """Return whether the index supports a named feature.

        ``feature`` is the C++ ``IndexFeature`` name without its ``SUPPORT_`` prefix, lowercased:
        for example ``"get_stats"``, ``"analyze_index_by_search"``, ``"knn_search"`` or
        ``"serialize_file"``. An unknown name raises ValueError. Diagnosis features
        (``"get_stats"`` and ``"analyze_index_by_search"``) are reported as unsupported for
        indexes other than HGraph.
        """
        if not isinstance(feature, str):
            raise TypeError("feature must be a str, got %s" % type(feature).__name__)
        supported = ffi.new("int32_t*")
        err = lib.vsag_index_check_feature(self._handle, feature.encode(), supported)
        _check_argument(err, "feature check failed")
        if feature in ("get_stats", "analyze_index_by_search"):
            return bool(supported[0]) and self._name.lower() == "hgraph"
        return bool(supported[0])

    def _analyze_query_dataset(self, queries):
        """Return (dataset, query count) for the dense queries of analyze."""
        np_name, description = self._dense_kind("analyze")
        array = np.asarray(queries)
        if array.dtype != np.dtype(np_name):
            raise ValueError("queries must be %s array" % description)
        if array.ndim != 2:
            raise ValueError("queries must be a 2-dimensional matrix")
        if array.strides != (array.itemsize * array.shape[1], array.itemsize):
            raise ValueError("queries must be contiguous in row-major order")
        dim = int(array.shape[1])
        if self._dim is not None and dim != self._dim:
            raise ValueError(
                "queries second dimension (%d) must equal dim (%d)" % (dim, self._dim)
            )
        count = int(array.shape[0])
        if count == 0:
            raise ValueError("queries must contain at least one vector")
        return _Dataset(count, dim).dense(array), count

    def _analyze_base_path(self, directory, base):
        """Return the base path for analyze, writing an in-memory base to `directory`."""
        if _is_path(base):
            return os.fsdecode(base)
        path = os.path.join(directory, "base.bin")
        array = np.asarray(base)
        if array.dtype != _FLOAT32:
            raise ValueError("base must be numpy.float32 array")
        if array.ndim != 2:
            raise ValueError("base must be a 2-dimensional matrix")
        _write_dense_base(path, array)
        return path

    def _analyze_groundtruth_path(self, directory, groundtruth, query_count, k):
        """Return the ground truth path for analyze, writing an in-memory ground truth.

        HGraph reads a ground truth file, so the file gets its header and size checked like an
        in-memory reference: a missing, truncated or mis-shaped file fails here instead of being
        skipped by the analyzer.
        """
        if _is_path(groundtruth):
            path = os.fsdecode(groundtruth)
            if self._name.lower() in _GROUNDTRUTH_READERS:
                from .analyze.readers import read_groundtruth_shape

                self._check_groundtruth_shape(read_groundtruth_shape(path), query_count, k)
            return path
        path = os.path.join(directory, "groundtruth.bin")
        ids, distances = _groundtruth_parts(groundtruth)
        ids = np.asarray(ids)
        if ids.ndim != 2:
            raise ValueError("groundtruth must be a 2-dimensional array of ids")
        self._check_groundtruth_shape(ids.shape, query_count, k)
        _write_groundtruth(path, ids, distances)
        return path

    def _check_groundtruth_shape(self, shape, query_count, k):
        """Check one ground truth row per query, wide enough for the analyzer to score ``k``."""
        rows, columns = shape
        if rows != query_count:
            raise ValueError(
                "groundtruth first dimension (%d) must equal the number of queries (%d)"
                % (rows, query_count)
            )
        if columns < k:
            raise ValueError(
                "groundtruth second dimension (%d) must be at least k (%d)" % (columns, k)
            )

    def analyze(
        self,
        queries,
        k,
        parameters=None,
        *,
        groundtruth=None,
        base=None,
        save_groundtruth=None,
        filter=None,
        missed_recall=None,
    ):
        """Analyze search quality against the index and return the report as a dict.

        Diagnosis supports HGraph indexes only; other indexes raise ``ValueError``.

        ``queries`` is a 2-D matrix of dense queries and ``k`` the number of neighbors kept per
        query. ``parameters`` holds the search parameters; None uses the HGraph defaults.

        ``groundtruth``, ``base`` and ``save_groundtruth`` are filesystem paths passed to the
        analyzer as ``analyze.groundtruth_path``, ``analyze.base_path`` and
        ``analyze.save_groundtruth_path``. ``groundtruth`` (ids, or an ``(ids, distances)`` pair)
        and ``base`` (dense float32 matrix) may instead be in-memory arrays, which are written to
        temporary files for the duration of the call. An ids-only ``groundtruth`` is stored with
        zero distances: recall is still measured, but the reported average distance is not
        meaningful.

        ``save_groundtruth`` is replaced only by a complete ground truth file, and must not be an
        existing non-regular file such as a device node or FIFO. If it is a symbolic link, the
        link itself is replaced and its target is never written. Its directory is opened when the
        call starts, so renaming it or replacing it with a link cannot redirect the write. When
        the analyzer does not write one, an existing file is left unchanged and the report names
        the reason under ``_analysis.skipped.save_groundtruth_path``.

        Filters are not supported yet: ``filter`` must be None.

        ``missed_recall`` turns on the per-query missed-recall attribution of HGraph, passed to
        the analyzer as ``analyze.missed_recall``: None or False leaves it out, True enables it
        with the library defaults (100 queries, 20 samples), and a mapping enables it with
        overrides for ``max_queries`` (positive int), ``max_details`` (non-negative int) and
        ``enable`` (bool). Unknown keys raise ValueError; values of the wrong type or out of
        range raise TypeError / ValueError. ``parameters`` that already set
        ``analyze.missed_recall`` cannot be combined with this argument.
        """
        self._require_diagnosis_support()
        if filter is not None:
            raise NotImplementedError("analyze does not support filters yet; pass filter=None")
        k = _positive_int(k, "k")
        missed_recall_option = _missed_recall_option(missed_recall)
        if parameters is None:
            parameters = _default_analyze_parameters(k)
        dataset, query_count = self._analyze_query_dataset(queries)
        options = []
        save_target = owned_target = staging = None
        with tempfile.TemporaryDirectory(prefix="vsag-analyze-") as directory:
            if base is not None:
                options.append(("base_path", self._analyze_base_path(directory, base)))
            if groundtruth is not None:
                groundtruth_path = self._analyze_groundtruth_path(
                    directory, groundtruth, query_count, k
                )
                options.append(("groundtruth_path", groundtruth_path))
            if missed_recall_option is not None:
                options.append(("missed_recall", missed_recall_option))
            params = _merge_analyze_parameters(parameters, options)
            if isinstance(save_groundtruth, _SaveDestination):
                save_target = save_groundtruth
            elif save_groundtruth is not None:
                save_target = owned_target = _SaveDestination(
                    _analyze_path(save_groundtruth, "save_groundtruth")
                )
            out = ffi.new("char**")
            try:
                if save_target is not None:
                    save_target.check_regular()
                    staging = save_target.reserve_staging()
                    params = _merge_analyze_parameters(
                        params, [("save_groundtruth_path", staging.path)]
                    )
                err = lib.vsag_index_analyze_by_search(
                    self._handle, dataset.handle, k, params.encode(), ffi.NULL, out
                )
                report = _take_json(err, out, "analyze failed")
                if staging is not None:
                    save_target.publish(staging, query_count, report)
            finally:
                if staging is not None:
                    staging.remove()
                if owned_target is not None:
                    owned_target.close()
        return report

    @classmethod
    def from_file(cls, path, build_parameter=None):
        """Reopen the HGraph index saved at ``path`` and return a new Index bound to it.

        Only HGraph index files can be loaded; other index types raise ``RuntimeError`` with a
        message naming the index type found in the file.

        The index name, dtype and dimension are read from the file metadata, so the loaded index
        validates input and searches like one created with ``Index(...)``. ``build_parameter``
        (str, dict or Mapping, or None) overrides the parameters recorded in the file; it is only
        required for files that do not record enough metadata to reopen themselves.

        A file without a usable footer cannot be inspected, so the name, dtype and dimension then
        come from ``build_parameter``: the name is its top-level ``type`` entry or
        ``index_param.type``. Without either, the name is empty and diagnosis operations reject
        the loaded index.
        """
        from .analyze._inspect import inspect_file

        parameters = None if build_parameter is None else _parameters_to_json(build_parameter)
        out = ffi.new("vsag_index_t**")
        err = lib.vsag_index_load_file(
            os.fsencode(path), ffi.NULL if parameters is None else parameters.encode(), out
        )
        _check_argument(err, "load failed")
        try:
            info = inspect_file(path)
        except (RuntimeError, ValueError):
            # Files written without a usable footer (or by older releases without the common
            # fields) cannot be inspected; the build parameter has to describe the index.
            info = {}
        name = info.get("index_name")
        dtype = info.get("data_type")
        dim = info.get("dim")
        # Fields the footer does not record come from the override, or else from the build
        # parameters the file itself carries (older files may record those but not the fields).
        source = parameters if parameters is not None else info.get("build_params")
        if source:
            if dtype is None:
                dtype = _parse_dtype(source)
            if dim is None:
                dim = _parse_dim(source)
            if not name:
                name = _parse_name(source)
        index = cls.__new__(cls)
        index._handle = ffi.gc(out[0], lib.vsag_index_destroy)
        index._name = name or ""
        index._parameters = (
            parameters if parameters is not None else (info.get("build_params") or "")
        )
        index._dtype = _canonical_dtype(dtype or "float32")
        index._dim = dim
        index._encoded_parameters = {}
        index._routing_parameters = {}
        return index
