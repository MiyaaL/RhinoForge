"""Locate and load the native backend without replacing the Python package."""
from __future__ import annotations

import ctypes
import glob
import hashlib
import importlib
import importlib.util
import json
import os
from pathlib import Path
import re
import stat
import sys
import types


_PACKAGE_METADATA = ("__file__", "__loader__", "__package__", "__path__", "__spec__")
_RPU_DEVICE_GLOB = "/dev/rpu*"
_MEM_DEVICE = "/dev/mem"
_PROC_SELF_MAPS = "/proc/self/maps"
_SHA256_HEX = frozenset("0123456789abcdef")
_SOURCE_OPS_IDENTITY = "rpu_ops_identity.json"
_SOURCE_OPS_HANDLES: list[ctypes.CDLL] = []


def device_nodes_accessible(
    *,
    rpu_paths: tuple[str, ...] | None = None,
    mem_path: str = _MEM_DEVICE,
    open_fn=None,
    close_fn=None,
) -> bool:
    """Return whether this process can open the device nodes required by Rhino Launch.

    The native SDK probes these nodes while its shared objects initialize.  A
    preflight here keeps a normal host-only ``import rpu_backend`` from entering
    that unsafe path.  The C++ allocator repeats the guard so direct PrivateUse1
    allocation also fails with an exception if access changes after import.
    """
    candidates = tuple(sorted(glob.glob(_RPU_DEVICE_GLOB))) if rpu_paths is None else rpu_paths
    if not candidates:
        return False
    open_fn = os.open if open_fn is None else open_fn
    close_fn = os.close if close_fn is None else close_fn
    flags = os.O_RDWR | getattr(os, "O_CLOEXEC", 0)
    opened: list[int] = []
    try:
        rpu_fd = None
        for path in candidates:
            try:
                rpu_fd = open_fn(path, flags)
            except OSError:
                continue
            opened.append(rpu_fd)
            break
        if rpu_fd is None:
            return False
        opened.append(open_fn(mem_path, flags))
        return True
    except OSError:
        return False
    finally:
        for fd in reversed(opened):
            close_fn(fd)


def find_shared_object(
    *,
    package_dir: str | None = None,
) -> str | None:
    """Return the backend from this package, including editable wheel paths."""
    if package_dir is not None:
        directories = [package_dir]
    else:
        directories = [os.path.dirname(__file__)]
        # scikit-build editable installs keep Python in the checkout and the
        # native library in site-packages; both belong to the package __path__.
        # Do not search unrelated sys.path entries or historical build trees.
        package = sys.modules.get(__package__)
        directories.extend(getattr(package, "__path__", ()))
    for directory in dict.fromkeys(directories):
        packaged = os.path.join(directory, "rpu_backend.so")
        if os.path.isfile(packaged):
            return packaged
    return None


def _load_extension(path: str, package_name: str) -> types.ModuleType:
    """Execute the extension and restore package metadata it may overwrite."""
    parent = sys.modules.get(package_name)
    parent_metadata = {}
    if parent is not None:
        parent_metadata = {
            name: getattr(parent, name)
            for name in _PACKAGE_METADATA
            if hasattr(parent, name)
        }

    spec = importlib.util.spec_from_file_location(package_name, path)
    if spec is None or spec.loader is None:
        raise ImportError(f"cannot create an import spec for RPU backend: {path}")
    extension = importlib.util.module_from_spec(spec)
    try:
        spec.loader.exec_module(extension)
    finally:
        if parent is not None:
            sys.modules[package_name] = parent
            for name, value in parent_metadata.items():
                setattr(parent, name, value)
    return extension


def _sha256_fd(descriptor: int) -> str:
    digest = hashlib.sha256()
    os.lseek(descriptor, 0, os.SEEK_SET)
    while chunk := os.read(descriptor, 1024 * 1024):
        digest.update(chunk)
    return digest.hexdigest()


def _decode_proc_maps_path(value: str) -> str:
    """Decode the octal escapes Linux uses for whitespace in maps paths."""

    return re.sub(
        r"\\([0-7]{3})",
        lambda match: chr(int(match.group(1), 8)),
        value,
    )


def _mapped_source_ops_libraries(
    maps_text: str,
) -> tuple[tuple[int, int, int, Path], ...]:
    mappings: set[tuple[int, int, int, Path]] = set()
    for line in maps_text.splitlines():
        fields = line.split(maxsplit=5)
        if len(fields) != 6 or not fields[5].startswith("/"):
            continue
        raw_path = _decode_proc_maps_path(fields[5])
        path = Path(raw_path.removesuffix(" (deleted)"))
        if not path.name.startswith("librpu_ops.so"):
            continue
        try:
            major_text, minor_text = fields[3].split(":", maxsplit=1)
            device_major = int(major_text, 16)
            device_minor = int(minor_text, 16)
            inode = int(fields[4])
        except (ValueError, TypeError) as exc:
            raise ImportError("cannot parse loaded rpu_ops identity from /proc/self/maps") from exc
        mappings.add((device_major, device_minor, inode, path))
    return tuple(sorted(mappings, key=lambda item: (item[0], item[1], item[2], str(item[3]))))


def _source_ops_requested() -> bool:
    raw = os.environ.get("RPU_SOURCE_OPS", "")
    # Both 0 and the legacy empty diagnostic selector disable source kernels.
    # A malformed non-empty value must still take the verified preload path so
    # an arbitrary DT_NEEDED candidate cannot enter the process before native
    # parsing rejects the selector.
    return raw not in {"", "0"}


def _source_ops_selection() -> tuple[str, str]:
    """Record the cold selector; Graph presets never select source kernels.

    The Wall shell runner supplies its default RPU_SOURCE_OPS=1 explicitly.
    Generic imports retain reference kernels when the variable is absent.
    """

    if "RPU_SOURCE_OPS" in os.environ:
        return os.environ["RPU_SOURCE_OPS"], "explicit"
    return "", "unset"


def _read_source_ops_identity(package_dir: Path) -> dict[str, object]:
    path = package_dir / _SOURCE_OPS_IDENTITY
    try:
        value = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError) as exc:
        raise ImportError(
            "source operators require the packaged rpu_ops identity; rebuild and reinstall"
        ) from exc
    if not isinstance(value, dict) or value.get("schema") != "rhinoforge-rpu-ops-identity-v1":
        raise ImportError("the packaged rpu_ops identity has an invalid schema")
    abi_version = value.get("abi_version")
    soname = value.get("soname")
    expected = value.get("sha256")
    if (
        not isinstance(abi_version, int)
        or isinstance(abi_version, bool)
        or abi_version <= 0
    ):
        raise ImportError("the packaged rpu_ops identity has an invalid ABI version")
    if soname != f"librpu_ops.so.{abi_version}":
        raise ImportError("the packaged rpu_ops identity has an invalid SONAME")
    if (not isinstance(expected, str) or len(expected) != 64 or
            any(character not in _SHA256_HEX for character in expected)):
        raise ImportError("the packaged rpu_ops identity has an invalid SHA256")
    return value


def _read_maps(path: str | os.PathLike[str]) -> tuple[tuple[int, int, int, Path], ...]:
    try:
        maps_text = Path(path).read_text(encoding="utf-8")
    except OSError as exc:
        raise ImportError("cannot read loaded-library identity from /proc/self/maps") from exc
    return _mapped_source_ops_libraries(maps_text)


def _open_verified_candidate(path: Path, expected: str) -> tuple[int, Path, os.stat_result]:
    try:
        resolved = path.resolve(strict=True)
        descriptor = os.open(
            resolved,
            os.O_RDONLY | getattr(os, "O_CLOEXEC", 0) | getattr(os, "O_NOFOLLOW", 0),
        )
    except OSError as exc:
        raise ImportError(f"cannot open selected rpu_ops library {str(path)!r}") from exc
    try:
        before = os.fstat(descriptor)
        if not stat.S_ISREG(before.st_mode):
            raise ImportError(f"selected rpu_ops library is not a regular file: {resolved}")
        actual = _sha256_fd(descriptor)
        after = os.fstat(descriptor)
        stable_fields = ("st_dev", "st_ino", "st_size", "st_mtime_ns", "st_ctime_ns")
        if any(getattr(before, field) != getattr(after, field) for field in stable_fields):
            raise ImportError(f"selected rpu_ops library changed while hashing: {resolved}")
        if actual != expected:
            raise ImportError(
                "selected rpu_ops library does not match rpu_backend.so: "
                f"expected {expected}, got {actual} from {resolved}"
            )
        return descriptor, resolved, after
    except BaseException:
        os.close(descriptor)
        raise


def _mapping_matches_stat(
    mapping: tuple[int, int, int, Path], info: os.stat_result
) -> bool:
    # Overlay filesystems may report the backing device in /proc/self/maps
    # while fstat reports the overlay device.  The mapped inode plus a fresh
    # stat of the decoded path still binds the pathname to the held fd and
    # detects atomic replacement.
    try:
        path_info = mapping[3].stat()
    except OSError:
        return False
    return (
        mapping[2] == info.st_ino
        and path_info.st_dev == info.st_dev
        and path_info.st_ino == info.st_ino
    )


def _candidate_paths(soname: str) -> tuple[Path, ...]:
    explicit = os.environ.get("RPU_OPS_LIBRARY")
    if explicit:
        return (Path(explicit),)
    candidates: list[Path] = []
    try:
        rpu_ops = importlib.import_module("rpu_ops")
        get_prefix = getattr(rpu_ops, "get_prefix", None)
        if callable(get_prefix):
            candidate = Path(get_prefix()) / "lib" / soname
            if candidate.is_file():
                candidates.append(candidate)
    except (ImportError, OSError, RuntimeError):
        # A missing or incomplete installation is reported below together
        # with any LD_LIBRARY_PATH candidates.  Never relax identity checks.
        pass
    for directory in os.environ.get("LD_LIBRARY_PATH", "").split(":"):
        if not directory:
            continue
        candidate = Path(directory) / soname
        if candidate.is_file() and candidate not in candidates:
            candidates.append(candidate)
    return tuple(candidates)


def _require_loaded_soname(soname: str, *, cdll_fn=None) -> None:
    """Require the preloaded object to advertise the sidecar's ELF SONAME."""

    no_load = getattr(os, "RTLD_NOLOAD", None)
    if no_load is None:
        raise ImportError("cannot verify the loaded rpu_ops SONAME on this platform")
    loader = ctypes.CDLL if cdll_fn is None else cdll_fn
    try:
        # RTLD_NOLOAD cannot add a new object.  It succeeds only when the
        # dynamic loader registered the verified fd under this exact SONAME.
        loader(soname, mode=no_load | getattr(os, "RTLD_NOW", 0))
    except OSError as exc:
        raise ImportError(
            f"verified rpu_ops library does not expose the pinned SONAME {soname!r}"
        ) from exc


def _source_ops_mapping_identity(
    maps_path: str | os.PathLike[str] = _PROC_SELF_MAPS,
) -> tuple[int, int, int]:
    """Return the unique mapped rpu_ops device/inode identity."""

    mappings = _read_maps(maps_path)
    if len(mappings) != 1:
        raise ImportError(
            "source operators require exactly one loaded librpu_ops build; "
            f"found {len(mappings)}"
        )
    device_major, device_minor, inode, _ = mappings[0]
    return device_major, device_minor, inode


def _preload_source_ops_library(
    package_dir: Path,
    *,
    maps_path: str | os.PathLike[str] = _PROC_SELF_MAPS,
    cdll_fn=None,
) -> dict[str, object]:
    """Verify and preload the exact linked rpu_ops inode before module init."""

    identity = _read_source_ops_identity(package_dir)
    expected = str(identity["sha256"])
    preexisting = _read_maps(maps_path)
    if preexisting:
        if len(preexisting) != 1:
            raise ImportError(
                "source operators require exactly one loaded librpu_ops build; "
                f"found {len(preexisting)}"
            )
        descriptor, resolved, info = _open_verified_candidate(preexisting[0][3], expected)
        try:
            if not _mapping_matches_stat(preexisting[0], info):
                raise ImportError("mapped rpu_ops path no longer names the loaded inode")
            _require_loaded_soname(str(identity["soname"]), cdll_fn=cdll_fn)
        finally:
            os.close(descriptor)
        return {**identity, "path": str(resolved)}

    candidates = _candidate_paths(str(identity["soname"]))
    if not candidates:
        raise ImportError(
            "cannot find the pinned rpu_ops SONAME in RPU_OPS_LIBRARY, the "
            "installed rpu-ops SDK, or LD_LIBRARY_PATH"
        )
    selected = None
    failures: list[str] = []
    for candidate in candidates:
        try:
            selected = _open_verified_candidate(candidate, expected)
            break
        except ImportError as exc:
            failures.append(str(exc))
    if selected is None:
        raise ImportError(
            "no rpu_ops candidate matches rpu_backend.so; " + "; ".join(failures)
        )
    descriptor, resolved, before = selected
    try:
        loader = ctypes.CDLL if cdll_fn is None else cdll_fn
        handle = loader(f"/proc/self/fd/{descriptor}", mode=ctypes.RTLD_GLOBAL)
        after = os.fstat(descriptor)
        stable_fields = ("st_dev", "st_ino", "st_size", "st_mtime_ns", "st_ctime_ns")
        if any(getattr(before, field) != getattr(after, field) for field in stable_fields):
            raise ImportError(f"selected rpu_ops library changed while loading: {resolved}")
        mapped = _read_maps(maps_path)
        if len(mapped) != 1 or not _mapping_matches_stat(mapped[0], after):
            raise ImportError("dynamic loader did not map the verified rpu_ops inode")
        _require_loaded_soname(str(identity["soname"]), cdll_fn=loader)
        _SOURCE_OPS_HANDLES.append(handle)
        return {**identity, "path": str(resolved)}
    finally:
        os.close(descriptor)


def load_cpp_extension(
    package_name: str = "rpu_backend",
) -> tuple[types.ModuleType, bool]:
    """Load the backend and install its public symbols in ``package._cpp_ext``."""
    effective_selector, selection_origin = _source_ops_selection()
    path = find_shared_object()
    extension = None
    source_ops_identity = None
    source_ops_mapping = None
    if path is not None and device_nodes_accessible():
        # A source-linked extension has a DT_NEEDED dependency on the exact
        # ABI build even when 0 or an empty selector chooses reference
        # kernels.  Preload and verify it whenever the build sidecar exists;
        # source requests without a sidecar still fail closed below.
        source_linked = (Path(path).parent / _SOURCE_OPS_IDENTITY).is_file()
        if _source_ops_requested() or source_linked:
            source_ops_identity = _preload_source_ops_library(Path(path).parent)
            source_ops_mapping = _source_ops_mapping_identity()
        extension = _load_extension(path, package_name)
        if source_ops_mapping is not None:
            loaded_mapping = _source_ops_mapping_identity()
            if loaded_mapping != source_ops_mapping:
                raise ImportError(
                    "loading rpu_backend.so changed the verified rpu_ops inode"
                )

    cpp_ext = types.ModuleType(f"{package_name}._cpp_ext")
    if extension is not None:
        # The public facade is synthetic, so retain the exact shared object
        # path that populated it for runtime provenance and diagnostics.
        cpp_ext.__file__ = str(Path(path).resolve())
        # Python lives in the checkout for editable installs, while this exact
        # native file lives in site-packages. Keep provenance tied to the load.
        cpp_ext._native_extension_path = str(Path(path).resolve())
        for name in dir(extension):
            if not name.startswith("_") or name in {
                "_source_vision_enabled",
                "_source_action_enabled",
                "_source_action_fusion_enabled",
                "_source_action_fusion_rtc_available",
                "_source_action_mxint8_available",
                "_source_action_mxint8_spm_available",
                "_source_action_rows_available",
                "_source_action_normalization_scale_available",
                "_source_action_prefix_enabled",
                "_source_embedding_enabled",
                "_source_causal_cache_enabled",
                "_source_lang_enabled",
                "_source_lang_selection",
                "_source_lang_selection_mask",
                "_source_lang_selected",
                "_source_lang_planar_available",
                "_source_lang_compact_qkv_available",
                "_source_vision_mxint8_available",
                "_source_vision_fp8_w8a8_available",
                "_source_lang_fp8_w8a8_available",
                "_wall_v1010_ready",
            }:
                setattr(cpp_ext, name, getattr(extension, name))
    if source_ops_identity is not None:
        cpp_ext._source_ops_loaded_identity = source_ops_identity
    cpp_ext._source_ops_effective_selector = effective_selector
    cpp_ext._source_ops_selection_origin = selection_origin

    sys.modules[cpp_ext.__name__] = cpp_ext
    parent = sys.modules.get(package_name)
    loaded = extension is not None
    if parent is not None:
        parent._cpp_ext = cpp_ext
        parent._cpp_loaded = loaded
    return cpp_ext, loaded


__all__ = ["device_nodes_accessible", "find_shared_object", "load_cpp_extension"]
