"""Board-free selection tests for the optional source operator SDK."""
from pathlib import Path
import ctypes
import hashlib
import json
import os
import shutil
import subprocess
import sys
import types

import pytest

ROOT = Path(__file__).resolve().parents[1]


def _write_identity(package_dir: Path, library: Path, *, abi_version: int = 6):
    identity = {
        "schema": "rhinoforge-rpu-ops-identity-v1",
        "abi_version": abi_version,
        "soname": f"librpu_ops.so.{abi_version}",
        "sha256": hashlib.sha256(library.read_bytes()).hexdigest(),
    }
    package_dir.mkdir(exist_ok=True)
    (package_dir / "rpu_ops_identity.json").write_text(json.dumps(identity))
    return identity


def _maps_line(path: Path, info=None) -> str:
    info = path.stat() if info is None else info
    return (
        "7f000000-7f001000 r-xp 00000000 "
        f"{os.major(info.st_dev):x}:{os.minor(info.st_dev):x} "
        f"{info.st_ino} {path}\n"
    )


def test_native_loader_retains_internal_source_preflights(monkeypatch):
    import sys
    import types
    from rpu_backend import _native_loader as loader

    package = types.ModuleType("vision_loader_test")
    extension = types.ModuleType("vision_native_test")
    extension._source_vision_enabled = lambda: True
    extension._source_action_enabled = lambda: True
    extension._source_action_fusion_enabled = lambda: False
    extension._source_action_fusion_rtc_available = lambda: True
    extension._source_action_prefix_enabled = lambda: True
    extension._source_embedding_enabled = lambda: True
    extension._source_causal_cache_enabled = lambda: True
    extension._source_lang_enabled = lambda: True
    extension._source_lang_selection = lambda: 5
    extension._source_lang_selection_mask = lambda: 5
    extension._source_lang_selected = lambda name: name in {"rmsnorm", "qkv_zba"}
    extension._source_lang_planar_available = lambda: True
    extension._source_lang_compact_qkv_available = lambda: True
    extension._unrelated_private = object()
    monkeypatch.delenv("RPU_SOURCE_OPS", raising=False)
    monkeypatch.delenv("WALL_QWEN35_OPT", raising=False)
    monkeypatch.setitem(sys.modules, package.__name__, package)
    monkeypatch.setitem(sys.modules, package.__name__ + "._cpp_ext", None)
    monkeypatch.setattr(loader, "find_shared_object", lambda: "/unused/mock.so")
    monkeypatch.setattr(loader, "device_nodes_accessible", lambda: True)
    monkeypatch.setattr(loader, "_load_extension", lambda *args: extension)

    native, loaded = loader.load_cpp_extension(package.__name__)

    assert loaded and native._source_vision_enabled()
    assert native.__file__ == str(Path("/unused/mock.so").resolve())
    assert native._native_extension_path == str(Path("/unused/mock.so").resolve())
    assert native._source_action_enabled()
    assert native._source_action_fusion_enabled() is False
    assert native._source_action_fusion_rtc_available()
    assert native._source_action_prefix_enabled()
    assert native._source_embedding_enabled()
    assert native._source_causal_cache_enabled()
    assert native._source_lang_enabled()
    assert native._source_lang_selection() == 5
    assert native._source_lang_selection_mask() == 5
    assert native._source_lang_selected("qkv_zba")
    assert native._source_lang_planar_available()
    assert native._source_lang_compact_qkv_available()
    assert native._source_ops_effective_selector == ""
    assert native._source_ops_selection_origin == "unset"
    assert not hasattr(native, "_unrelated_private")
    assert not hasattr(package, "_source_vision_enabled")


@pytest.mark.parametrize("abi_version", [6, 7])
def test_native_loader_accepts_valid_source_ops_identity(tmp_path, abi_version):
    from rpu_backend import _native_loader as loader

    library = tmp_path / f"librpu_ops.so.{abi_version}"
    library.write_bytes(b"exact source operator build")
    package = tmp_path / "package"
    identity = _write_identity(package, library, abi_version=abi_version)

    assert loader._read_source_ops_identity(package) == identity


@pytest.mark.parametrize(
    ("replacement", "message"),
    [
        ({"schema": "wrong"}, "invalid schema"),
        ({"abi_version": 0}, "invalid ABI version"),
        ({"abi_version": True}, "invalid ABI version"),
        ({"soname": "librpu_ops.so.2"}, "invalid SONAME"),
        ({"sha256": "A" * 64}, "invalid SHA256"),
    ],
)
def test_native_loader_rejects_invalid_source_ops_identity(
    tmp_path, replacement, message
):
    from rpu_backend import _native_loader as loader

    library = tmp_path / "librpu_ops.so.6"
    library.write_bytes(b"pinned build")
    package = tmp_path / "package"
    identity = _write_identity(package, library)
    identity.update(replacement)
    (package / "rpu_ops_identity.json").write_text(json.dumps(identity))

    with pytest.raises(ImportError, match=message):
        loader._read_source_ops_identity(package)


@pytest.mark.parametrize(
    ("raw", "requested"),
    [
        (None, False),
        ("", False),
        ("0", False),
        ("1", True),
        (",,", True),
        (" \t,  ,", True),
        ("vision", True),
        ("embedding", True),
        ("causal_cache", True),
        (" vision , rmsnorm ", True),
        (",rmsnorm,", True),
    ],
)
def test_native_loader_normalizes_source_ops_request(monkeypatch, raw, requested):
    from rpu_backend import _native_loader as loader

    if raw is None:
        monkeypatch.delenv("RPU_SOURCE_OPS", raising=False)
    else:
        monkeypatch.setenv("RPU_SOURCE_OPS", raw)

    assert loader._source_ops_requested() is requested


@pytest.mark.parametrize(
    ("wall", "selector", "expected", "origin", "present"),
    [
        (None, None, "", "unset", False),
        ("1", None, "", "unset", False),
        ("true", None, "", "unset", False),
        ("0", None, "", "unset", False),
        ("false", None, "", "unset", False),
        ("1", "0", "0", "explicit", True),
        ("0", "1", "1", "explicit", True),
        ("1", "1", "1", "explicit", True),
        ("1", "", "", "explicit", True),
        ("1", "vision", "vision", "explicit", True),
    ],
)
def test_source_selection_is_independent_of_wall_opt(
    monkeypatch, wall, selector, expected, origin, present
):
    from rpu_backend import _native_loader as loader

    if wall is None:
        monkeypatch.delenv("WALL_QWEN35_OPT", raising=False)
    else:
        monkeypatch.setenv("WALL_QWEN35_OPT", wall)
    if selector is None:
        monkeypatch.delenv("RPU_SOURCE_OPS", raising=False)
    else:
        monkeypatch.setenv("RPU_SOURCE_OPS", selector)

    assert loader._source_ops_selection() == (expected, origin)
    assert ("RPU_SOURCE_OPS" in os.environ) is present
    if present:
        assert os.environ["RPU_SOURCE_OPS"] == expected


def test_native_loader_discovers_installed_rpu_ops_sdk(tmp_path, monkeypatch):
    from rpu_backend import _native_loader as loader

    sdk = tmp_path / "sdk"
    library = sdk / "lib" / "librpu_ops.so.6"
    library.parent.mkdir(parents=True)
    library.write_bytes(b"installed ABI6 SDK")
    monkeypatch.delenv("RPU_OPS_LIBRARY", raising=False)
    monkeypatch.delenv("LD_LIBRARY_PATH", raising=False)
    monkeypatch.setitem(
        sys.modules, "rpu_ops", types.SimpleNamespace(get_prefix=lambda: sdk)
    )

    assert loader._candidate_paths("librpu_ops.so.6") == (library,)


@pytest.mark.parametrize("selector", [None, "0"])
def test_source_linked_reference_arm_still_preloads_verified_dependency(
    tmp_path, monkeypatch, selector
):
    from rpu_backend import _native_loader as loader

    package = tmp_path / "rpu_backend"
    package.mkdir()
    extension_path = package / "rpu_backend.so"
    extension_path.write_bytes(b"mock extension")
    (package / "rpu_ops_identity.json").write_text("{}")
    extension = types.ModuleType("source_linked_reference_native")
    parent = types.ModuleType("source_linked_reference")
    identity = {"path": "/verified/librpu_ops.so.6", "sha256": "0" * 64}
    calls = []
    monkeypatch.setitem(sys.modules, parent.__name__, parent)
    monkeypatch.delenv("RPU_SOURCE_OPS", raising=False)
    if selector is not None:
        monkeypatch.setenv("RPU_SOURCE_OPS", selector)
    monkeypatch.setenv("WALL_QWEN35_OPT", "0")
    monkeypatch.setattr(loader, "find_shared_object", lambda: str(extension_path))
    monkeypatch.setattr(loader, "device_nodes_accessible", lambda: True)
    monkeypatch.setattr(
        loader,
        "_preload_source_ops_library",
        lambda package_dir: calls.append(("preload", package_dir)) or identity,
    )
    monkeypatch.setattr(
        loader,
        "_source_ops_mapping_identity",
        lambda: calls.append(("mapping",)) or (1, 2, 3),
    )
    monkeypatch.setattr(
        loader,
        "_load_extension",
        lambda *args: calls.append(("extension",)) or extension,
    )

    native, loaded = loader.load_cpp_extension(parent.__name__)

    assert loaded
    assert native._source_ops_loaded_identity is identity
    assert calls == [
        ("preload", package), ("mapping",), ("extension",), ("mapping",)
    ]


@pytest.mark.parametrize("selector", [None, "0"])
def test_reference_only_build_does_not_preload_when_disabled(
    tmp_path, monkeypatch, selector
):
    from rpu_backend import _native_loader as loader

    package = tmp_path / "rpu_backend"
    package.mkdir()
    extension_path = package / "rpu_backend.so"
    extension_path.write_bytes(b"mock extension")
    extension = types.ModuleType("reference_only_native")
    parent = types.ModuleType("reference_only")
    monkeypatch.setitem(sys.modules, parent.__name__, parent)
    monkeypatch.delenv("RPU_SOURCE_OPS", raising=False)
    if selector is not None:
        monkeypatch.setenv("RPU_SOURCE_OPS", selector)
    monkeypatch.setenv("WALL_QWEN35_OPT", "0")
    monkeypatch.setattr(loader, "find_shared_object", lambda: str(extension_path))
    monkeypatch.setattr(loader, "device_nodes_accessible", lambda: True)
    monkeypatch.setattr(
        loader,
        "_preload_source_ops_library",
        lambda package_dir: pytest.fail("reference-only build must not preload"),
    )
    monkeypatch.setattr(loader, "_load_extension", lambda *args: extension)

    native, loaded = loader.load_cpp_extension(parent.__name__)

    assert loaded
    assert not hasattr(native, "_source_ops_loaded_identity")


def test_native_loader_rejects_hash_mismatch_before_cdll(tmp_path, monkeypatch):
    from rpu_backend import _native_loader as loader

    pinned = tmp_path / "pinned" / "librpu_ops.so.6"
    pinned.parent.mkdir()
    pinned.write_bytes(b"pinned source operator build")
    package = tmp_path / "package"
    _write_identity(package, pinned)
    candidate = tmp_path / "selected" / "librpu_ops.so.6"
    candidate.parent.mkdir()
    candidate.write_bytes(b"different source operator build")
    maps = tmp_path / "maps"
    maps.write_text("")
    monkeypatch.setenv("RPU_OPS_LIBRARY", str(candidate))
    calls = []

    def unexpected_cdll(*args, **kwargs):
        calls.append((args, kwargs))
        raise AssertionError("ctypes.CDLL must not run for a hash mismatch")

    with pytest.raises(ImportError, match="no rpu_ops candidate matches"):
        loader._preload_source_ops_library(
            package, maps_path=maps, cdll_fn=unexpected_cdll
        )
    assert calls == []


@pytest.mark.parametrize("abi_version", [6, 7])
def test_native_loader_preloads_matching_candidate_and_checks_mapped_inode(
    tmp_path, monkeypatch, abi_version
):
    from rpu_backend import _native_loader as loader

    wrong_dir = tmp_path / "wrong"
    right_dir = tmp_path / "right"
    wrong_dir.mkdir()
    right_dir.mkdir()
    wrong = wrong_dir / f"librpu_ops.so.{abi_version}"
    right = right_dir / f"librpu_ops.so.{abi_version}"
    wrong.write_bytes(b"same ABI, wrong build")
    right.write_bytes(b"pinned source operator build")
    package = tmp_path / "package"
    identity = _write_identity(package, right, abi_version=abi_version)
    maps = tmp_path / "maps"
    maps.write_text("")
    monkeypatch.delenv("RPU_OPS_LIBRARY", raising=False)
    monkeypatch.setenv("LD_LIBRARY_PATH", f"{wrong_dir}:{right_dir}")
    retained = []
    monkeypatch.setattr(loader, "_SOURCE_OPS_HANDLES", retained)
    handle = object()
    calls = []

    soname_probe = object()

    def fake_cdll(name, *, mode):
        calls.append((name, mode))
        if name == identity["soname"]:
            assert mode == os.RTLD_NOLOAD | os.RTLD_NOW
            return soname_probe
        assert Path(name).read_bytes() == right.read_bytes()
        assert os.stat(name).st_ino == right.stat().st_ino
        maps.write_text(_maps_line(right))
        return handle

    loaded = loader._preload_source_ops_library(
        package, maps_path=maps, cdll_fn=fake_cdll
    )

    assert loaded == {**identity, "path": str(right.resolve())}
    assert calls[0][1] == ctypes.RTLD_GLOBAL
    assert calls[1] == (identity["soname"], os.RTLD_NOLOAD | os.RTLD_NOW)
    assert retained == [handle]


@pytest.mark.parametrize(
    ("abi_version", "actual_soname", "expect_success"),
    [
        (6, "librpu_ops.so.6", True),
        (7, "librpu_ops.so.7", True),
        (6, "librpu_ops.so.99", False),
    ],
)
def test_native_loader_checks_actual_soname(
    tmp_path, abi_version, actual_soname, expect_success
):
    compiler = shutil.which("cc")
    if compiler is None:
        pytest.skip("C compiler unavailable")
    source = tmp_path / "dummy_soname.c"
    source.write_text("int rpu_ops_test_symbol(void) { return 0; }\n")
    library = tmp_path / f"librpu_ops.so.{abi_version}"
    subprocess.run(
        [
            compiler,
            "-shared",
            "-fPIC",
            f"-Wl,-soname,{actual_soname}",
            str(source),
            "-o",
            str(library),
        ],
        check=True,
        capture_output=True,
        text=True,
    )
    package = tmp_path / "package"
    _write_identity(package, library, abi_version=abi_version)
    probe = f'''\
import importlib.util
import os
from pathlib import Path

spec = importlib.util.spec_from_file_location(
    "rpu_native_loader_soname_probe", {str(ROOT / "python/rpu_backend/_native_loader.py")!r}
)
loader = importlib.util.module_from_spec(spec)
spec.loader.exec_module(loader)
os.environ["RPU_OPS_LIBRARY"] = {str(library)!r}
expect_success = {expect_success!r}
try:
    loader._preload_source_ops_library(Path({str(package)!r}))
except ImportError as exc:
    if expect_success or "pinned SONAME" not in str(exc):
        raise
else:
    if not expect_success:
        raise SystemExit("wrong DT_SONAME was accepted")
'''
    result = subprocess.run(
        [sys.executable, "-c", probe], capture_output=True, text=True
    )
    assert result.returncode == 0, result.stdout + result.stderr


def test_native_loader_rejects_preexisting_wrong_library(tmp_path):
    from rpu_backend import _native_loader as loader

    pinned = tmp_path / "pinned" / "librpu_ops.so.6"
    pinned.parent.mkdir()
    pinned.write_bytes(b"pinned source operator build")
    package = tmp_path / "package"
    _write_identity(package, pinned)
    loaded = tmp_path / "loaded" / "librpu_ops.so.6"
    loaded.parent.mkdir()
    loaded.write_bytes(b"different build with the same ABI")
    maps = tmp_path / "maps"
    maps.write_text(_maps_line(loaded))

    with pytest.raises(ImportError, match="does not match rpu_backend.so"):
        loader._preload_source_ops_library(package, maps_path=maps)


def test_native_loader_rejects_preexisting_stale_path_inode(tmp_path):
    from rpu_backend import _native_loader as loader

    loaded = tmp_path / "librpu_ops.so.6"
    loaded.write_bytes(b"pinned source operator build")
    mapped_info = loaded.stat()
    package = tmp_path / "package"
    _write_identity(package, loaded)
    replacement = tmp_path / "replacement"
    replacement.write_bytes(loaded.read_bytes())
    replacement.replace(loaded)
    assert loaded.stat().st_ino != mapped_info.st_ino
    maps = tmp_path / "maps"
    maps.write_text(_maps_line(loaded, mapped_info))

    with pytest.raises(ImportError, match="no longer names the loaded inode"):
        loader._preload_source_ops_library(package, maps_path=maps)


@pytest.mark.parametrize("selector", ["vision", ",,", " \t"])
def test_native_loader_retains_preloaded_identity_binding(monkeypatch, selector):
    import sys
    import types
    from rpu_backend import _native_loader as loader

    package = types.ModuleType("source_identity_loader_test")
    extension = types.ModuleType("source_identity_native_test")
    identity = {
        "schema": "rhinoforge-rpu-ops-identity-v1",
        "abi_version": 6,
        "soname": "librpu_ops.so.6",
        "sha256": "0" * 64,
        "path": "/verified/librpu_ops.so.6",
    }
    order = []
    monkeypatch.setenv("RPU_SOURCE_OPS", selector)
    monkeypatch.setitem(sys.modules, package.__name__, package)
    monkeypatch.setattr(loader, "find_shared_object", lambda: "/package/rpu_backend.so")
    monkeypatch.setattr(loader, "device_nodes_accessible", lambda: True)
    monkeypatch.setattr(
        loader,
        "_preload_source_ops_library",
        lambda package_dir: order.append(("preload", package_dir)) or identity,
    )
    monkeypatch.setattr(
        loader,
        "_load_extension",
        lambda *args: order.append(("extension", args)) or extension,
    )
    monkeypatch.setattr(
        loader,
        "_source_ops_mapping_identity",
        lambda: order.append(("mapping",)) or (0x103, 0x15, 12345),
    )

    native, loaded = loader.load_cpp_extension(package.__name__)

    assert loaded
    assert native._source_ops_loaded_identity is identity
    assert order[0] == ("preload", Path("/package"))
    assert order[1] == ("mapping",)
    assert order[2][0] == "extension"
    assert order[3] == ("mapping",)


def test_native_loader_rejects_second_source_ops_inode_after_extension(monkeypatch):
    import sys
    import types
    from rpu_backend import _native_loader as loader

    package = types.ModuleType("source_double_load_test")
    extension = types.ModuleType("source_double_load_native_test")
    identity = {
        "schema": "rhinoforge-rpu-ops-identity-v1",
        "abi_version": 6,
        "soname": "librpu_ops.so.6",
        "sha256": "0" * 64,
        "path": "/verified/librpu_ops.so.6",
    }
    first = (0x103, 0x15, 12345, Path("/verified/librpu_ops.so.6"))
    second = (0x103, 0x15, 67890, Path("/other/librpu_ops.so.6"))
    mapping_snapshots = iter(((first,), (first, second)))
    extension_loaded = []
    monkeypatch.setenv("RPU_SOURCE_OPS", "vision")
    monkeypatch.setitem(sys.modules, package.__name__, package)
    monkeypatch.setattr(loader, "find_shared_object", lambda: "/package/rpu_backend.so")
    monkeypatch.setattr(loader, "device_nodes_accessible", lambda: True)
    monkeypatch.setattr(loader, "_preload_source_ops_library", lambda package_dir: identity)
    monkeypatch.setattr(
        loader,
        "_load_extension",
        lambda *args: extension_loaded.append(args) or extension,
    )
    monkeypatch.setattr(
        loader,
        "_read_maps",
        lambda path=loader._PROC_SELF_MAPS: next(mapping_snapshots),
    )

    with pytest.raises(
        ImportError, match="exactly one loaded librpu_ops build; found 2"
    ):
        loader.load_cpp_extension(package.__name__)
    assert extension_loaded


def test_native_source_preflight_bindings_match_frozen_configuration():
    bindings = (ROOT / "src/core/rpu_pybind.inc").read_text()

    for symbol, field in (
        ("_source_vision_enabled", "vision"),
        ("_source_action_enabled", "action"),
        ("_source_action_prefix_enabled", "action_prefix"),
        ("_source_embedding_enabled", "embedding"),
        ("_source_causal_cache_enabled", "causal_cache"),
        ("_source_lang_enabled", "lang"),
    ):
        expected = (
            f'm.def("{symbol}", []() {{\n'
            f"    return rpu_source_ops::configuration().{field};\n"
            "  });"
        )
        assert expected in bindings

    assert 'm.def("_source_lang_selection", []() {' in bindings
    assert 'm.def("_source_lang_selection_mask", []() {' in bindings
    assert 'm.def("_source_lang_selected", [](const std::string& selector) {' in bindings


def compile_and_run(tmp_path, source, sdk=False, defines=()):
    compiler = shutil.which("c++")
    if not compiler: pytest.skip("C++ compiler unavailable")
    args = [compiler, "-std=c++17", "-I", str(ROOT / "src/core")]
    if sdk:
        include = Path(os.environ.get("RPU_OPS_INCLUDE_DIR", ROOT.parent / "rpu_ops/include"))
        if not (include / "rpu_ops/kernel_abi.hpp").is_file():
            pytest.skip("rpu_ops headers unavailable; set RPU_OPS_INCLUDE_DIR")
        args += ["-DRPU_HAS_SOURCE_OPS=1", "-I", str(include)]
    args += [f"-D{define}" for define in defines]
    cpp = tmp_path / "test.cpp"; cpp.write_text(source)
    exe = tmp_path / "test"
    subprocess.run([*args, str(cpp), "-o", str(exe)], check=True, capture_output=True, text=True)
    env = dict(os.environ)
    env.pop("RPU_SOURCE_OPS", None)
    env.pop("RPU_QWEN35_LANG_SOURCE_OPS", None)
    env.pop("RPU_QWEN35_LANG_FUSION", None)
    env.pop("RPU_QWEN35_ACTION_FUSION", None)
    env.pop("RPU_WALL_OSS_FAST_REPLAY", None)
    subprocess.run([str(exe)], check=True, env=env, capture_output=True, text=True)


@pytest.mark.parametrize(("source", "subset", "fusion", "valid"), [
    ("1", "all", "1", True),
    ("lang", "all", "1", True),
    ("0", "", "1", False),
    ("1", "conv", "1", False),
    ("1", "all", "true", False),
])
def test_language_fusion_requires_complete_source_set_and_freezes(
    tmp_path, source, subset, fusion, valid,
):
    compile_and_run(tmp_path, r'''
#include "rpu_source_ops.h"
#include <cassert>
int main() {
  setenv("RPU_SOURCE_OPS", SOURCE_VALUE, 1);
  setenv("RPU_QWEN35_LANG_SOURCE_OPS", SUBSET_VALUE, 1);
  setenv("RPU_QWEN35_LANG_FUSION", FUSION_VALUE, 1);
  bool rejected = false;
  try {
    assert(rpu_source_ops::lang_fusion_enabled());
    setenv("RPU_QWEN35_LANG_FUSION", "0", 1);
    assert(rpu_source_ops::lang_fusion_enabled());
  } catch (const std::invalid_argument&) { rejected = true; }
  assert(rejected == !EXPECTED_VALID);
}
''', defines=(f'SOURCE_VALUE="{source}"', f'SUBSET_VALUE="{subset}"',
              f'FUSION_VALUE="{fusion}"', f'EXPECTED_VALID={int(valid)}'))


@pytest.mark.parametrize(("fast", "valid"), [
    ("1", False), ("true", False), ("0", True), ("false", True), ("", True),
])
def test_language_fusion_requires_logical_length_rebinding(tmp_path, fast, valid):
    compile_and_run(tmp_path, r'''
#include "rpu_source_ops.h"
#include <cassert>
int main() {
  setenv("RPU_SOURCE_OPS", "1", 1);
  setenv("RPU_QWEN35_LANG_FUSION", "1", 1);
  setenv("RPU_WALL_OSS_FAST_REPLAY", FAST_VALUE, 1);
  bool rejected = false;
  try { assert(rpu_source_ops::lang_fusion_enabled()); }
  catch (const std::invalid_argument&) { rejected = true; }
  assert(rejected == !EXPECTED_VALID);
}
''', defines=(f'FAST_VALUE="{fast}"', f'EXPECTED_VALID={int(valid)}'))


@pytest.mark.parametrize(("source", "fusion", "support", "state"), [
    ("1", "unset", True, 1),
    ("action", "unset", True, 1),
    ("1", "1", True, 1),
    ("1", "0", True, 0),
    ("0", "unset", True, 0),
    ("vision", "unset", True, 0),
    ("1", "unset", False, 0),
    ("0", "1", True, 2),
    ("1", "1", False, 2),
    ("1", "true", True, 2),
])
def test_action_fusion_defaults_on_with_action_source_and_freezes(
    tmp_path, source, fusion, support, state,
):
    # state: 0 = unfused chain, 1 = fused programs, 2 = rejected.
    compile_and_run(tmp_path, r'''
#include "rpu_source_ops.h"
#include <cassert>
#include <string>
int main() {
  setenv("RPU_SOURCE_OPS", SOURCE_VALUE, 1);
  if (std::string(FUSION_VALUE) == "unset") unsetenv("RPU_QWEN35_ACTION_FUSION");
  else setenv("RPU_QWEN35_ACTION_FUSION", FUSION_VALUE, 1);
  int state = 0;
  try {
    state = rpu_source_ops::action_fusion_enabled() ? 1 : 0;
    // Process-cold: a later environment change has no effect.
    setenv("RPU_QWEN35_ACTION_FUSION", state ? "0" : "1", 1);
    assert(rpu_source_ops::action_fusion_enabled() == (state == 1));
  } catch (const std::invalid_argument&) { state = 2; }
  assert(state == EXPECTED_STATE);
}
''', defines=(f'SOURCE_VALUE="{source}"', f'FUSION_VALUE="{fusion}"',
              f'EXPECTED_STATE={state}',
              *(("RPU_HAS_SOURCE_ACTION_FUSION=1",) if support else ())))


def test_source_configuration_and_process_freeze(tmp_path):
    compile_and_run(tmp_path, r'''
#include "rpu_source_ops.h"
#include <cassert>
int main() {
  using namespace rpu_source_ops;
  assert(!parse(nullptr).gelu && !parse("").layernorm);
  for (auto value : {"0", "1"}) {
    const auto c = parse(value);
    const bool enabled = std::string(value) == "1";
    assert(c.vision == enabled && c.action == enabled && c.action_prefix == enabled);
    assert(!c.gelu && !c.layernorm && !c.rmsnorm && !c.embedding);
  }
  assert(parse("gelu").gelu && !parse("gelu").layernorm);
  assert(parse("layernorm,gelu").gelu && parse("layernorm,gelu").layernorm);
  assert(parse("rmsnorm").rmsnorm && !parse("rmsnorm").gelu);
  assert(!parse(nullptr).rmsnorm);
  assert(parse("vision").vision && !parse("vision").gelu && !parse("vision").layernorm);
  assert(parse("vision,rmsnorm").vision && parse("vision,rmsnorm").rmsnorm);
  assert(parse("action_prefix").action_prefix && !parse("action_prefix").vision);
  assert(parse("action").action && parse("action").action_prefix);
  assert(parse("embedding").embedding && !parse("embedding").vision);
  assert(parse("vision,embedding").vision && parse("vision,embedding").embedding);
  assert(parse("vision,action").vision && parse("vision,action").action_prefix);
  assert(parse("causal_cache").causal_cache && !parse("causal_cache").vision);
  assert(parse("vision,causal_cache").vision && parse("vision,causal_cache").causal_cache);
  assert(parse("embedding,causal_cache").embedding &&
         parse("embedding,causal_cache").causal_cache);
  assert(parse("lang").lang && !parse("lang").vision);
  assert(!parse("0").lang && !parse("0").vision && !parse("0").action);
  assert(parse("1").lang && parse("1").vision && parse("1").action &&
         parse("1").action_prefix && !parse("1").embedding);
  for (auto value : {"all", "rope", "GELU", "gelu,", ",gelu", "gelu,unknown",
                     "2", "1,vision", "0,action"}) {
    bool rejected = false;
    try { parse(value); } catch (const std::invalid_argument&) { rejected = true; }
    assert(rejected);
  }
  setenv("RPU_SOURCE_OPS", "1", 1);
  assert(configuration().vision && configuration().action && !configuration().embedding);
  setenv("RPU_SOURCE_OPS", "0", 1);
  assert(configuration().vision && configuration().action && !configuration().embedding);
}
''')


def test_lang_source_configuration_is_strict_and_fail_closed(tmp_path):
    compile_and_run(tmp_path, r'''
#include "rpu_source_ops.h"
#include <cassert>
#include <stdexcept>
#include <utility>
int main() {
  using namespace rpu_source_ops;
  const auto selected = parse_configuration(
      "lang", "rmsnorm,qkv_zba,gateup,o,down,conv,scan,tril,bmm,allreduce,fill,rope,cache,resident_attention,silu");
  assert(selected.lang);
  assert(selected.lang_ops.selected(LangOp::RmsNorm));
  assert(selected.lang_ops.selected(LangOp::ResidentAttention));
  assert(!selected.lang_ops.selected(LangOp::Qkv));
  assert(!selected.lang_ops.selected(LangOp::CompactQkv));
  assert(lang_selected(selected.lang_ops, "allreduce"));

  const auto all = parse_configuration("lang", "all");
  assert(all.lang_ops.mask == kLangDefaultAllMask);
  assert(all.lang_ops.selected(LangOp::Qkv));
  assert(!all.lang_ops.selected(LangOp::CompactQkv));
  assert(lang_selected(all.lang_ops, "all"));

  const auto compact = parse_configuration(
      "lang", "compact_qkv,qkv_zba,cache,resident_attention");
  assert(compact.lang_ops.selected(LangOp::CompactQkv));
  assert(!compact.lang_ops.selected(LangOp::Qkv));

  // RPU_SOURCE_OPS=1 (and the diagnostic lang token) select the complete
  // admitted language set without the per-operator variable.
  for (const char* unset : {static_cast<const char*>(nullptr), ""}) {
    const auto unified = parse_configuration("1", unset);
    assert(unified.lang && unified.vision && unified.action);
    assert(unified.lang_ops.mask == kLangDefaultAllMask);
    assert(parse_configuration("lang", unset).lang_ops.mask ==
           kLangDefaultAllMask);
  }
  const auto narrowed = parse_configuration("1", "rmsnorm");
  assert(narrowed.lang_ops.selected(LangOp::RmsNorm));
  assert(!narrowed.lang_ops.selected(LangOp::Qkv));
  const auto reference = parse_configuration("0", nullptr);
  assert(!reference.lang && reference.lang_ops.mask == 0);

  for (const auto& invalid : {
           std::pair<const char*, const char*>{"", "qkv"}, {nullptr, "qkv"},
           {"0", "qkv"}, {"vision", "qkv"},
           {"lang", "unknown"}, {"lang", "qkv,"},
           {"lang", ",qkv"}, {"lang", "qkv,,o"},
           {"lang", "qkv,qkv"}, {"lang", "all,o"},
           {"lang", "qkv,compact_qkv"},
           {"lang", "resident_attention"}}) {
    bool rejected = false;
    try {
      (void)parse_configuration(invalid.first, invalid.second);
    } catch (const std::invalid_argument&) {
      rejected = true;
    }
    assert(rejected);
  }

  setenv("RPU_SOURCE_OPS", "lang", 1);
  setenv("RPU_QWEN35_LANG_SOURCE_OPS", "qkv,o", 1);
  assert(configuration().lang_ops.selected(LangOp::Qkv));
  assert(configuration().lang_ops.selected(LangOp::O));
  setenv("RPU_QWEN35_LANG_SOURCE_OPS", "compact_qkv", 1);
  assert(configuration().lang_ops.selected(LangOp::Qkv));
  assert(!configuration().lang_ops.selected(LangOp::CompactQkv));
}
''')


def test_lang_source_feature_probe_and_kernel_inventory():
    cmake = (ROOT / "src/CMakeLists.txt").read_text()
    cache = (ROOT / "src/core/rpu_kernel_cache.inc").read_text()
    vision_source = (ROOT / "src/fused/rpu_qwen3_5_vision_source.h").read_text()

    assert "RPU_OPS_HAS_LANG_FEATURES" in cmake
    assert "RPU_HAS_SOURCE_LANG=1" in cmake
    assert "&rpu_ops::abi::partial_rope_tp8" in cmake
    assert "&rpu_ops::abi::causal_value_cache_insert_staged" in cmake
    assert "&rpu_ops::abi::causal_sdpa_prefix_spm" in cmake
    assert "static_assert(rpu_ops::abi::version ==" not in cmake
    assert "abi::version == 6" not in vision_source
    assert "rpu_ops::library_abi_version() == abi::version" in vision_source
    for feature in (
        "RPU_OPS_HAS_VISION_ABI6",
        "RPU_OPS_HAS_ACTION_PREFIX_ABI6",
        "RPU_OPS_HAS_ACTION_ABI10",
        "RPU_OPS_HAS_EMBEDDING_ABI6",
        "RPU_OPS_HAS_CAUSAL_CACHE_FEATURES",
        "RPU_OPS_HAS_LANG_PLANAR_GEMM",
        "RPU_OPS_HAS_LANG_COMPACT_QKV",
    ):
        assert feature in cmake

    candidate_names = (
        "kcache_insert_d256_f16",
        "vcache_insert_d256_f16",
        "rmsnorm_f16",
        "causal_depthwise_conv1d_prefill_f16",
        "causal_depthwise_conv1d_step_f16",
        "silu_mul_fp16",
        "bmm_fp16_spm",
        "bmm_fp16_spm_128x128x64_colcol",
        "bmm_fp16_spm_64x64x128_rowrow",
        "bmm_fp16_spm_64x128x64_rowcol",
        "bmm_fp16_spm_64x128x128_rowcol",
        "unit_tril_inv_fp16",
        "cumsum_fp16",
        "tp_qkv_compact_f16",
        "qkv_expand_kv_f16",
        "causal_sdpa_prefix_spm_d256_f16",
        "vcache_insert_staged_d256_f16",
    )
    assert len(candidate_names) == 17
    for name in candidate_names:
        assert cache.count(f'"{name}"') == 1
    # The rejected ordinary D256 SDPA candidate must never replace the release
    # implementation when the language cache selector is enabled.  Only the
    # bounded resident-attention SDPA remains source-routed.
    assert 'std::make_pair("causal_sdpa_d256_f16"' not in cache
    for name in (
        "lang_qkv", "lang_qkv_zba", "lang_gateup", "lang_o", "lang_down",
        "all_reduce_residual", "fill_f16", "rope_f16",
    ):
        assert f'"{name}"' in cache
    assert "source.causal_cache ||" in cache
    assert "LangOp::ResidentAttention" in cache
    for path in (
        ROOT / "src/ops/rpu_action_prefix.cpp",
        ROOT / "src/ops/rpu_embedding.cpp",
        ROOT / "src/ops/rpu_llama_kvcache.cpp",
    ):
        source = path.read_text()
        assert "abi::version == 6" not in source
        assert "ABI 6 rpu_ops SDK" not in source


@pytest.mark.parametrize("embedding_sdk", [False, True])
def test_source_vision_embedding_never_falls_back_without_sdk(tmp_path, embedding_sdk):
    """Compile the actual admission/dispatch fragments with both SDK capabilities.

    Source IDs contain private -1 tail sentinels, so rejecting the call must
    happen before any reference gather or output DMA can run.
    """
    cache = (ROOT / "src/core/rpu_kernel_cache.inc").read_text()
    guard_start = cache.index("#ifndef RPU_HAS_SOURCE_EMBEDDING")
    guard_end = cache.index("#endif", guard_start) + len("#endif")
    admission = cache[guard_start:guard_end]
    source = (ROOT / "src/fused/rpu_qwen3_5_vision_model.cpp").read_text()
    dispatch = source.split("void Qwen3_5VisionModel::emit_step0() {", 1)[1]
    dispatch = dispatch.split("    const int64_t N  = current_num_patches_;", 1)[0]
    assert "rpu_launch_source_gather_embedding_kernel" in dispatch
    assert "rpu_launch_gather_embedding_kernel" in dispatch
    program = r'''
#include "rpu_source_ops.h"
#include <cassert>
#include <cstdint>
#include <stdexcept>
#define TORCH_CHECK(condition, ...) do { if (!(condition)) throw std::runtime_error("rejected"); } while (0)
namespace c10 { using Half = std::uint16_t; }
bool source_enabled = false;
namespace qwen35_vision_source { bool enabled() { return source_enabled; } }
int source_calls = 0, reference_calls = 0, copies = 0;
template<class... Args> void rpu_launch_source_gather_embedding_kernel(Args...) { ++source_calls; }
template<class... Args> void rpu_launch_gather_embedding_kernel(Args...) { ++reference_calls; }
template<class... Args> void rpu_launch_fill_spm_kernel(Args...) {}
template<class... Args> void rpu_launch_spm_copy_ddr_dma_mutable(Args...) { ++copies; }
struct Tensor { template<class T> T* data_ptr() { return nullptr; } };
struct Qwen3_5VisionModel {
    Tensor embedding_vocab_, embedding_ids_;
    std::int64_t embedding_rows_ = 64, embedding_output_rows_ = 64;
    std::uint64_t embedding_dst_base_ = 0;
    std::uint32_t addr(int, const char*) { return 0x1000; }
    void emit_step0();
};
void admit(const rpu_source_ops::Configuration& source) {
''' + admission + r'''
}
void Qwen3_5VisionModel::emit_step0() {
''' + dispatch + r'''
}
int main() {
    for (const char* selector : {"0", "vision", "1", "embedding", "action", "lang"}) {
        const auto source = rpu_source_ops::parse(selector);
        const bool needs_embedding = std::string(selector) == "vision" ||
            std::string(selector) == "1" || std::string(selector) == "embedding";
        bool rejected = false;
        try { admit(source); } catch (const std::runtime_error&) { rejected = true; }
        assert(rejected == (needs_embedding && !EXPECTED_EMBEDDING_SDK));
    }
    for (const bool selected : {false, true}) {
        source_enabled = selected;
        source_calls = reference_calls = copies = 0;
        Qwen3_5VisionModel model;
        bool rejected = false;
        try { model.emit_step0(); } catch (const std::runtime_error&) { rejected = true; }
        if (selected && !EXPECTED_EMBEDDING_SDK) {
            assert(rejected && source_calls == 0 && reference_calls == 0 && copies == 0);
        } else {
            assert(!rejected && copies == 1);
            assert(source_calls == (selected ? 1 : 0));
            assert(reference_calls == (selected ? 0 : 1));
        }
    }
}
'''
    defines = (f"EXPECTED_EMBEDDING_SDK={int(embedding_sdk)}",)
    if embedding_sdk:
        defines += ("RPU_HAS_SOURCE_EMBEDDING=1",)
    compile_and_run(tmp_path, program, defines=defines)


def test_action_prefix_native_contract_is_gated_and_graph_safe():
    cmake = (ROOT / "src/CMakeLists.txt").read_text()
    source = (ROOT / "src/ops/rpu_action_prefix.cpp").read_text()
    dispatch = (ROOT / "src/core/rpu_dispatch_registrations.inc").read_text()
    board_hook = (ROOT / "tests/source_action_prefix_graph_smoke.cpp").read_text()
    runner = (ROOT / "tests/source_ops_graph_smoke.py").read_text()
    pybind = (ROOT / "src/graph/graph_pybind.cpp").read_text()
    body = source.split("void rpu_qwen3_5_copy_physical_prefix(", 1)[1]

    assert "static_assert(rpu_ops::abi::version >= 6)" in cmake
    assert "RPU_HAS_SOURCE_ACTION_PREFIX=1" in cmake
    assert "check_direct_immediate_dma_allowed" not in body
    assert body.index("copy_physical_prefix_f16(args)") < body.index(
        "graph.keep_alive(source_k[layer])"
    )
    assert body.index("graph.keep_alive(destination_v[layer])") < body.index(
        "GET_KERNEL("
    )
    assert "GET_QUEUE(/*core_num=*/8)" in body
    assert "QueueCache::instance()" not in body
    assert "bucket_len + 32" in body
    assert "Tensor(a!)[] destination_k" in dispatch
    assert "Tensor(b!)[] destination_v" in dispatch
    assert "rpu_test_action_prefix_graph" in board_hook
    assert "graph.skip_op_stream_for_fast_replay()" in board_hook
    assert "same-address content update" in board_hook
    assert 'os.environ["RPU_FASTREPLAY_SKIP_SYNC"] = "1"' in runner
    assert 'm.attr("action_prefix_graph_abi") = py::int_(1)' in pybind


def test_partial_fast_replay_keeps_mutable_prefix_register_sync():
    execute = (ROOT / "src/graph/graph_runtime_execute.cpp").read_text()
    body = execute.split(
        "void RpuKernelGraph::skip_op_stream_for_fast_replay()", 1
    )[1].split("void RpuKernelGraph::mark_post_fn_cursor()", 1)[0]
    assert "const bool skipped_from_stream_start = cursor_ == 0" in body
    assert body.index("skipped_from_stream_start") < body.index(
        "cursor_ = nodes_.size()"
    )
    assert "op_stream_fully_skipped_ = skipped_from_stream_start" in body


def test_embedding_native_contract_is_gated_and_zero_padded():
    cmake = (ROOT / "src/CMakeLists.txt").read_text()
    source = (ROOT / "src/ops/rpu_embedding.cpp").read_text()
    board_hook = (ROOT / "tests/source_ops_graph_smoke.cpp").read_text()
    cache = (ROOT / "src/core/rpu_kernel_cache.inc").read_text()
    dispatch = (ROOT / "src/core/rpu_dispatch_registrations.inc").read_text()
    body = source.split("at::Tensor rpu_gather_embedding_padded(", 1)[1]

    assert "RPU_HAS_SOURCE_EMBEDDING=1" in cmake
    assert 'std::make_pair("gather_embedding_f16",' in cache
    assert body.index("!RpuKernelGraph::has_active()") < body.index(
        'RECORD_FUNCTION("rpu::gather_embedding_padded"'
    )
    assert body.index("!RpuKernelGraph::has_active()") < body.index(
        "SPM_ALLOC.init()"
    )
    assert body.index("!RpuKernelGraph::has_active()") < body.index(
        "at::empty("
    )
    assert "vocab.size(0) == kWallVocabRows" in body
    assert "ids.size(0) == valid_rows" in body
    assert "output_rows <= kWallMaxRows" in body
    assert "rpu_launch_source_gather_embedding_kernel" in body
    assert "rpu_launch_gather_embedding_kernel" in body
    assert "rpu_launch_fill_spm_kernel" in body
    assert "c10::Half(0x0000, c10::Half::from_bits())" in body
    assert body.index("SPM_ALLOC.reset_temporary()") < body.index(
        "alloc_temporary_aliased"
    )
    assert "gather_embedding_padded(Tensor vocab, Tensor ids, int valid_rows, int output_rows) -> Tensor" in dispatch
    assert "rpu_test_embedding_graph_guard" in board_hook
    assert "graph.graph_size() == 0" in board_hook
    assert "SPM_ALLOC.generation() == generation_before" in board_hook
    assert "at::Tensor{}, at::Tensor{}" in board_hook


def test_embedding_board_differential_harness_contract():
    harness = (
        ROOT / "tests/embedding_source_integration_validation.py"
    ).read_text()
    for case in (
        "(1, 1)", "(15, 15)", "(16, 16)", "(17, 17)",
        "(31, 31)", "(32, 32)", "(33, 33)",
        "(63, 63)", "(64, 64)", "(65, 65)",
        "(299, 320)", "(320, 320)", "(383, 384)", "(384, 384)",
    ):
        assert case in harness
    assert 'expected_selector = "embedding" if args.arm == "source" else ""' in harness
    assert "_validate_ids_cpu(invalid)" in harness
    assert "same staging address ignored changed ID contents" in harness
    assert "equal IDs at a different address changed output" in harness
    assert "padding tail is not bitwise positive zero" in harness
    assert '"release_eligible": False' in harness
    assert "source and release receipts differ" in harness


def test_embedding_native_contract_is_gated_and_zero_padded():
    cmake = (ROOT / "src/CMakeLists.txt").read_text()
    source = (ROOT / "src/ops/rpu_embedding.cpp").read_text()
    board_hook = (ROOT / "tests/source_ops_graph_smoke.cpp").read_text()
    cache = (ROOT / "src/core/rpu_kernel_cache.inc").read_text()
    dispatch = (ROOT / "src/core/rpu_dispatch_registrations.inc").read_text()
    body = source.split("at::Tensor rpu_gather_embedding_padded(", 1)[1]

    assert "RPU_HAS_SOURCE_EMBEDDING=1" in cmake
    assert 'std::make_pair("gather_embedding_f16",' in cache
    assert body.index("!RpuKernelGraph::has_active()") < body.index(
        'RECORD_FUNCTION("rpu::gather_embedding_padded"'
    )
    assert body.index("!RpuKernelGraph::has_active()") < body.index(
        "SPM_ALLOC.init()"
    )
    assert body.index("!RpuKernelGraph::has_active()") < body.index(
        "at::empty("
    )
    assert "vocab.size(0) == kWallVocabRows" in body
    assert "ids.size(0) == valid_rows" in body
    assert "output_rows <= kWallMaxRows" in body
    assert "rpu_launch_source_gather_embedding_kernel" in body
    assert "rpu_launch_gather_embedding_kernel" in body
    assert "rpu_launch_fill_spm_kernel" in body
    assert "c10::Half(0x0000, c10::Half::from_bits())" in body
    assert body.index("SPM_ALLOC.reset_temporary()") < body.index(
        "alloc_temporary_aliased"
    )
    assert "gather_embedding_padded(Tensor vocab, Tensor ids, int valid_rows, int output_rows) -> Tensor" in dispatch
    assert "rpu_test_embedding_graph_guard" in board_hook
    assert "graph.graph_size() == 0" in board_hook
    assert "SPM_ALLOC.generation() == generation_before" in board_hook
    assert "at::Tensor{}, at::Tensor{}" in board_hook


def test_embedding_board_differential_harness_contract():
    harness = (
        ROOT / "tests/embedding_source_integration_validation.py"
    ).read_text()
    for case in (
        "(1, 1)", "(15, 15)", "(16, 16)", "(17, 17)",
        "(31, 31)", "(32, 32)", "(33, 33)",
        "(63, 63)", "(64, 64)", "(65, 65)",
        "(299, 320)", "(320, 320)", "(383, 384)", "(384, 384)",
    ):
        assert case in harness
    assert 'expected_selector = "embedding" if args.arm == "source" else ""' in harness
    assert "_validate_ids_cpu(invalid)" in harness
    assert "same staging address ignored changed ID contents" in harness
    assert "equal IDs at a different address changed output" in harness
    assert "padding tail is not bitwise positive zero" in harness
    assert '"release_eligible": False' in harness
    assert "source and release receipts differ" in harness


def test_source_plan_and_reference_fallback(tmp_path):
    compile_and_run(tmp_path, r'''
#include "rpu_source_ops.h"
#include <cassert>
int main() {
  using namespace rpu_source_ops;
  auto g = gelu_plan(true, 0x40000000, 0x40100000, 71680, true, 1);
  assert(g && g->regs[1] == 0x10 && g->regs[3] == 0 && g->grid[0] == 18);
  assert(gelu_plan(true, 0x40000000, 0x40000000, 71680, false, 1));
  assert(!gelu_plan(false, 0, 0x100000, 71680, true, 1));
  assert(!gelu_plan(true, 0, 0x100000, 71680, true, 8));
  assert(!gelu_plan(true, 0, 0x100000, 17, true, 1));
  assert(!gelu_plan(true, 0, 32, 71680, true, 1));
  assert(!gelu_plan(true, 0x41000000, 0, 71680, true, 1));
  auto ln = layernorm_plan(true, 0x40000000, 0x40100000, 0x40200000,
                           0x40201000, 392, 1024, 1e-5, false, 1);
  assert(ln && ln->regs[14] == 0x00a8 && ln->grid[0] == 13);
  assert(!layernorm_plan(true, 0, 0x100000, 0x200000, 0x201000, 392, 1024, 1e-5, true, 1));
  assert(!layernorm_plan(true, 0, 0x100000, 0x200000, 0x201000, 392, 1024, 1e-5, false, 8));
  assert(!layernorm_plan(true, 0, 0, 0x200000, 0x201000, 392, 1024, 1e-5, false, 1));
  assert(!layernorm_plan(true, 0, 0x100000, 0x200000, 0x201000, 392, 1024, 0, false, 1));
}
''', sdk=True)


def test_embedding_source_plan(tmp_path):
    include = Path(os.environ.get("RPU_OPS_INCLUDE_DIR", ROOT.parent / "rpu_ops/include"))
    abi = include / "rpu_ops/kernel_abi.hpp"
    if not abi.is_file() or "GatherEmbeddingF16Args" not in abi.read_text():
        pytest.skip("Embedding ABI 6 source SDK not selected")
    compile_and_run(tmp_path, r'''
#include "rpu_source_ops.h"
#include <cassert>
int main() {
  using namespace rpu_source_ops;
  auto p = embedding_plan(true, 0x123400, 0x567800, 0x40002000,
                          256277, 299, 320);
  assert(p && p->entry == rpu_ops::abi::Entry::GatherEmbeddingF16);
  assert(p->register_count == 10 && p->cores == 1 && p->grid[0] == 10);
  assert(p->regs[0] == 0x1234 && p->regs[1] == 0);
  assert(p->regs[2] == 0x5678 && p->regs[3] == 0);
  assert(p->regs[4] == 0x2000 && p->regs[5] == 0);
  assert(p->regs[8] == 299 && p->regs[9] == 320);
  assert(!embedding_plan(false, 0x123400, 0x567800, 0x40002000,
                         256277, 299, 320));
  assert(!embedding_plan(true, 0x123401, 0x567800, 0x40002000,
                         256277, 299, 320));
  assert(!embedding_plan(true, 0x123400, 0x567800, 0x40002000,
                         256277, 321, 320));
  // ABI 11 widens the Wall prefix envelope from 384 to 512 rows (CES v1010).
  constexpr std::uint32_t max_rows = rpu_ops::abi::version >= 11 ? 512 : 384;
  assert(embedding_plan(true, 0x123400, 0x567800, 0x40002000,
                        256277, 299, max_rows));
  assert(!embedding_plan(true, 0x123400, 0x567800, 0x40002000,
                         256277, 299, max_rows + 1));
}
''', sdk=True, defines=("RPU_HAS_SOURCE_EMBEDDING=1",))


def test_rmsnorm_source_plan(tmp_path):
    include = Path(os.environ.get("RPU_OPS_INCLUDE_DIR", ROOT.parent / "rpu_ops/include"))
    abi = include / "rpu_ops/kernel_abi.hpp"
    if not abi.is_file() or "RMSNormF16" not in abi.read_text():
        pytest.skip("RMSNorm-capable source SDK not selected")
    compile_and_run(tmp_path, r'''
#include "rpu_source_ops.h"
#include <cassert>
int main() {
  using namespace rpu_source_ops;
  auto p = rmsnorm_plan(true, 0x40000000, 0x40200000, 0x40400000, 320, 2048, 1e-6);
  assert(p && p->register_count == 11 && p->grid[0] == 20);
  assert(p->regs[1] == 0x20 && p->regs[3] == 0 && p->regs[5] == 0x40);
  assert(p->regs[10] == 0x0011 && p->cores == 8);
  auto a = rmsnorm_plan(true, 0, 0, 0x200000, 128, 128, 1e-6);
  assert(a && a->regs[10] == 0x0011);
  assert(!rmsnorm_plan(false, 0, 0, 0x200000, 128, 128, 1e-6));
  assert(!rmsnorm_plan(true, 0, 32, 0x200000, 128, 128, 1e-6));
  assert(!rmsnorm_plan(true, 0, 0, 32, 128, 128, 1e-6));
  assert(!rmsnorm_plan(true, 0x41000000, 0, 0x200000, 128, 128, 1e-6));
  assert(!rmsnorm_plan(true, 0, 0, 0x200000, 31, 128, 1e-6));
  assert(!rmsnorm_plan(true, 0, 0, 0x200000, 784, 1024, 1e-6));
  assert(!rmsnorm_plan(true, 0, 0, 0x200000, 32, 512, 1e-6));
  assert(!rmsnorm_plan(true, 0, 0, 0x200000, 128, 128, 0));
  assert(!rmsnorm_plan(true, 0, 0, 0x200000, 128, 128, 1e-20));
}
''', sdk=True, defines=("RPU_OPS_HAS_RMSNORM=1",))


def test_causal_cache_source_plan(tmp_path):
    include = Path(os.environ.get("RPU_OPS_INCLUDE_DIR", ROOT.parent / "rpu_ops/include"))
    if not (include / "rpu_ops/causal_attention_abi.hpp").is_file():
        pytest.skip("causal-cache source SDK not selected")
    compiler = shutil.which("c++")
    if not compiler:
        pytest.skip("C++ compiler unavailable")
    cpp = tmp_path / "causal_cache_plan.cpp"
    cpp.write_text(r'''
#include "rpu_source_ops.h"
#include <cassert>
int main() {
  using namespace rpu_source_ops;
  auto k = causal_cache_plan(true, false, 0x40000100, 0x100000,
                             384, 0, 8, 256, 8);
  assert(k && k->register_count == 6 && k->cores == 8 && k->grid[0] == 24);
  assert(k->regs[0] == 0x0100 && k->regs[1] == 0);
  assert(k->regs[2] == 0x1000 && k->regs[3] == 0);
  assert(k->regs[4] == 384 && k->regs[5] == 0);
  auto v = causal_cache_plan(true, true, 0x40000100, 0x100000,
                             384, 0, 8, 256, 8);
  assert(v && v->grid[0] == 24);
  assert(!causal_cache_plan(false, false, 0, 0x100000, 384, 0, 8, 256, 8));
  assert(!causal_cache_plan(true, false, 0, 0x100000, 383, 0, 8, 256, 8));
  assert(!causal_cache_plan(true, false, 0, 0x100000, 384, 1, 8, 256, 8));
  assert(!causal_cache_plan(true, false, 0, 0x100000, 384, 0, 4, 256, 8));
  assert(!causal_cache_plan(true, false, 0, 0x100000, 384, 0, 8, 128, 8));
  assert(!causal_cache_plan(true, false, 0, 0x100000, 384, 0, 8, 256, 4));
}
''')
    exe = tmp_path / "causal_cache_plan"
    subprocess.run(
        [compiler, "-std=c++17", "-DRPU_HAS_SOURCE_OPS=1",
         "-DRPU_HAS_SOURCE_CAUSAL_CACHE=1", "-I", str(ROOT / "src/core"),
         "-I", str(include), str(cpp), "-o", str(exe)],
        check=True, capture_output=True, text=True,
    )
    subprocess.run([str(exe)], check=True, capture_output=True, text=True)


def test_lang_rope_and_resident_attention_abi7_plans(tmp_path):
    include = Path(
        os.environ.get("RPU_OPS_INCLUDE_DIR", ROOT.parent / "rpu_ops/include")
    )
    if not (include / "rpu_ops/causal_attention_abi.hpp").is_file():
        pytest.skip("language source SDK not selected")
    compiler = shutil.which("c++")
    if not compiler:
        pytest.skip("C++ compiler unavailable")
    cpp = tmp_path / "lang_attention_abi.cpp"
    cpp.write_text(r'''
#include <rpu_ops/causal_attention_abi.hpp>
#include <rpu_ops/kernel_abi.hpp>
#include <cassert>
#include <stdexcept>

int main() {
  namespace abi = rpu_ops::abi;
  static_assert(abi::version >= 7);

  const auto rope = abi::partial_rope_tp8({
      0x00000, 0x00000, 0x30000, 0x36000,
      384, 1, 256, 64, 384, 0});
  assert(rope.entry == abi::Entry::Rope);
  assert(rope.cores == 8 && rope.register_count == 14);
  assert(rope.grid[0] == 24 && rope.regs[8] == 384);
  assert(rope.regs[9] == 1 && rope.regs[10] == 256 && rope.regs[11] == 64);

  const auto staged = abi::causal_value_cache_insert_staged({
      0x60000, 0x90000, 0x100000, 384, 0});
  assert(staged.entry == abi::Entry::VcacheInsertStagedD256);
  assert(staged.cores == 8 && staged.register_count == 8);
  assert(staged.grid[0] == 24 && staged.regs[4] == 0x1000);
  assert(staged.regs[5] == 0 && staged.regs[6] == 384 && staged.regs[7] == 0);

  const auto resident = abi::causal_sdpa_prefix_spm({
      0x90000, 0x00000, 0x30000, 0x60000, 384, 384});
  assert(resident.entry == abi::Entry::CausalSdpaPrefixSpmD256);
  assert(resident.cores == 8 && resident.register_count == 10);
  assert(resident.grid[0] == 8);

  bool rejected = false;
  try {
    (void)abi::partial_rope_tp8({
        0, 0, 0x30000, 0x36000, 383, 1, 256, 64, 384, 0});
  } catch (const std::invalid_argument&) { rejected = true; }
  assert(rejected);

  rejected = false;
  try {
    (void)abi::causal_sdpa_prefix_spm({
        0, 0, 0x30000, 0x60000, 384, 384});
  } catch (const std::invalid_argument&) { rejected = true; }
  assert(rejected);
}
''')
    exe = tmp_path / "lang_attention_abi"
    subprocess.run(
        [
            compiler,
            "-std=c++17",
            "-I",
            str(include),
            str(cpp),
            "-o",
            str(exe),
        ],
        check=True,
        capture_output=True,
        text=True,
    )
    subprocess.run([str(exe)], check=True, capture_output=True, text=True)


def test_wall_lang_rope_cache_resident_dispatch_contract():
    model = (ROOT / "src/fused/rpu_qwen3_5_model.cpp").read_text()
    source = (
        ROOT / "src/fused/rpu_qwen3_5_lang_attention_source.h"
    ).read_text()
    cache = (ROOT / "src/ops/rpu_llama_kvcache.cpp").read_text()

    assert '"source_rope_cos"' in model and '"source_rope_sin"' in model
    assert "StorageClass::Persistent" in model
    assert "rpu_launch_ddr_broadcast_spm_dma(" in model
    assert "lang_ops.mask" in model and "detail::layout_mix" in model
    assert "!action_mode_" in model

    full_attention = model.split(
        "void Qwen3_5Model::build_full_attention", 1
    )[1].split("void Qwen3_5Model::build_gdn", 1)[0]
    assert full_attention.count("rpu_launch_insert_vcache_spm_unified(") == 1
    assert "staged_value_cache_insert(" in full_attention
    assert "resident_attention(" in full_attention
    assert 'addr(0, "q")' in full_attention
    assert 'addr(0, "k")' in full_attention
    assert 'addr(0, "resident_v")' in full_attention

    assert "GraphDdrRegisterRole::ValueCache" in source
    assert "GraphDdrRegisterAccess::Write" in source
    assert "4, 5" in source
    assert "abi::partial_rope_tp8" in source
    assert "abi::causal_value_cache_insert_staged" in source
    assert "abi::causal_sdpa_prefix_spm" in source
    assert "program is unavailable" in source
    assert "parameter binding failed" in source

    assert "source.causal_cache ||" in cache
    assert "LangOp::Cache" in cache
