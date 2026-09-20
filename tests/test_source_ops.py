"""Board-free selection tests for the optional source operator SDK."""
from pathlib import Path
import os
import shutil
import subprocess

import pytest

ROOT = Path(__file__).resolve().parents[1]


def test_native_loader_retains_internal_action_prefix_preflight(monkeypatch):
    import sys
    import types

    from rpu_backend import _native_loader as loader

    package = types.ModuleType("action_prefix_loader_test")
    extension = types.ModuleType("action_prefix_native_test")
    extension._source_action_prefix_enabled = lambda: True
    extension._unrelated_private = object()
    monkeypatch.setitem(sys.modules, package.__name__, package)
    monkeypatch.setitem(sys.modules, package.__name__ + "._cpp_ext", None)
    monkeypatch.setattr(loader, "find_shared_object", lambda: "/unused/mock.so")
    monkeypatch.setattr(loader, "device_nodes_accessible", lambda: True)
    monkeypatch.setattr(loader, "_load_extension", lambda *args: extension)

    native, loaded = loader.load_cpp_extension(package.__name__)

    assert loaded and native._source_action_prefix_enabled()
    assert not hasattr(native, "_unrelated_private")
    assert not hasattr(package, "_source_action_prefix_enabled")


def test_native_action_prefix_preflight_binding_matches_frozen_configuration():
    bindings = (ROOT / "src/core/rpu_pybind.inc").read_text()
    expected = (
        'm.def("_source_action_prefix_enabled", []() {\n'
        "    return rpu_source_ops::configuration().action_prefix;\n"
        "  });"
    )
    assert expected in bindings


def compile_and_run(tmp_path, source, sdk=False):
    compiler = shutil.which("c++")
    if not compiler: pytest.skip("C++ compiler unavailable")
    args = [compiler, "-std=c++17", "-I", str(ROOT / "src/core")]
    if sdk:
        include = Path(os.environ.get("RPU_OPS_INCLUDE_DIR", ROOT.parent / "rpu_ops/include"))
        if not (include / "rpu_ops/kernel_abi.hpp").is_file():
            pytest.skip("rpu_ops headers unavailable; set RPU_OPS_INCLUDE_DIR")
        args += ["-DRPU_HAS_SOURCE_OPS=1", "-I", str(include)]
    cpp = tmp_path / "test.cpp"; cpp.write_text(source)
    exe = tmp_path / "test"
    subprocess.run([*args, str(cpp), "-o", str(exe)], check=True, capture_output=True, text=True)
    env = dict(os.environ); env.pop("RPU_SOURCE_OPS", None)
    subprocess.run([str(exe)], check=True, env=env, capture_output=True, text=True)


def test_source_configuration_and_process_freeze(tmp_path):
    compile_and_run(tmp_path, r'''
#include "rpu_source_ops.h"
#include <cassert>
int main() {
  using namespace rpu_source_ops;
  assert(!parse(nullptr).gelu && !parse("").layernorm);
  assert(parse("gelu").gelu && !parse("gelu").layernorm);
  assert(parse("layernorm,gelu").gelu && parse("layernorm,gelu").layernorm);
  assert(parse("rmsnorm").rmsnorm && !parse("rmsnorm").gelu);
  assert(!parse(nullptr).rmsnorm);
  assert(parse("action_prefix").action_prefix && !parse("action_prefix").gelu);
  assert(parse("rmsnorm,action_prefix").rmsnorm && parse("rmsnorm,action_prefix").action_prefix);
  for (auto value : {"all", "rope", "GELU", "gelu,", ",gelu", "gelu,unknown"}) {
    bool rejected = false;
    try { parse(value); } catch (const std::invalid_argument&) { rejected = true; }
    assert(rejected);
  }
  setenv("RPU_SOURCE_OPS", "gelu", 1);
  assert(configuration().gelu && !configuration().layernorm);
  setenv("RPU_SOURCE_OPS", "layernorm", 1);
  assert(configuration().gelu && !configuration().layernorm);
}
''')


def test_action_prefix_native_contract_is_gated_and_graph_safe():
    cmake = (ROOT / "src/CMakeLists.txt").read_text()
    source = (ROOT / "src/ops/rpu_action_prefix.cpp").read_text()
    dispatch = (ROOT / "src/core/rpu_dispatch_registrations.inc").read_text()
    body = source.split("void rpu_qwen3_5_copy_physical_prefix(", 1)[1]

    assert "static_assert(rpu_ops::abi::version == 4)" in cmake
    assert "RPU_HAS_SOURCE_ACTION_PREFIX=1" in cmake
    assert body.index("check_direct_immediate_dma_allowed") < body.index(
        "device_address(source_k[layer])"
    )
    assert body.index("check_direct_immediate_dma_allowed") < body.index(
        "GET_KERNEL("
    )
    assert "GET_QUEUE(/*core_num=*/8)" in body
    assert "QueueCache::instance()" not in body
    assert "bucket_len + 32" in body
    assert "Tensor(a!)[] destination_k" in dispatch
    assert "Tensor(b!)[] destination_v" in dispatch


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


def test_rmsnorm_source_plan(tmp_path):
    include = Path(os.environ.get("RPU_OPS_INCLUDE_DIR", ROOT.parent / "rpu_ops/include"))
    abi = include / "rpu_ops/kernel_abi.hpp"
    if not abi.is_file() or "RPU_OPS_HAS_RMSNORM" not in abi.read_text():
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
  auto a = rmsnorm_plan(true, 0, 0, 0x200000, 32, 1024, 1e-6 / 16);
  assert(a && a->regs[10] == 0x0001);
  assert(!rmsnorm_plan(false, 0, 0, 0x200000, 32, 1024, 1e-6));
  assert(!rmsnorm_plan(true, 0, 32, 0x200000, 32, 1024, 1e-6));
  assert(!rmsnorm_plan(true, 0, 0, 32, 32, 1024, 1e-6));
  assert(!rmsnorm_plan(true, 0x41000000, 0, 0x200000, 32, 1024, 1e-6));
  assert(!rmsnorm_plan(true, 0, 0, 0x200000, 31, 1024, 1e-6));
  assert(!rmsnorm_plan(true, 0, 0, 0x200000, 784, 1024, 1e-6));
  assert(!rmsnorm_plan(true, 0, 0, 0x200000, 32, 512, 1e-6));
  assert(!rmsnorm_plan(true, 0, 0, 0x200000, 32, 1024, 0));
  assert(!rmsnorm_plan(true, 0, 0, 0x200000, 32, 1024, 1e-20));
}
''', sdk=True)
