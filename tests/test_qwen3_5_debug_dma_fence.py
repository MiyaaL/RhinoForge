"""Board-free contracts for fenced Qwen3.5 language debug exports."""

import importlib.util
from pathlib import Path
import shutil
import subprocess

import pytest


ROOT = Path(__file__).resolve().parents[1]
MEMCPY = ROOT / "src/ops/rpu_memcpy.cpp"
DECLS = ROOT / "src/core/rpu_kernel_decls.h"
MODEL = ROOT / "src/fused/rpu_qwen3_5_model.cpp"
ADAPTER = ROOT / "python/rpu_backend/adapters/qwen3_5/text.py"
VALIDATION = ROOT / "tests/lang_source_integration_validation.py"


def _load_validation():
    spec = importlib.util.spec_from_file_location(
        "_qwen35_debug_dma_validation", VALIDATION
    )
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def _fenced_helper_source() -> str:
    source = MEMCPY.read_text(encoding="utf-8")
    marker = "void rpu_launch_spm_copy_ddr_dma_fenced("
    return marker + source.split(marker, 1)[1].split("\n}\n", 1)[0] + "\n}\n"


def test_fenced_helper_emits_exact_join_dma_release_order(tmp_path):
    compiler = shutil.which("c++")
    if compiler is None:
        pytest.skip("C++ compiler unavailable")
    harness = r'''
#include <cassert>
#include <cstdint>
#include <stdexcept>
#include <vector>

#define TORCH_CHECK(ok, ...) do { if (!(ok)) throw std::runtime_error("guard"); } while (0)
namespace c10 { struct Half {}; }
struct Event { char kind; int self; int target; };
std::vector<Event> events;
bool graph_active = true;
namespace graph_dma {
bool active() { return graph_active; }
void emit_barrier(uint8_t self, uint8_t target) {
    events.push_back(Event{'B', self, target});
}
}
void rpu_launch_spm_copy_ddr_dma(uint32_t, c10::Half*, int64_t) {
    events.push_back(Event{'D', 0, 0});
}
'''
    main = r'''
int main() {
    rpu_launch_spm_copy_ddr_dma_fenced(0, nullptr, 8, 8);
    assert(events.size() == 15);
    for (int channel = 1; channel < 8; ++channel) {
        const auto& event = events[channel - 1];
        assert(event.kind == 'B' && event.self == 0 && event.target == channel * 2);
    }
    assert(events[7].kind == 'D');
    for (int channel = 1; channel < 8; ++channel) {
        const auto& event = events[7 + channel];
        assert(event.kind == 'B' && event.self == channel * 2 && event.target == 0);
    }

    events.clear();
    graph_active = false;
    bool rejected = false;
    try { rpu_launch_spm_copy_ddr_dma_fenced(0, nullptr, 8, 8); }
    catch (const std::runtime_error&) { rejected = true; }
    assert(rejected && events.empty());

    graph_active = true;
    for (int streams : {0, 9}) {
        rejected = false;
        try { rpu_launch_spm_copy_ddr_dma_fenced(0, nullptr, 8, streams); }
        catch (const std::runtime_error&) { rejected = true; }
        assert(rejected && events.empty());
    }
}
'''
    source = tmp_path / "debug-dma-fence.cpp"
    source.write_text(harness + _fenced_helper_source() + main, encoding="utf-8")
    executable = tmp_path / "debug-dma-fence"
    subprocess.run(
        [compiler, "-std=c++17", str(source), "-o", str(executable)], check=True
    )
    subprocess.run([str(executable)], check=True)


def test_qwen_debug_taps_use_only_the_fenced_helper_and_single_segment_cache():
    model = MODEL.read_text(encoding="utf-8")
    declarations = DECLS.read_text(encoding="utf-8")
    adapter = ADAPTER.read_text(encoding="utf-8")

    # 8 language debug taps + 5 Action-expert taps (output projection, RTC
    # prefix pinning, velocity/prefix staging; commit 5e7e106), all fenced.
    assert model.count("rpu_launch_spm_copy_ddr_dma_fenced(") == 13
    assert model.count("chunk.len * h, NUM_CORES);") == 4
    assert "void rpu_launch_spm_copy_ddr_dma_fenced(" in declarations
    assert "max_entries=1, require_single_segment=True" in adapter


def _plan_with_fenced_taps(taps: int) -> str:
    lines = ["  node[0] kind=Kernel segment=0 kernel=test cores=[0] grid=[1,1,1]"]
    node = 1
    for _ in range(taps):
        for channel in range(1, 8):
            lines.append(
                f"  node[{node}] kind=Barrier segment=0 "
                f"self_stream=0 target_stream={channel * 2}"
            )
            node += 1
        lines.append(f"  node[{node}] kind=Dma segment=0 variant=fixed bytes=16 channel=0")
        node += 1
        for channel in range(1, 8):
            lines.append(
                f"  node[{node}] kind=Barrier segment=0 "
                f"self_stream={channel * 2} target_stream=0"
            )
            node += 1
    return "\n".join(lines) + "\n"


def test_debug_plan_contract_requires_157_exact_fenced_tap_sequences():
    validation = _load_validation()
    production = _plan_with_fenced_taps(0)
    debug = _plan_with_fenced_taps(validation.DEBUG_TAPS_PER_PREFILL)
    result = validation.debug_fence_plan_contract(production, debug)
    assert result["passed"]
    assert result["observed_delta"] == result["expected_delta"]
    assert result["observed_delta"]["kind_counts"] == {
        "Barrier": 2198,
        "Dma": 157,
    }
    assert result["observed_delta"]["fenced_tap_sequences"] == 157

    broken = debug.replace(
        "self_stream=0 target_stream=14\n", "self_stream=14 target_stream=0\n", 1
    )
    assert not validation.debug_fence_plan_contract(production, broken)["passed"]


def test_debug_snapshot_contract_requires_exact_2355_node_delta():
    validation = _load_validation()
    production = {
        "current": {"data_node_count": 4533, "kernel_count": 3535},
    }
    debug = {
        "max_entries": 1,
        "current": {
            "data_node_count": 4533 + 2355,
            "kernel_count": 3535,
            "segment_count": 1,
        },
    }
    result = validation.debug_graph_fence_contract(production, debug)
    assert result["passed"]
    assert result["expected_data_node_delta"] == 2355

    debug["current"]["data_node_count"] -= 1
    assert not validation.debug_graph_fence_contract(production, debug)["passed"]


def test_debug_a2_fp32_metrics_are_part_of_numeric_and_hard_gates():
    source = VALIDATION.read_text(encoding="utf-8")
    assert '"debug_a2_cpu_fp32": debug_a2_comparison' in source
    assert '"debug_result_final": metrics(debug["result_final"], anchor["final"])' in source
    assert source.count("and debug_a2_passed") >= 2

