"""Board-free source contract for the fused Wall Qwen3.5 Vision programs.

The fused programs are bit-identical to the unfused Vision source chain; the
board comparison lives in run_wall_qwen35_openloop.sh with
RPU_QWEN35_VISION_FUSION=0/1. This file pins the host wiring that makes that
equivalence hold: which unfused launches each program replaces, which buffers
it reads and writes, and which buffers must stay live for it.
"""

from pathlib import Path
import os
import re
import shutil
import subprocess

import pytest


ROOT = Path(__file__).resolve().parents[1]
CPP = (ROOT / "src/fused/rpu_qwen3_5_vision_model.cpp").read_text(encoding="utf-8")
SOURCE = (ROOT / "src/fused/rpu_qwen3_5_vision_source.h").read_text(encoding="utf-8")
SOURCE_OPS = (ROOT / "src/core/rpu_source_ops.h").read_text(encoding="utf-8")
CACHE = (ROOT / "src/core/rpu_kernel_cache.inc").read_text(encoding="utf-8")
CMAKE = (ROOT / "src/CMakeLists.txt").read_text(encoding="utf-8")
RUNNER = (ROOT / "run_wall_qwen35_openloop.sh").read_text(encoding="utf-8")
PROGRAMS = (
    "vision_qkv_rope",
    "vision_flash_attention_spm",
    "vision_up_gelu",
    "vision_all_reduce_layernorm",
    "merger_fc1_gelu",
    "gather_embedding_tp8_f16",
)
SMALL_ITEMS_PROGRAMS = ("merger_fc1_gelu", "gather_embedding_tp8_f16")


def _section(start: str, end: str, text: str = CPP) -> str:
    begin = text.index(start)
    return text[begin : text.index(end, begin)]


def test_programs_load_only_with_the_process_cold_switch():
    switch = _section("inline bool vision_fusion_enabled()", "}  // namespace rpu_source_ops", SOURCE_OPS)
    assert '"RPU_QWEN35_VISION_FUSION"' in switch
    assert "configuration().vision" in switch
    assert "RPU_HAS_SOURCE_VISION_FUSION" in switch
    for name in PROGRAMS:
        entry = CACHE[CACHE.index(f'"{name}"') :][:160]
        selection = ("vision_small_items_fusion_enabled" if name in SMALL_ITEMS_PROGRAMS
                     else "vision_fusion_enabled")
        assert f"rpu_source_ops::{selection}()" in entry
        assert f"rpu_ops::abi::{name}" in CMAKE
    assert "#include <rpu_ops/vision_fusion_abi.hpp>" in SOURCE
    assert "RPU_HAS_SOURCE_VISION_FUSION=1" in CMAKE
    assert "RPU_HAS_SOURCE_VISION_SMALL_ITEMS_FUSION=1" in CMAKE


def test_qkv_rope_replaces_the_projection_and_both_rope_launches():
    body = _section("void Qwen3_5VisionModel::emit_kv_first_body(", "void Qwen3_5VisionModel::emit_packed_spatial_attention(")
    fused = _section("if (qwen35_vision_source::fusion()) {", "} else", body)
    assert "abi::vision_qkv_rope(" in fused
    assert '"freq_cos_spm"' in fused and '"freq_sin_spm"' in fused
    assert "cur_pos == 0" in fused
    assert "abi::rope(" not in fused
    # K/V are not staged into the per-image DDR caches when fused.
    inserts = body[body.index("if (!qwen35_vision_source::fusion()) {") :]
    assert inserts.index("cache_insert(") > 0


def test_attention_reads_k_and_v_in_place_and_they_stay_live():
    compute = _section("void Qwen3_5VisionModel::build_layer_subgraph(", "// SPM LAYOUT")
    fused = _section("if (qwen35_vision_source::fusion()) {", "} else", compute)
    assert "VisionFlashAttentionSpmArgs" in fused
    assert 'addr_offset("k")' in fused and 'addr_offset("v")' in fused
    assert "flash_attention(" not in fused.replace("vision_flash_attention_spm(", "")
    decls = _section("std::vector<BufferDecl> Qwen3_5VisionModel::declare_buffers(", "std::vector<BufferDecl> persistent")
    assert '{"k", qkv, 2, fused ? 4 : 3, StorageClass::Temp, 0, nullptr, fused ? ALL : KVIN}' in decls
    assert '{"v", qkv, 2, fused ? 4 : 3, StorageClass::Temp, 0, nullptr, fused ? ALL : KVIN}' in decls
    assert "qwen35_vision_source::fusion()" in _section("int64_t Qwen3_5VisionModel::subclass_layout_hash(", "// SETUP")


def test_reduce_layernorm_sites_and_buffer_roles():
    assert "inline bool fused_reduce_norm(int64_t rows)" in SOURCE
    envelope = _section("inline bool fused_reduce_norm(int64_t rows)", "}", SOURCE)
    # 588 rows on ABI < 11; the ABI 11 (CES v1010) envelope admits 868.
    assert "rows >= 128 && rows <= sdk_max_rows() && rows % 4 == 0" in envelope
    assert "return rpu_ops::abi::version >= 11 ? 868 : 588;" in SOURCE
    compute = _section("void Qwen3_5VisionModel::build_layer_subgraph(", "// SPM LAYOUT")
    attention = compute[compute.index("Phase 5: LayerNorm2"):]
    attention = attention[: attention.index("} else")]
    # x = input_norm shard, partial = oproj, residual = residual1, norm = oproj (LN2).
    assert 'source::offset(addr(0, "input_norm")), source::offset(addr(0, "oproj")),\n            source::offset(addr(0, "residual1")), source::offset(addr(0, "oproj")),' in attention
    assert '"ln2_gamma"' in attention and '"ln2_beta"' in attention
    mlp = compute[compute.index("layer_idx + 1 < num_layers() && qwen35_vision_source::fused_reduce_norm(seq_len)"):]
    mlp = mlp[: mlp.index("} else")]
    # x = residual1 shard, partial = oproj, residual = input_norm, norm = input_norm (next LN1).
    assert 'source::offset(addr(0, "residual1")), source::offset(addr(0, "oproj")),\n            source::offset(addr(0, "input_norm")), source::offset(addr(0, "input_norm")),' in mlp
    assert 'layer_addr(layer_idx + 1, 0, "ln1_gamma")' in mlp
    # The next layer's LN1 is then not launched again; layer 0 keeps it.
    body = _section("void Qwen3_5VisionModel::emit_kv_first_body(", "void Qwen3_5VisionModel::emit_packed_spatial_attention(")
    assert "if (layer_idx == 0 || !qwen35_vision_source::fused_reduce_norm(seq_len)) {" in body


def test_runner_forwards_the_switch():
    assert 'WALL_VISION_FUSION="${RPU_QWEN35_VISION_FUSION:-$RPU_SOURCE_OPS}"' in RUNNER
    assert '"RPU_QWEN35_VISION_FUSION=$WALL_VISION_FUSION"' in RUNNER
    assert "RPU_QWEN35_VISION_FUSION accepts only 0 or 1" in RUNNER


def test_fused_debug_export_rejects_before_forward_state_or_dma():
    # Sharded residuals and omitted fc1/reduction intermediates cannot back
    # the existing full-tensor debug exports, even on a retained graph.
    forward = CPP.split("at::Tensor Qwen3_5VisionModel::forward(", 1)[1]
    guard = forward.index(
        "TORCH_CHECK(!get_debug_export() || !qwen35_vision_source::fusion(),"
    )
    assert guard < forward.index("dbg_step0_ready_ = false;")
    assert guard < forward.index("dbg_hidden_ = at::empty(")
    assert guard < forward.index("rpu_ddr_flush_force_sized(")
    message = forward[guard:guard + 500]
    assert "start a fresh " in message
    assert "RPU_QWEN35_VISION_FUSION=0" in message
    assert "torch.rpu.set_debug_export(True)" in message


def test_source_preload_is_one_dma_per_packed_run():
    decls = _section("std::vector<BufferDecl> Qwen3_5VisionModel::declare_buffers(", "if (has_temporal_) {")
    for name in ("ln1_gamma", "ln1_beta", "ln2_gamma", "ln2_beta", "qkv_bias", "fc1_bias", "o_bias", "fc2_bias"):
        assert f'name == "{name}"' in decls
    assert "decl.reverse_layer_alloc = true;" in decls
    packed = _section("bool Qwen3_5VisionModel::emit_packed_source_preload() {", "void Qwen3_5VisionModel::emit_preload_weights() {")
    # Every run must sit at layer_addr(0) + L * slot before one DMA fills it.
    assert "base + static_cast<uint32_t>(layer * pack.slot_elems * DWIDTH)" in packed
    assert "return false;" in packed
    assert "rpu_launch_ddr_scatter_spm_dma(" in packed and "rpu_launch_ddr_broadcast_spm_dma(" in packed
    preload = _section("void Qwen3_5VisionModel::emit_preload_weights() {", "// ── set_weights")
    assert preload.count("&& !packed; ++L)") == 2
    weights = _section("void Qwen3_5VisionModel::set_weights(", "// ── set_rope_tables")
    # Row-partition biases: real values on core 0 only, zeros elsewhere.
    assert 'pack("o_bias", hidden_size, true, [&](int c, int64_t l, c10::Half* o) { if (c == 0)' in weights
    assert 'pack("fc2_bias", hidden_size, true, [&](int c, int64_t l, c10::Half* o) { if (c == 0)' in weights


def test_merger_fc1_gelu_replaces_fc1_and_the_erf_gelu():
    merger = _section("void Qwen3_5VisionModel::emit_merger(", "\n}\n")
    assert "#ifdef RPU_HAS_SOURCE_VISION_SMALL_ITEMS_FUSION" in merger
    fused = _section("if (qwen35_vision_source::fusion()) {", "} else", merger)
    assert "abi::merger_fc1_gelu(" in fused
    assert '"m_fc1"' in fused and '"m_norm"' in fused and '"m_fc1_bias"' in fused
    assert "GeluMode::ERF" in merger[merger.index("} else"):]


def test_tp8_embedding_gather_and_eight_channel_scatter():
    step0 = _section("void Qwen3_5VisionModel::emit_step0() {", "const int64_t N  = current_num_patches_;")
    assert "#ifdef RPU_HAS_SOURCE_VISION_SMALL_ITEMS_FUSION" in step0
    fused = _section("if (qwen35_vision_source::fusion() && embedding_output_rows_ % 64 == 0) {", "} else", step0)
    assert "abi::gather_embedding_tp8_f16(" in fused
    assert "rpu_launch_spm_scatter_ddr_dma_mutable(output, &embedding_dst_base_, 0," in fused
    assert "rows_per_core * 2048, rows_per_core * 2048 * DWIDTH, NUM_CORES)" in fused
    # The single-core gather and its one-channel copy stay the fallback.
    rest = step0[step0.index("} else"):]
    assert "rpu_launch_source_gather_embedding_kernel(" in rest
    assert "rpu_launch_spm_copy_ddr_dma_mutable(output, &embedding_dst_base_, 0," in rest


def test_direct_fusion_skips_the_unread_tower_output():
    assert "bool Qwen3_5VisionModel::skip_tower_output() const {" in CPP
    skip = _section("bool Qwen3_5VisionModel::skip_tower_output() const {", "}")
    # CES v1010 keeps its tower output: its source residual scratch is temporary.
    assert "source_persistent_scratch() && merger_wrote_fusion_target_" in skip
    assert "return qwen35_vision_source::enabled() && !wall_v1010_profile_;" in _section(
        "bool Qwen3_5VisionModel::source_persistent_scratch() const {", "}")
    compute = _section("void Qwen3_5VisionModel::build_layer_subgraph(", "// SPM LAYOUT")
    assert "if (!ctx().output_to_spm && !skip_tower_output()) {" in compute
    assert "skip_tower_output()" in _section("int64_t Qwen3_5VisionModel::subclass_layout_hash(", "// SETUP")


@pytest.mark.parametrize("optional_entries", [False, True])
def test_actual_cmake_probes_keep_encoder_fusion_on_older_sdk(tmp_path, optional_entries):
    compiler = shutil.which("c++")
    if compiler is None:
        pytest.skip("C++ compiler is required for the SDK capability contract")
    include = tmp_path / "rpu_ops"
    include.mkdir()
    header = (
        "namespace rpu_ops::abi {\n"
        "enum class Entry { VisionFlashAttentionSpmFusion, VisionQkvRopeFusion };\n"
        "inline void vision_qkv_rope() {}\ninline void vision_up_gelu() {}\n"
        "inline void vision_flash_attention_spm() {}\n"
        "inline void vision_all_reduce_layernorm() {}\n"
    )
    if optional_entries:
        header += "inline void merger_fc1_gelu() {}\ninline void gather_embedding_tp8_f16() {}\n"
    (include / "vision_fusion_abi.hpp").write_text(header + "}\n")
    for capability, expected in (("RPU_OPS_HAS_VISION_FUSION", True),
                                 ("RPU_OPS_HAS_VISION_SMALL_ITEMS_FUSION", optional_entries)):
        match = re.search(r'check_cxx_source_compiles\("([^\"]+)"\s+' + capability + r'\)', CMAKE)
        assert match is not None
        source = tmp_path / (capability + ".cpp")
        source.write_text(match.group(1))
        result = subprocess.run([compiler, "-std=c++17", "-fsyntax-only", "-I", str(tmp_path),
                                 str(source)], capture_output=True, text=True)
        assert (result.returncode == 0) is expected, result.stderr


@pytest.mark.parametrize("core,small_items", [(False, False), (True, False), (True, True)])
def test_production_cold_switch_gates_optional_kernel_loading(tmp_path, core, small_items):
    compiler = shutil.which("c++")
    if compiler is None:
        pytest.skip("C++ compiler is required for the SDK capability contract")
    switches = _section("inline bool vision_fusion_enabled()", "}  // namespace rpu_source_ops", SOURCE_OPS)
    source = tmp_path / "switch.cpp"
    source.write_text(
        '#include <cstdlib>\n#include <string_view>\n#include <stdexcept>\n#include <iostream>\n'
        'namespace rpu_source_ops {\n'
        'struct Configuration { bool vision=true; };\n'
        'Configuration configuration() { return {}; }\n'
        + switches + '\n}\n'
        'int main() { std::cout << rpu_source_ops::vision_fusion_enabled() << " " '
        '<< rpu_source_ops::vision_small_items_fusion_enabled(); }\n'
    )
    executable = tmp_path / "switch"
    command = [compiler, "-std=c++17", str(source), "-o", str(executable)]
    if core:
        command.append("-DRPU_HAS_SOURCE_VISION_FUSION=1")
    if small_items:
        command.append("-DRPU_HAS_SOURCE_VISION_SMALL_ITEMS_FUSION=1")
    subprocess.run(command, check=True, capture_output=True, text=True)
    environment = os.environ.copy()
    environment.pop("RPU_QWEN35_VISION_FUSION", None)
    result = subprocess.run([str(executable)], env=environment, check=True,
                            capture_output=True, text=True)
    assert result.stdout == f"{int(core)} {int(core and small_items)}"
    environment["RPU_QWEN35_VISION_FUSION"] = "0"
    result = subprocess.run([str(executable)], env=environment, check=True,
                            capture_output=True, text=True)
    assert result.stdout == "0 0"
