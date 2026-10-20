"""Board-free contracts for the first Wall language source-dispatch stage."""

import re
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]
HEADER = ROOT / "src/fused/rpu_qwen3_5_lang_source.h"
MODEL = ROOT / "src/fused/rpu_qwen3_5_model.cpp"
MODEL_HEADER = ROOT / "src/fused/rpu_qwen3_5_model.h"


def _text(path: Path) -> str:
    return path.read_text()


def test_stage1_requires_lang_master_action_exclusion_and_subselectors():
    source = _text(HEADER)

    assert "!action_mode && rpu_source_ops::configuration().lang" in source
    assert "source.lang && source.lang_ops.selected(op)" in source
    selected = set(re.findall(r"LangOp::(\w+)", source))
    assert selected == {
        "RmsNorm",
        "O",
        "Down",
        "Conv",
        "Scan",
        "Tril",
        "Bmm",
        "AllReduce",
        "Fill",
        "Silu",
        "Slice",
        "Transpose",
    }


def test_stage1_uses_abi10_plan_apply_and_six_destination_gemm_contract():
    source = _text(HEADER)

    assert "abi::version == 10" in source
    assert "abi::apply(*kernel, plan) == 0" in source
    assert "queue->set_broadcast_mode(true)" in source
    assert "{0, 1, 2, 3, 4, 5, 6, 7}" in source
    assert "std::array<std::uint32_t, 6>{offset(output), 0, 0, 0, 0, 0}" in source


def test_stage1_contains_only_layout_compatible_language_gemms():
    source = _text(HEADER)

    assert "partition == 0 && n == 2048 && k == 2048" in source
    assert "partition == 0 && n == 2048 && k == 6144" in source
    # The MXINT8 arms reuse the same full-K geometries with their own entries;
    # the streamed families (QKV/ZBA/GateUp) stay in the packed bridge.
    assert set(re.findall(r"abi::Entry::(\w+)", source)) == {
        "LangO",
        "LangDown",
        "LangOMxint8",
        "LangDownMxint8",
    }
    for excluded in (
        "LangQkv",
        "LangQkvZba",
        "LangGateUp",
        "TpQkvCompactF16",
        "QkvExpandKvF16",
        "causal_sdpa",
        "cache_insert",
        "partial_rope",
    ):
        assert excluded not in source


def test_stage1_exact_shape_guards_cover_the_wall_prefill_profile():
    source = _text(HEADER)

    # 384 rows by default; the cold CES v1010 scope admits 512.
    assert "max_prefill_rows() { return v1010_prefill_scope ? 512 : 384; }" in source
    assert "rows >= 64 && rows <= max_prefill_rows() && rows % 64 == 0" in source
    assert "cols == 2048 && prefill_rows(rows)" in source
    assert "cols == 256 && prefill_rows(rows)" in source
    assert "cols == 128 && rows >= 128 && rows <= 2 * max_prefill_rows() && rows % 128 == 0" in source
    assert "batch == 1 && local_dim == 256" in source
    assert "kernel_size == 4 && rows >= 2 && rows <= max_prefill_rows()" in source
    assert "rows >= 2 && rows <= max_prefill_rows() / 32 && rows % 2 == 0" in source
    assert "blocks >= 2 && blocks <= max_prefill_rows() / 32" in source
    assert "m == 64 && n == 64 && k == 128" in source
    assert "m == 64 && n == 128 && k == 64" in source
    assert "m == 64 && n == 128 && k == 128 && batch == 2" in source
    assert "m == 128 && n == 128 && k == 64 && batch == 2" in source


def test_stage1_exact_dispatch_is_fail_closed_and_other_shapes_fall_back():
    source = _text(HEADER)

    # Selected exact profiles construct the ABI plan directly. Invalid SPM,
    # weight, epsilon, or core parameters therefore escape as a hard failure.
    assert "launch(abi::rmsnorm_f16" in source
    assert "launch(abi::all_reduce_residual" in source
    assert "launch(abi::causal_depthwise_conv1d_prefill" in source
    assert "launch(abi::causal_depthwise_conv1d_step" in source
    assert "launch(abi::cumsum_fp16" in source
    assert "launch(abi::unit_tril_inv_fp16" in source
    assert "launch(abi::silu_mul" in source
    assert "launch(abi::fill" in source
    assert "requires eight cores and no bias" in source
    assert "requires a contiguous FP16 RPU weight" in source

    # Each wrapper retains the established reference launch for decode or an
    # unsupported geometry. Conv-step is the one explicitly admitted decode op.
    for fallback in (
        "rpu_launch_rmsnorm_spm_kernel",
        "rpu_launch_all_reduce_sum_residual_kernel",
        "rpu_launch_fla_conv1d_prefill_spm_kernel",
        "rpu_launch_fla_conv1d_spm_kernel",
        "rpu_launch_cumsum_spm_kernel",
        "rpu_launch_unit_tril_inv_spm_kernel",
        "rpu_launch_bmm_spm_kernel",
        "rpu_launch_fill_spm_kernel",
    ):
        assert fallback in source


def test_all_reduce_occurrences_use_monotonic_layer_epochs():
    source = _text(HEADER)
    model = _text(MODEL)
    model_header = _text(MODEL_HEADER)

    # The source ABI carries a stable occurrence number into the launch plan.
    # The reference fallback ignores it and retains its established ABI.
    assert "unsigned sync_epoch, bool action_mode" in source
    assert "static_cast<unsigned>(cols), true, sync_epoch" in source

    mixer_epoch = "2u * static_cast<unsigned>(layer_idx), action_mode_"
    mlp_epoch = "2u * static_cast<unsigned>(layer_idx) + 1u, action_mode_"
    assert model.count(mixer_epoch) == 2
    assert model.count(mlp_epoch) == 2

    # Both ordinary and packed GateUp MLP paths share the same MLP occurrence.
    assert "const at::Tensor& down_w, int layer_idx, int64_t seq_len" in model
    assert "const at::Tensor& down_w, int layer_idx, int64_t seq_len" in model_header
    assert "lw.gate_w, lw.up_w, lw.down_w, layer_idx, seq_len" in model


def test_model_routes_every_stage1_family_through_the_local_seam():
    model = _text(MODEL)
    model_header = _text(MODEL_HEADER)

    assert '#include "rpu_qwen3_5_lang_source.h"' in model
    for call, minimum in {
        "linear": 1,
        "rmsnorm": 6,
        "all_reduce": 3,
        "conv_prefill": 3,
        "conv_step": 6,
        "cumsum": 1,
        "unit_tril": 1,
        "bmm": 7,
        "silu_mul": 2,
        "fill": 7,
    }.items():
        assert model.count(f"qwen35_lang_source::{call}(") >= minimum

    assert "emit_lang_mlp_pipeline(" in model
    assert "emit_lang_mlp_pipeline(" in model_header
    assert "qwen35_lang_source::base_enabled(action_mode_) &&" in model
    assert "qwen35_lang_source::prefill_rows(seq_len)" in model
