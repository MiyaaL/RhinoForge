"""MXINT8 W8A16 Wall language prefill: strided scale references, device-weight
verification and install guards (board-free)."""

from pathlib import Path
from types import SimpleNamespace

import pytest
import torch

from rpu_backend.adapters.wall_qwen35 import mxint8 as wall_mx
from rpu_backend.quant import mxint8 as mx

ROOT = Path(__file__).resolve().parents[1]


def test_column_strided_scales_match_the_fixed_k_quantizer_layout():
    # The exact-stride case is the existing col_scales layout (K=1024).
    e = torch.randint(97, 135, (1024, 32), dtype=torch.uint8)
    assert torch.equal(mx.col_scales_strided(e, 32), mx.col_scales(e))
    # lang col GEMMs (qkv / qkv_zba / gateup, K=2048 -> 64 scale bytes per
    # row): same [N/128][core][16 n][blocks] swizzle with the live bytes in
    # place; a larger stride only zero-pads on the right.
    e = torch.randint(97, 135, (1024, 64), dtype=torch.uint8)
    strided = mx.col_scales_strided(e, 64)
    assert strided.shape == (1024, 64)
    padded = mx.col_scales_strided(e, 80)
    assert padded.shape == (1024, 80)
    assert torch.equal(padded[:, :64], strided) and not padded[:, 64:].any()
    with pytest.raises(ValueError):
        mx.col_scales_strided(e, 72)  # stride must stay a multiple of 16
    with pytest.raises(ValueError):
        mx.col_scales_strided(e, 48)  # stride must cover K/32


def test_row_strided_scales_match_the_fixed_k_quantizer_layout():
    # lang o (row K2048): stride 16 is the exact case, so it must equal
    # row_scales.
    e = torch.randint(97, 135, (2048, 64), dtype=torch.uint8)
    assert torch.equal(mx.row_scales_strided(e, 16), mx.row_scales(e))
    # lang down (row K6144): 48 live bytes per row group padded to a 64 byte
    # stride in the [N/32][core][16 n][stride] layout.
    e = torch.randint(97, 135, (2048, 192), dtype=torch.uint8)
    down = mx.row_scales_strided(e, 64)
    assert down.shape == (4 * 2048 * 64,)
    live = (e.reshape(64, 2, 16, 8, 24).permute(0, 3, 2, 1, 4)
            .reshape(64, 8, 16, 48))
    assert torch.equal(down.view(64, 8, 16, 64)[:, :, :, :48], live)
    assert not down.view(64, 8, 16, 64)[:, :, :, 48:].any()
    with pytest.raises(ValueError):
        mx.row_scales_strided(e, 8)   # stride must cover K/128
    with pytest.raises(ValueError):
        mx.row_scales_strided(e, 40)  # stride must stay a multiple of 16


def _layer(is_full: bool, seed: int):
    """Untouched CPU FP16 decoder layer with the checkpoint's GEMM shapes."""
    generator = torch.Generator().manual_seed(seed)

    def weight(rows, k):
        return (torch.randn(rows, k, generator=generator) * 0.05).half()

    def linear(rows, k):
        return SimpleNamespace(data=weight(rows, k))

    layer = SimpleNamespace(mlp=SimpleNamespace(
        gate_proj=SimpleNamespace(weight=linear(6144, 2048)),
        up_proj=SimpleNamespace(weight=linear(6144, 2048)),
        down_proj=SimpleNamespace(weight=linear(2048, 6144)),
    ))
    if is_full:
        layer.self_attn = SimpleNamespace(
            q_proj=SimpleNamespace(weight=linear(4096, 2048)),
            k_proj=SimpleNamespace(weight=linear(512, 2048)),
            v_proj=SimpleNamespace(weight=linear(512, 2048)),
            o_proj=SimpleNamespace(weight=linear(2048, 2048)),
        )
    else:
        layer.linear_attn = SimpleNamespace(
            in_proj_qkv=SimpleNamespace(weight=linear(6144, 2048)),
            in_proj_z=SimpleNamespace(weight=linear(2048, 2048)),
            in_proj_b=SimpleNamespace(weight=linear(16, 2048)),
            in_proj_a=SimpleNamespace(weight=linear(16, 2048)),
        )
    return layer


def _snapshot(is_full: bool, seed: int):
    """Pre-conversion weight snapshot of one fake layer (see _prepare_wall_
    planar_lang_source_weights: assembled packed tensors plus raw o/down)."""
    from rpu_backend.adapters.qwen3_5.text import (
        _assemble_wall_full_qkv_weight,
        _assemble_wall_gdn_qkv_zba_weight,
        _assemble_wall_gateup_weight,
    )

    layer = _layer(is_full, seed)
    snapshot = {}
    if is_full:
        snapshot["qkv"] = _assemble_wall_full_qkv_weight(layer)
        snapshot["o"] = layer.self_attn.o_proj.weight.data
    else:
        snapshot["qkv_zba"] = _assemble_wall_gdn_qkv_zba_weight(layer)
    snapshot["gateup"] = _assemble_wall_gateup_weight(layer)
    snapshot["down"] = layer.mlp.down_proj.weight.data
    return snapshot


def test_lang_device_weight_verification_accepts_exact_bytes_and_names_a_difference():
    sources = [_snapshot(False, 1), _snapshot(True, 2)]
    device = []
    for entry in sources:
        expected = wall_mx.expected_lang_device_bytes(entry)
        device += [expected.get(key, torch.empty(0, dtype=torch.uint8)).clone()
                   for key in wall_mx.LANG_DEVICE_KEYS]
    wall_mx.verify_lang_device_weights(sources, device)
    device[wall_mx.LANG_DEVICE_KEYS.index("down_scale")][41] ^= 1
    with pytest.raises(RuntimeError, match=r"layer 0 down_scale: .*\(1 of .* bytes\)"):
        wall_mx.verify_lang_device_weights(sources, device)


def test_lang_precision_resolution_follows_the_action_environment(monkeypatch):
    monkeypatch.delenv(wall_mx.LANG_PRECISION_ENV, raising=False)
    monkeypatch.delenv(wall_mx.PRECISION_ENV, raising=False)
    assert wall_mx.resolve_lang_precision() == "fp16"
    # The Action environment turns the language prefill on as well.
    monkeypatch.setenv(wall_mx.PRECISION_ENV, "mxint8")
    assert wall_mx.resolve_lang_precision() == "mxint8"
    # An explicit argument and the dedicated env both win over the Action env.
    assert wall_mx.resolve_lang_precision("fp16") == "fp16"
    monkeypatch.setenv(wall_mx.LANG_PRECISION_ENV, "fp16")
    assert wall_mx.resolve_lang_precision() == "fp16"
    monkeypatch.setenv(wall_mx.LANG_PRECISION_ENV, "mxint8")
    monkeypatch.setenv(wall_mx.PRECISION_ENV, "fp16")
    assert wall_mx.resolve_lang_precision() == "mxint8"
    with pytest.raises(ValueError):
        wall_mx.resolve_lang_precision("int8")
    monkeypatch.setenv(wall_mx.LANG_VERIFY_ENV, "2")
    with pytest.raises(ValueError):
        wall_mx.lang_verify_requested()


def test_lang_mxint8_native_contract_is_wired():
    model = (ROOT / "src/fused/rpu_qwen3_5_model.cpp").read_text()
    packed = (ROOT / "src/fused/rpu_qwen3_5_lang_packed_source.h").read_text()
    # Weights are quantized on the device from the installed packed source
    # weights, every base-GEMM site has an MXINT8 arm, and the cold mode is
    # part of the Graph layout identity.
    assert "quantize_lang_mxint8_weights" in model
    assert "gemm_mxint8(" in packed
    assert "linear_mxint8(" in model
    source = (ROOT / "src/fused/rpu_qwen3_5_lang_source.h").read_text()
    # The streamed entries are dispatched from the packed bridge; the
    # full-K o/down entries from the linear seam.
    for entry in ("LangQkvMxint8", "LangQkvZbaMxint8", "LangGateUpMxint8"):
        assert entry in packed
    assert "LangOMxint8" in source and "LangDownMxint8" in source
    assert "if (wall_lang_mxint8_) hash = detail::layout_mix" in model
    registrations = (ROOT / "src/core/rpu_dispatch_registrations.inc").read_text()
    assert registrations.count('"qwen3_5_quantize_lang_mxint8_weights') == 1
    assert "TORCH_FN(rpu_qwen3_5_quantize_lang_mxint8_weights)" in registrations
    # Every new program is preloaded into the named-kernel cache.
    cache = (ROOT / "src/core/rpu_kernel_cache.inc").read_text()
    for name in ("mxint8_quant_col_weight_k2048_f16", "mxint8_quant_row_weight_f16",
                 "mxint8_quant_row_weight_k6144_f16", "lang_qkv_mxint8",
                 "lang_qkv_zba_mxint8", "lang_gateup_mxint8",
                 "lang_o_mxint8", "lang_down_mxint8"):
        assert f'"{name}"' in cache
    # The row quantizer stays shared with the Action block through one
    # OR-gated entry (whitespace-normalized for the wrapped condition).
    assert ("action_fusion_enabled() || source.lang"
            in " ".join(cache.split()))
