"""MXINT8 W8A16 Wall vision tower + merger: device-weight verification, the
QKV logical-matrix composition and install guards (board-free)."""

from pathlib import Path

import pytest
import torch

from rpu_backend.adapters.wall_qwen35 import mxint8 as wall_mx
from rpu_backend.quant import mxint8 as mx

ROOT = Path(__file__).resolve().parents[1]


def test_vision_column_scales_use_the_fixed_k_quantizer_strides():
    # Vision qkv / up (col, K=1024 -> 32 scale bytes): stride 32 is the exact
    # existing col_scales layout.
    e = torch.randint(97, 135, (1024, 32), dtype=torch.uint8)
    assert torch.equal(mx.col_scales_strided(e, 32), mx.col_scales(e))
    # Merger fc1 (col, K=4096 -> 128 live bytes): stride 128 carries the live
    # bytes unpadded; a larger stride only zero-pads on the right.
    e = torch.randint(97, 135, (4096, 128), dtype=torch.uint8)
    strided = mx.col_scales_strided(e, 128)
    assert strided.shape == (4096, 128)
    padded = mx.col_scales_strided(e, 144)
    assert padded.shape == (4096, 144)
    assert torch.equal(padded[:, :128], strided) and not padded[:, 128:].any()
    with pytest.raises(ValueError):
        mx.col_scales_strided(e, 120)  # stride must cover K/32
    with pytest.raises(ValueError):
        mx.col_scales_strided(e, 112)  # stride must stay a multiple of 16


def test_vision_row_scales_use_the_fixed_k_quantizer_strides():
    # Vision o (row, K=1024): 8 live bytes per row group padded to a 16 byte
    # stride in the [N/32][core][16 n][stride] layout.
    e = torch.randint(97, 135, (1024, 32), dtype=torch.uint8)
    o = mx.row_scales_strided(e, 16)
    assert o.shape == (32 * 8 * 16 * 16,)  # n-tiles * cores * n * stride
    live = (e.reshape(32, 2, 16, 8, 4).permute(0, 3, 2, 1, 4)
            .reshape(32, 8, 16, 8))
    assert torch.equal(o.view(32, 8, 16, 16)[:, :, :, :8], live)
    assert not o.view(32, 8, 16, 16)[:, :, :, 8:].any()
    # Vision down / merger fc2 (row, K=4096): 32 live bytes equal the stride,
    # so the reference is the natural permutation with no padding.
    e = torch.randint(97, 135, (1024, 128), dtype=torch.uint8)
    down = mx.row_scales_strided(e, 32).reshape(-1)
    assert down.shape == (1024 * 128,)
    live = (e.reshape(32, 2, 16, 8, 16).permute(0, 3, 2, 1, 4)
            .reshape(32, 8, 16, 32))
    assert torch.equal(down.view(32, 8, 16, 32), live)
    with pytest.raises(ValueError):
        mx.row_scales_strided(e, 16)  # stride must cover K/128
    with pytest.raises(ValueError):
        mx.row_scales_strided(e, 24)  # stride must stay a multiple of 16


def test_vision_qkv_full_interleaves_the_per_core_q_k_v_slices():
    # The production column lattice concatenates the per-projection tiles
    # along the N-block axis, so logical row 384c + 128j + r holds projection
    # j's row c*128 + r (the same interleave as the per-core [8, 384] bias).
    generator = torch.Generator().manual_seed(3)
    base = (torch.randn(1024, 1024, generator=generator) * 100).half()
    q, k, v = base, base + 1, base + 2
    full = wall_mx._vision_qkv_full({"q": q, "k": k, "v": v})
    assert full.shape == (3072, 1024)
    for core in (0, 3, 7):
        for projection, source in enumerate((q, k, v)):
            start = core * 384 + projection * 128
            rows = full[start:start + 128]
            expected = source[core * 128:core * 128 + 128]
            assert torch.equal(rows, expected)


def _layer_snapshot(seed: int):
    """Pre-swizzle logical FP16 weights of one fake vision layer."""
    generator = torch.Generator().manual_seed(seed)

    def weight(rows, k):
        return (torch.randn(rows, k, generator=generator) * 0.05).half()

    return {"q": weight(1024, 1024), "k": weight(1024, 1024),
            "v": weight(1024, 1024), "up": weight(4096, 1024),
            "o": weight(1024, 1024), "down": weight(1024, 4096)}


def _merger_snapshot(seed: int):
    generator = torch.Generator().manual_seed(seed)

    def weight(rows, k):
        return (torch.randn(rows, k, generator=generator) * 0.05).half()

    return {"fc1": weight(4096, 4096), "fc2": weight(2048, 4096)}


def test_vision_device_weight_verification_accepts_exact_bytes_and_names_a_difference():
    layers = [_layer_snapshot(1), _layer_snapshot(2)]
    merger = _merger_snapshot(3)
    device = []
    for entry in layers:
        expected = wall_mx.expected_vision_device_bytes(entry)
        device += [expected[key].clone() for key in wall_mx.VISION_DEVICE_KEYS]
    device += [wall_mx.expected_merger_device_bytes(merger)[key].clone()
               for key in wall_mx.MERGER_DEVICE_KEYS]
    wall_mx.verify_vision_device_weights(layers, merger, device)
    device[wall_mx.VISION_DEVICE_KEYS.index("qkv_scale")][41] ^= 1
    with pytest.raises(RuntimeError, match=r"vision layer 0 qkv_scale: .*\(1 of .* bytes\)"):
        wall_mx.verify_vision_device_weights(layers, merger, device)
    # A corrupt merger byte is reported against the appended merger slots.
    device[wall_mx.VISION_DEVICE_KEYS.index("qkv_scale")][41] ^= 1
    base = len(wall_mx.VISION_DEVICE_KEYS) * len(layers)
    device[base + wall_mx.MERGER_DEVICE_KEYS.index("fc2")][17] ^= 1
    with pytest.raises(RuntimeError, match=r"vision merger fc2: .*\(1 of .* bytes\)"):
        wall_mx.verify_vision_device_weights(layers, merger, device)


def test_vision_and_lang_precision_resolution_are_independent_of_action(monkeypatch):
    # Each module precision is resolved strictly from its own argument or env.
    monkeypatch.setattr(wall_mx, "_mxint8_programs_available", lambda kind: True)
    monkeypatch.delenv(wall_mx.VISION_PRECISION_ENV, raising=False)
    monkeypatch.delenv(wall_mx.LANG_PRECISION_ENV, raising=False)
    monkeypatch.delenv(wall_mx.PRECISION_ENV, raising=False)
    assert wall_mx.resolve_precision() == "fp16"
    assert wall_mx.resolve_vision_precision() == "fp16"
    assert wall_mx.resolve_lang_precision() == "fp16"
    # Enabling Action MXINT8 must NOT silently switch Vision or Language.
    monkeypatch.setenv(wall_mx.PRECISION_ENV, "mxint8")
    assert wall_mx.resolve_precision() == "mxint8"
    assert wall_mx.resolve_vision_precision() == "fp16"
    assert wall_mx.resolve_lang_precision() == "fp16"
    # Dedicated env and explicit argument control Vision independently.
    monkeypatch.setenv(wall_mx.VISION_PRECISION_ENV, "mxint8")
    monkeypatch.setenv(wall_mx.PRECISION_ENV, "fp16")
    assert wall_mx.resolve_precision() == "fp16"
    assert wall_mx.resolve_vision_precision() == "mxint8"
    assert wall_mx.resolve_vision_precision("fp16") == "fp16"
    with pytest.raises(ValueError):
        wall_mx.resolve_vision_precision("int8")
    with pytest.raises(ValueError):
        wall_mx.resolve_lang_precision("int8")
    monkeypatch.setenv(wall_mx.VISION_VERIFY_ENV, "2")
    with pytest.raises(ValueError):
        wall_mx.vision_verify_requested()


def test_vision_mxint8_falls_back_to_fp16_when_programs_are_absent(monkeypatch):
    # When MXINT8 programs are excluded from rpu_ops, a requested MXINT8 tower
    # degrades to fp16 instead of failing; strict mode keeps the hard failure.
    monkeypatch.setattr(wall_mx, "_mxint8_programs_available", lambda kind: False)
    monkeypatch.delenv(wall_mx.STRICT_ENV, raising=False)
    monkeypatch.setenv(wall_mx.VISION_PRECISION_ENV, "mxint8")
    with pytest.warns(RuntimeWarning, match="Falling back to fp16"):
        assert wall_mx.resolve_vision_precision() == "fp16"
    monkeypatch.setenv(wall_mx.STRICT_ENV, "1")
    with pytest.raises(RuntimeError, match="Falling back to fp16"):
        wall_mx.resolve_vision_precision()


def test_yicheng_profile_precision_modes():
    import subprocess
    script = ROOT / "scripts/yicheng_profile.sh"
    for mode, want_act, want_vis, want_lang in (
        ("fp16", "fp16", "fp16", "fp16"),
        ("action_mxint8", "mxint8", "fp16", "fp16"),
        ("mxint8", "mxint8", "mxint8", "fp16"),
    ):
        out = subprocess.check_output(
            ["bash", "-c",
             f'source "{script}" && yicheng_precision "{mode}" && '
             'printf "%s\n" "${YICHENG_PRECISION_ENV[@]}" "---" "${YICHENG_PRECISION_ARGS[@]}"'],
            text=True,
        )
        assert f"RPU_WALL_QWEN35_ACTION_PRECISION={want_act}" in out
        assert f"RPU_WALL_QWEN35_VISION_PRECISION={want_vis}" in out
        assert f"RPU_WALL_QWEN35_LANG_PRECISION={want_lang}" in out
        assert f"--action-precision\n{want_act}" in out


def test_vision_mxint8_native_contract_is_wired():
    model = (ROOT / "src/fused/rpu_qwen3_5_vision_model.cpp").read_text()
    source_h = (ROOT / "src/fused/rpu_qwen3_5_vision_source.h").read_text()
    # Weights are quantized on the device from the installed production tiles,
    # every GEMM site has an MXINT8 arm, and the cold mode is part of the
    # Graph layout identity.
    assert "quantize_vision_mxint8_weights" in model
    assert "qkv_rope_mxint8(" in model
    assert "up_gelu_mxint8(" in model
    assert "merger_fc1_gelu_mxint8(" in model
    assert model.count("linear_mxint8(") >= 3  # tower o/down and merger fc2
    assert "linear_mxint8(" in source_h
    assert "if (wall_vision_mxint8_) hash = detail::layout_mix(hash, 0x564d5838)" in model
    registrations = (ROOT / "src/core/rpu_dispatch_registrations.inc").read_text()
    assert registrations.count('"qwen3_5_quantize_vision_mxint8_weights') == 1
    assert "TORCH_FN(rpu_qwen3_5_quantize_vision_mxint8_weights)" in registrations
    # Every new program is preloaded into the named-kernel cache.
    cache = (ROOT / "src/core/rpu_kernel_cache.inc").read_text()
    for name in ("mxint8_quant_col_weight_f16", "mxint8_quant_col_weight_k4096_f16",
                 "mxint8_quant_row_weight_k1024_f16", "mxint8_quant_row_weight_k4096_f16",
                 "vision_qkv_rope_mxint8", "vision_up_gelu_mxint8",
                 "vision_o_mxint8", "vision_down_mxint8",
                 "merger_fc1_gelu_mxint8", "merger_fc2_mxint8"):
        assert f'"{name}"' in cache
