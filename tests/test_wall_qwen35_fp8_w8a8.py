"""Board-free contract, numerical, and NaN-safety tests for FP8 E4M3FN W8A8 (RPU_C3)."""
from __future__ import annotations

from pathlib import Path
import subprocess
import warnings

import pytest
import torch

from rpu_backend.quant import fp8_w8a8 as fp8
from rpu_backend.adapters.wall_qwen35 import fp8_w8a8 as wall_fp8
from rpu_backend.adapters.wall_qwen35 import mxint8 as wall_mx

ROOT = Path(__file__).resolve().parents[1]


def test_rpu_silicon_nan_cliff_and_quantizer_safety():
    """Raw RPU f16->f8e4m3 emits NaN at |x|>=480; quantizers must emit zero NaNs."""
    raw = torch.tensor([0.0, 440.0, 448.0, -448.0, 479.75, 480.0, -480.0, 1000.0], dtype=torch.float16)
    hw = fp8.rpu_hw_half_to_fp8_e4m3fn(raw)
    assert not bool(fp8.is_fp8_nan(hw[:5]).any())
    assert bool(fp8.is_fp8_nan(hw[5:]).all())

    # Edge magnitudes across full FP16 dynamic range (subnormals to 65504 + Layer 23 outliers)
    edges = [
        0.0, 2.0 ** -24, 1e-4, 0.01, 1.0, 16.0, 128.0,
        440.0, 448.0, 480.0, 512.0, 960.7, 1870.6, 2000.0, 32768.0, 65504.0,
    ]
    rows = []
    for val in edges:
        r = torch.zeros(32, dtype=torch.float16)
        r[0] = val
        r[1] = -val
        r[2] = val * 0.5
        rows.append(r)
    x = torch.stack(rows, dim=0)
    q, a_scale = fp8.quantize_rows(x)
    assert q.shape == (len(edges), 32) and q.dtype == torch.uint8
    assert a_scale.shape == (len(edges), 16) and a_scale.dtype == torch.float16
    assert not bool(fp8.is_fp8_nan(q).any()), "quantize_rows produced FP8 NaN!"
    assert bool(torch.isfinite(a_scale).all())
    # Row 0 (all zeros) stays exact zero with zero scale
    assert float(fp8.fp8_e4m3fn_to_float(q[0]).abs().max()) == 0.0 and float(a_scale[0, 0]) == 0.0
    # Broadcast invariant across all 16 lanes of a_scale
    assert torch.equal(a_scale, a_scale[:, :1].expand_as(a_scale))


def test_fp8_col_and_row_gemm_numerical_parity():
    """Verify FP8 W8A8 col-parallel and TP8 row-parallel GEMM parity vs FP32."""
    torch.manual_seed(20261208)
    m, n, k = 32, 256, 256
    x = (torch.randn(m, k) * 2.5).to(torch.float16)
    # Inject a realistic outlier token (like Vision/Lang RMSNorm tail)
    x[7, 13] = torch.tensor(48.0, dtype=torch.float16)
    w = (torch.randn(n, k) * 0.15).to(torch.float16)
    bias = (torch.randn(n) * 0.05).to(torch.float16)

    # Col-parallel: 8 cores, N_local = N/8 = 32, full K = 256
    qa, sa = fp8.quantize_rows(x)
    qw, ws = fp8.quantize_col_weight(w)
    assert qw.numel() == n * k
    assert ws.numel() == n * 32
    assert not bool(fp8.is_fp8_nan(qw).any())
    y_cores = [
        fp8.gemm_core_ref(
            qa, sa, qw, ws, n_local=n // 8, core=c,
            bias_f16=bias[c * (n // 8):(c + 1) * (n // 8)],
        )
        for c in range(8)
    ]
    y_col = torch.cat(y_cores, dim=1).to(torch.float32)
    ref = x.to(torch.float32) @ w.to(torch.float32).t() + bias.to(torch.float32)
    rel_l2_col = float(torch.linalg.norm(y_col - ref) / torch.linalg.norm(ref))
    assert rel_l2_col < 0.045, f"col FP8 rel L2 too high: {rel_l2_col}"

    # Row-parallel TP8: each core owns K_core = K/8 = 32, full N = 256; sum partials
    qw_r, ws_r = fp8.quantize_row_weight(w)
    assert qw_r.numel() == n * k
    assert ws_r.numel() == n * 256
    assert not bool(fp8.is_fp8_nan(qw_r).any())
    k_core = k // 8
    y_sum = torch.zeros(m, n, dtype=torch.float32)
    for c in range(8):
        x_c = x[:, c * k_core:(c + 1) * k_core].contiguous()
        qa_c, sa_c = fp8.quantize_rows(x_c)
        y_c = fp8.gemm_core_ref(
            qa_c, sa_c, qw_r, ws_r, n_local=n, core=c,
            bias_f16=bias if c == 0 else None,
        )
        y_sum += y_c.to(torch.float32)
    rel_l2_row = float(torch.linalg.norm(y_sum - ref) / torch.linalg.norm(ref))
    assert rel_l2_row < 0.045, f"row TP8 FP8 rel L2 too high: {rel_l2_row}"


def test_expected_device_bytes_shapes_and_verifier_contract():
    """Verify exact Vision, Merger, and Language FP8 DDR byte counts and verifier checks."""
    torch.manual_seed(7)
    vis_snap = {
        "q": torch.randn(1024, 1024, dtype=torch.float16),
        "k": torch.randn(1024, 1024, dtype=torch.float16),
        "v": torch.randn(1024, 1024, dtype=torch.float16),
        "up": torch.randn(4096, 1024, dtype=torch.float16),
        "o": torch.randn(1024, 1024, dtype=torch.float16),
        "down": torch.randn(1024, 4096, dtype=torch.float16),
    }
    vis_exp = wall_fp8.expected_vision_device_bytes(vis_snap)
    assert vis_exp["qkv"].numel() == 3072 * 1024 and vis_exp["qkv_scale"].numel() == 3072 * 32
    assert vis_exp["up"].numel() == 4096 * 1024 and vis_exp["up_scale"].numel() == 4096 * 32
    assert vis_exp["o"].numel() == 1024 * 1024 and vis_exp["o_scale"].numel() == 1024 * 256
    assert vis_exp["down"].numel() == 1024 * 4096 and vis_exp["down_scale"].numel() == 1024 * 256

    merger_snap = {
        "fc1": torch.randn(4096, 4096, dtype=torch.float16),
        "fc2": torch.randn(2048, 4096, dtype=torch.float16),
    }
    m_exp = wall_fp8.expected_merger_device_bytes(merger_snap)
    assert m_exp["fc1"].numel() == 4096 * 4096 and m_exp["fc1_scale"].numel() == 4096 * 32
    assert m_exp["fc2"].numel() == 2048 * 4096 and m_exp["fc2_scale"].numel() == 2048 * 256

    device_vis = [vis_exp[k].clone() for k in wall_fp8.VISION_DEVICE_KEYS] + [
        m_exp[k].clone() for k in wall_fp8.MERGER_DEVICE_KEYS
    ]
    wall_fp8.verify_vision_device_weights([vis_snap], merger_snap, device_vis)
    device_vis[0][0] ^= 1
    with pytest.raises(RuntimeError, match="vision layer 0 qkv"):
        wall_fp8.verify_vision_device_weights([vis_snap], merger_snap, device_vis)

    # Language layer (small check via full-attn & GDN exact shapes)
    lang_full = {
        "qkv_or_zba": torch.randn(8192, 2048, dtype=torch.float16),
        "o": torch.randn(2048, 2048, dtype=torch.float16),
        "gateup": torch.randn(12288, 2048, dtype=torch.float16),
        "down": torch.randn(2048, 6144, dtype=torch.float16),
    }
    lf_exp = wall_fp8.expected_lang_device_bytes(lang_full)
    assert lf_exp["qkv_or_zba"].numel() == 8192 * 2048 and lf_exp["qkv_or_zba_scale"].numel() == 8192 * 32
    assert lf_exp["o"].numel() == 2048 * 2048 and lf_exp["o_scale"].numel() == 2048 * 256
    assert lf_exp["gateup"].numel() == 12288 * 2048 and lf_exp["gateup_scale"].numel() == 12288 * 32
    assert lf_exp["down"].numel() == 2048 * 6144 and lf_exp["down_scale"].numel() == 2048 * 256
    device_lang = [lf_exp[k].clone() for k in wall_fp8.LANG_DEVICE_KEYS]
    wall_fp8.verify_lang_device_weights([lang_full], device_lang)
    device_lang[5][0] ^= 1
    with pytest.raises(RuntimeError, match="lang layer 0 gateup_scale"):
        wall_fp8.verify_lang_device_weights([lang_full], device_lang)


def test_precision_resolution_and_fallback(monkeypatch):
    """Independent Vision & Lang fp8_w8a8 resolution + strict fallback semantics."""
    monkeypatch.delenv(wall_mx.PRECISION_ENV, raising=False)
    monkeypatch.delenv(wall_mx.VISION_PRECISION_ENV, raising=False)
    monkeypatch.delenv(wall_mx.LANG_PRECISION_ENV, raising=False)
    monkeypatch.delenv(wall_mx.STRICT_ENV, raising=False)

    monkeypatch.setattr(wall_mx, "_fp8_w8a8_programs_available", lambda kind: True)
    assert wall_mx.resolve_vision_precision("fp8_w8a8") == "fp8_w8a8"
    assert wall_mx.resolve_lang_precision("fp8_w8a8") == "fp8_w8a8"
    assert wall_mx.resolve_precision() == "fp16"

    monkeypatch.setattr(wall_mx, "_fp8_w8a8_programs_available", lambda kind: False)
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        assert wall_mx.resolve_vision_precision("fp8_w8a8") == "fp16"
        assert wall_mx.resolve_lang_precision("fp8_w8a8") == "fp16"
    assert len(caught) == 2

    monkeypatch.setenv(wall_mx.STRICT_ENV, "1")
    with pytest.raises(RuntimeError, match="FP8 W8A8"):
        wall_mx.resolve_vision_precision("fp8_w8a8")
    with pytest.raises(RuntimeError, match="FP8 W8A8"):
        wall_mx.resolve_lang_precision("fp8_w8a8")


@pytest.mark.parametrize("prec", ["w8", "rpu_c3"])
@pytest.mark.parametrize("script,fn,prefix", [
    ("scripts/yicheng_profile.sh", "yicheng_precision", "YICHENG"),
    ("scripts/shunfeng_profile.sh", "shunfeng_precision", "SHUNFENG"),
])
def test_profile_scripts_w8_contract(script, fn, prefix, prec):
    """--prec w8 (and compat alias rpu_c3) maps to Action=mxint8+SPM, Vision=fp8_w8a8, Lang=fp8_w8a8."""
    cmd = (
        f'source "{ROOT / script}" && {fn} {prec} && '
        f'printf "%s\\n" "${{{prefix}_PRECISION_ENV[@]}}" -- "${{{prefix}_PRECISION_ARGS[@]}}"'
    )
    out = subprocess.run(["bash", "-c", cmd], check=True, capture_output=True, text=True).stdout.splitlines()
    assert "RPU_WALL_QWEN35_ACTION_PRECISION=mxint8" in out
    assert "RPU_WALL_QWEN35_VISION_PRECISION=fp8_w8a8" in out
    assert "RPU_WALL_QWEN35_LANG_PRECISION=fp8_w8a8" in out
    assert "RPU_WALL_QWEN35_ACTION_SPM_W=1" in out
    assert "--action-precision" in out and "mxint8" in out


def test_native_cpp_fp8_w8a8_wiring_contract():
    """Verify preload, dispatch registration, pybind probe, and layout hashes in C++."""
    cache_inc = (ROOT / "src/core/rpu_kernel_cache.inc").read_text()
    for name in (
        "fp8_quant_rows_f16",
        "fp8_quant_col_weight_k1024_f16", "fp8_quant_col_weight_k2048_f16", "fp8_quant_col_weight_k4096_f16",
        "fp8_quant_row_weight_k1024_f16", "fp8_quant_row_weight_k2048_f16",
        "fp8_quant_row_weight_k4096_f16", "fp8_quant_row_weight_k6144_f16",
        "lang_qkv_fp8_w8a8", "lang_qkv_zba_fp8_w8a8", "lang_gateup_fp8_w8a8",
        "lang_o_fp8_w8a8", "lang_down_fp8_w8a8",
        "vision_qkv_rope_fp8_w8a8", "vision_up_gelu_fp8_w8a8", "vision_o_fp8_w8a8",
        "vision_down_fp8_w8a8", "merger_fc1_gelu_fp8_w8a8", "merger_fc2_fp8_w8a8",
        "vision_all_reduce_layernorm_fp8",
        "lang_all_reduce_rmsnorm_fp8",
        "lang_silu_mul_fp8_k768",
    ):
        assert f'"{name}"' in cache_inc, f"missing preload entry {name}"

    regs = (ROOT / "src/core/rpu_dispatch_registrations.inc").read_text()
    assert "qwen3_5_quantize_vision_fp8_weights" in regs
    assert "qwen3_5_quantize_lang_fp8_weights" in regs

    pyb = (ROOT / "src/core/rpu_pybind.inc").read_text()
    assert "_source_vision_fp8_w8a8_available" in pyb
    assert "_source_lang_fp8_w8a8_available" in pyb

    vis_cpp = (ROOT / "src/fused/rpu_qwen3_5_vision_model.cpp").read_text()
    assert "0x56465038" in vis_cpp
    lang_cpp = (ROOT / "src/fused/rpu_qwen3_5_model.cpp").read_text()
    assert "0x4c465038" in lang_cpp


def test_vision_fp8_ar_ln_fused_wiring_contract():
    vis_src = (ROOT / "src/fused/rpu_qwen3_5_vision_source.h").read_text()
    vis_cpp = (ROOT / "src/fused/rpu_qwen3_5_vision_model.cpp").read_text()
    assert "fp8_ar_ln_available()" in vis_src
    assert "all_reduce_layernorm_fp8(" in vis_src
    assert vis_cpp.count("source::all_reduce_layernorm_fp8(") == 2
    assert "fp8_ln1_prequant" in vis_cpp and "fp8_ln2_fused" in vis_cpp


def test_lang_fp8_p3_fused_wiring_contract():
    lang_src = (ROOT / "src/fused/rpu_qwen3_5_lang_packed_source.h").read_text()
    lang_cpp = (ROOT / "src/fused/rpu_qwen3_5_model.cpp").read_text()
    assert "fp8_ar_rmsnorm_available()" in lang_src
    assert "fp8_silu_mul_k768_available()" in lang_src
    assert "all_reduce_rmsnorm_fp8(" in lang_src
    assert "silu_mul_fp8_k768(" in lang_src
    assert lang_cpp.count("qwen35_lang_packed_source::all_reduce_rmsnorm_fp8(") == 3
    assert lang_cpp.count("qwen35_lang_packed_source::silu_mul_fp8_k768(") == 1
    assert "fp8_ln1_prequant" in lang_cpp and "fp8_ln2_prequant" in lang_cpp
