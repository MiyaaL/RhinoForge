"""CPU reference for RPU Per-Token x Per-Channel FP8 E4M3FN W8A8 (RPU_C3 route).

Bit-exact mirror of ``rpu_ops/include/rpu_ops/fp8_w8a8_reference.hpp`` and the
device programs in ``rpu_ops/kernels/quant/fp8_*.rc``:
  - Strict OCP FP8 E4M3FN round-to-nearest-even encoding/decoding
  - Models the board-verified RPU silicon f16 -> f8e4m3 NaN cliff:
    ``|x| >= 480.0`` produces ``0x7f`` / ``0xff`` (NaN, non-saturating)
  - Exact two-power-of-two + reciprocal scaling to 440.0 + ``[-448, +448]``
    clamp guard before narrow write
  - Exact DDR column-parallel and row-parallel tile + replicated scale layouts
  - Exact FP32 VMAT accumulation with hardware ``scale_allch = 2^-12`` and
    FP16 ``sw`` / ``sa`` epilogue
"""
from __future__ import annotations

from functools import lru_cache
import torch

SAFE_MAX = 440.0
CLAMP_MAX = 448.0
RPU_NAN_CLIFF = 480.0
ACT_SCALE_FACTOR = 16.0 / 440.0
WEIGHT_SCALE_FACTOR = 256.0 / 440.0
VMAT_SCALE_ALLCH = 1.0 / 4096.0  # 2^-12
FP8_POS_NAN = 0x7F
FP8_NEG_NAN = 0xFF


@lru_cache(maxsize=1)
def _fp8_decode_table() -> torch.Tensor:
    """256-entry float32 decode LUT for OCP FP8 E4M3FN (0x7f/0xff -> NaN)."""
    vals = torch.empty(256, dtype=torch.float32)
    for b in range(256):
        sign = (b >> 7) & 1
        exp = (b >> 3) & 0xF
        mant = b & 0x7
        if exp == 0xF and mant == 0x7:
            vals[b] = float("nan")
            continue
        if exp == 0:
            v = float(mant) * (2.0 ** -9)
        else:
            v = (1.0 + float(mant) / 8.0) * (2.0 ** (exp - 7))
        vals[b] = -v if sign else v
    return vals


@lru_cache(maxsize=1)
def _rpu_hw_f16_to_fp8_mag_lut() -> torch.Tensor:
    """32768-entry LUT mapping unsigned FP16 magnitude bits -> 7-bit E4M3FN code.

    Vectorized exact IEEE round-to-nearest-even over all 127 finite non-negative
    codes (0x00..0x7e), mapping |x| >= 480.0, Inf, and NaN to 0x7f (NaN).
    """
    codes = torch.arange(0, 0x7F, dtype=torch.int64)  # 0..126
    dec = _fp8_decode_table()[:0x7F]  # [127], strictly ascending
    mag_bits = torch.arange(0, 32768, dtype=torch.int16)
    x = mag_bits.view(torch.float16).to(torch.float32)  # [32768]

    # Midpoints between adjacent finite codes; searchsorted locates nearest.
    mids = 0.5 * (dec[:-1] + dec[1:])  # [126]
    idx = torch.searchsorted(mids, x, right=False)  # [32768] in 0..126
    # Tie-break exact midpoints to even code (code & 1 == 0):
    # If x == mids[k], searchsorted(right=False) picks k; if k is odd, pick k+1.
    in_bounds = idx < 126
    tie = torch.zeros_like(in_bounds)
    tie[in_bounds] = (x[in_bounds] == mids[idx[in_bounds]]) & ((idx[in_bounds] & 1) == 1)
    idx = idx + tie.to(torch.int64)

    out = codes[idx].to(torch.uint8)
    nan_mask = torch.isnan(x) | torch.isinf(x) | (x >= RPU_NAN_CLIFF)
    out[nan_mask] = FP8_POS_NAN
    return out


def is_fp8_nan(q: torch.Tensor) -> torch.Tensor:
    """Boolean mask of FP8 E4M3FN NaN codes (0x7f or 0xff)."""
    return (q.to(torch.uint8) & 0x7F) == FP8_POS_NAN


def fp8_e4m3fn_to_float(q: torch.Tensor) -> torch.Tensor:
    """Decode uint8 FP8 E4M3FN tensor to exact float32."""
    lut = _fp8_decode_table().to(q.device)
    return lut[q.to(torch.uint8).to(torch.int64)]


def rpu_hw_half_to_fp8_e4m3fn(x: torch.Tensor) -> torch.Tensor:
    """Convert FP16 tensor to uint8 FP8 E4M3FN using exact RPU silicon semantics."""
    h = x.to(torch.float16).contiguous()
    bits = h.view(torch.int16).to(torch.int32) & 0xFFFF
    sign = ((bits >> 15) & 1) << 7
    mag = bits & 0x7FFF
    lut = _rpu_hw_f16_to_fp8_mag_lut().to(h.device)
    return (sign.to(torch.uint8) | lut[mag.to(torch.int64)])


def _pow2_fp16_from_exp(k: torch.Tensor) -> torch.Tensor:
    """Exact FP16 power-of-two 2^k for integer k in [-24, 15]."""
    bits = torch.zeros_like(k, dtype=torch.int32)
    normal = k >= -14
    sub = (~normal) & (k >= -24)
    bits[normal] = (k[normal] + 15) << 10
    bits[sub] = 1 << (k[sub] + 24)
    return bits.to(torch.int16).view(torch.float16)


def _extract_fp16_exp(mag_bits: torch.Tensor) -> torch.Tensor:
    """Floor(log2(mag)) for non-zero FP16 magnitude bits (int32 in 1..0x7bff)."""
    exp_field = (mag_bits >> 10) & 0x1F
    normal = exp_field != 0
    out = torch.empty_like(mag_bits, dtype=torch.int32)
    out[normal] = exp_field[normal] - 15
    sub_mask = ~normal
    if bool(sub_mask.any()):
        # Subnormal mantissa is 1..1023 -> floor(log2(mant)) - 24
        m = mag_bits[sub_mask].to(torch.float32).clamp(min=1.0)
        out[sub_mask] = torch.floor(torch.log2(m)).to(torch.int32) - 24
    return out


def _quantize_rows_impl(x: torch.Tensor):
    """Core per-row quantizer matching ``fp8_common.h`` bit-for-bit."""
    if x.dim() != 2 or x.size(1) % 16 != 0:
        raise ValueError(f"Expected 2D [M, K] with K % 16 == 0, got {tuple(x.shape)}")
    h = x.to(device="cpu", dtype=torch.float16).contiguous()
    bits = h.view(torch.int16).to(torch.int32) & 0xFFFF
    mag = bits & 0x7FFF  # [M, K]
    amax_bits = mag.amax(dim=1)  # [M], exact max over FP16 magnitudes
    amax_h = amax_bits.to(torch.int16).view(torch.float16)  # [M]

    nonzero = amax_bits != 0
    neg_f = torch.zeros_like(amax_bits, dtype=torch.int32)
    if bool(nonzero.any()):
        neg_f[nonzero] = -_extract_fp16_exp(amax_bits[nonzero])
    e1 = neg_f.clamp(-14, 14)
    e2 = neg_f - e1
    p1_h = _pow2_fp16_from_exp(e1)  # [M]
    p2_h = _pow2_fp16_from_exp(e2)  # [M]

    # norm_val = max(1.0, fp16(fp16(amax_h * p2_h) * p1_h))
    t_norm = ((amax_h.to(torch.float32) * p2_h.to(torch.float32)).to(torch.float16).to(torch.float32)
              * p1_h.to(torch.float32)).to(torch.float16).to(torch.float32)
    norm_val = torch.clamp(t_norm, min=1.0)
    rec_h = (1.0 / norm_val).to(torch.float16)
    inv_m_h = (rec_h.to(torch.float32) * SAFE_MAX).to(torch.float16)
    inv_m_h = torch.where(nonzero, inv_m_h, torch.zeros_like(inv_m_h))

    # Scaled FP16 values with explicit [-448, +448] NaN-cliff guard
    y = (h.to(torch.float32) * p2_h[:, None].to(torch.float32)).to(torch.float16)
    y = (y.to(torch.float32) * p1_h[:, None].to(torch.float32)).to(torch.float16)
    y = (y.to(torch.float32) * inv_m_h[:, None].to(torch.float32)).to(torch.float16)
    y = y.clamp(-CLAMP_MAX, CLAMP_MAX)
    # RPU VALU add(..., +0.0) canonicalizes -0.0 -> +0.0 (IEEE 754).
    y = torch.where(y == 0, torch.zeros_like(y), y)
    q = rpu_hw_half_to_fp8_e4m3fn(y)

    act_factor_h = torch.tensor(ACT_SCALE_FACTOR, dtype=torch.float16).to(torch.float32)
    wt_factor_h = torch.tensor(WEIGHT_SCALE_FACTOR, dtype=torch.float16).to(torch.float32)
    act_scale_h = (amax_h.to(torch.float32) * act_factor_h).to(torch.float16)
    wt_scale_h = (amax_h.to(torch.float32) * wt_factor_h).to(torch.float16)
    return q, act_scale_h, wt_scale_h


def quantize_rows(x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    """Quantize [M, K] FP16 activations -> (q [M, K] uint8, a_scale [M, 16] float16)."""
    q, act_scale_h, _ = _quantize_rows_impl(x)
    a_scale = act_scale_h[:, None].expand(x.size(0), 16).contiguous()
    return q, a_scale


def quantize_col_weight(weight: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    """Quantize logical col-parallel [N, K] FP16 -> (q_ddr uint8, ws_ddr uint8).

    DDR layouts (32B-paired K tiles for full DDR VLD bandwidth):
      - q_ddr:  [N/128, K/32, 8, 16, 32] uint8 -> flat N*K bytes
      - ws_ddr: [N/128, 8, 16, 16] float16 -> flat N*32 bytes
    """
    n, k = weight.shape
    if n % 128 != 0 or k % 32 != 0:
        raise ValueError(f"col weight must have N%128==0 and K%32==0, got {(n, k)}")
    q, _, sw = _quantize_rows_impl(weight)  # q: [N, K], sw: [N]
    nj, kc = n // 128, k // 32
    q_ddr = (
        q.view(8, nj, 16, kc, 32)
        .permute(1, 3, 0, 2, 4)
        .contiguous()
        .reshape(-1)
    )
    ws_h = (
        sw.view(8, nj, 16)
        .permute(1, 0, 2)
        .unsqueeze(2)
        .expand(nj, 8, 16, 16)
        .contiguous()
    )
    ws_ddr = ws_h.view(torch.uint8).reshape(-1)
    return q_ddr, ws_ddr


def quantize_row_weight(weight: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    """Quantize logical row-parallel [N, K] FP16 with per-(core, ch) scaling.

    DDR layouts (32B-paired K tiles for full DDR VLD bandwidth):
      - q_ddr:  [N/16, K_core/32, 8, 16, 32] uint8 -> flat N*K bytes
      - ws_ddr: [N/16, 8, 16, 16] float16 -> flat N*256 bytes
    """
    n, k = weight.shape
    if n % 16 != 0 or k % 256 != 0:
        raise ValueError(f"row weight must have N%16==0 and K%256==0, got {(n, k)}")
    nblocks = n // 16
    k_core = k // 8
    kc = k_core // 32
    # Quantize each (row, core) K/8 slice independently: [N * 8, K_core]
    w_slices = weight.to(device="cpu", dtype=torch.float16).view(n, 8, k_core).reshape(n * 8, k_core)
    q_slices, _, sw_slices = _quantize_rows_impl(w_slices)
    q_ddr = (
        q_slices.view(nblocks, 16, 8, kc, 32)
        .permute(0, 3, 2, 1, 4)
        .contiguous()
        .reshape(-1)
    )
    ws_h = (
        sw_slices.view(nblocks, 16, 8)
        .permute(0, 2, 1)
        .unsqueeze(2)
        .expand(nblocks, 8, 16, 16)
        .contiguous()
    )
    ws_ddr = ws_h.view(torch.uint8).reshape(-1)
    return q_ddr, ws_ddr


def gemm_core_ref(
    qa: torch.Tensor,
    a_scale: torch.Tensor,
    qw_ddr: torch.Tensor,
    ws_ddr: torch.Tensor,
    *,
    n_local: int,
    core: int,
    bias_f16: torch.Tensor | None = None,
) -> torch.Tensor:
    """Per-core FP8 W8A8 GEMM reference matching hardware FP32 VMAT + FP16 epilogue."""
    m, k_local = qa.shape
    nt = n_local // 16
    kc = k_local // 32
    af = fp8_e4m3fn_to_float(qa)  # [M, K_local]
    w_tiles = qw_ddr.view(nt, kc, 8, 16, 32)[:, :, core, :, :]  # [nt, kc, 16, 32]
    wf = fp8_e4m3fn_to_float(w_tiles.permute(0, 2, 1, 3).reshape(n_local, k_local))
    acc = af @ wf.t()  # [M, N_local] in FP32
    r_h = (acc * VMAT_SCALE_ALLCH).to(torch.float16)
    ws_h = ws_ddr.view(torch.float16).view(nt, 8, 16, 16)[:, core, 0, :].reshape(1, n_local)
    sa_h = a_scale[:, 0:1].to(torch.float16)
    y_h = (r_h.to(torch.float32) * ws_h.to(torch.float32)).to(torch.float16)
    y_h = (y_h.to(torch.float32) * sa_h.to(torch.float32)).to(torch.float16)
    if bias_f16 is not None:
        y_h = (y_h.to(torch.float32) + bias_f16.to(torch.float16).reshape(1, n_local).to(torch.float32)).to(torch.float16)
    return y_h
