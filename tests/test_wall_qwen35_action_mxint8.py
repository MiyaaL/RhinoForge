"""MXINT8 W8A16 Wall Action: quantization rule, kernel tile layouts, device-weight
verification and install guards (board-free)."""

from pathlib import Path
from types import SimpleNamespace

import pytest
import torch

from rpu_backend.adapters.wall_qwen35 import action
from rpu_backend.adapters.wall_qwen35 import mxint8 as wall_mx
from rpu_backend.quant import mxint8 as mx

ROOT = Path(__file__).resolve().parents[1]


def _block(fill, index=None, peak=None):
    x = torch.full((1, 32), fill, dtype=torch.float16)
    if index is not None:
        x[0, index] = peak
    return x


def test_rule_never_clips_and_matches_the_device_boundaries():
    # amax 1.984375 = 127 * 2^-6 keeps e = -6; anything above takes e = -5.
    q, e = mx.quantize_rows(_block(1.0, 3, 1.984375))
    assert int(e) - mx.SCALE_BIAS == -6 and torch.equal(mx.dequantize_rows(q, e), _block(1.0, 3, 1.984375).float())
    assert q.view(torch.int8)[0, 3] == 127 and q.view(torch.int8)[0, 0] == 64
    q, e = mx.quantize_rows(_block(1.0, 3, 1.990234375))
    assert int(e) - mx.SCALE_BIAS == -5 and mx.dequantize_rows(q, e)[0, 3] == 2.0
    # Largest FP16 amax, zero block, smallest subnormal amax (e = -30 exactly).
    assert int(mx.quantize_rows(_block(1.0, 9, 65504.0))[1]) - mx.SCALE_BIAS == 10
    assert int(mx.quantize_rows(_block(0.0))[1]) - mx.SCALE_BIAS == -30
    tiny = _block(0.0, 7, 0.0)
    tiny.view(torch.int16)[0, 7] = 1
    q, e = mx.quantize_rows(tiny)
    assert int(e) - mx.SCALE_BIAS == -30 and q.view(torch.int8)[0, 7] == 64
    # The stored bytes decode as OCP MXINT8: X = 2^(byte - 127), elements q * 2^-6.
    q, e = mx.quantize_rows(_block(1.0, 3, 1.984375))
    ocp = torch.exp2(e.float() - 127) * q.view(torch.int8).float() * 2.0 ** -6
    assert int(e) == 127 and torch.equal(ocp, _block(1.0, 3, 1.984375).float())
    # Ties round to even: amax 127 * 2^-6 fixes e = -6, so x * 64 = 2.5 -> 2, 3.5 -> 4.
    q, _ = mx.quantize_rows(torch.tensor([[1.984375, 2.5 / 64, 3.5 / 64, -2.5 / 64] + [0.0] * 28],
                                         dtype=torch.float16))
    assert q.view(torch.int8)[0, 1:4].tolist() == [2, 4, -2]


def test_every_fp16_value_round_trips_within_int8_precision():
    values = torch.arange(1, 0x7C00, dtype=torch.int32).to(torch.int16).view(torch.float16)
    values = torch.cat([values, torch.zeros((-values.numel()) % 32, dtype=torch.float16)])
    lone = torch.zeros(values.numel(), 32, dtype=torch.float16)
    lone[:, 0] = values
    q, e = mx.quantize_rows(lone.reshape(-1, 1024))
    exact = values.float()
    got = mx.dequantize_rows(q, e).reshape(-1, 32)[:, 0]
    # Every block maximum scales into (63.5, 127]: relative error below 0.5 / 63.5.
    assert ((got - exact).abs() <= exact.abs() * (0.5 / 63.5)).all()
    assert q.view(torch.int8).abs().max() <= 127
    assert int(e.min()) - mx.SCALE_BIAS >= mx.MIN_EXPONENT and int(e.max()) - mx.SCALE_BIAS <= mx.MAX_EXPONENT


def test_column_tiles_follow_the_gate_up_kernel_addressing():
    q = torch.randint(0, 255, (2048, 1024), dtype=torch.uint8)
    e = torch.randint(97, 135, (2048, 32), dtype=torch.uint8)
    tiles, scales = mx.col_tiles(q).reshape(-1), mx.col_scales(e).reshape(-1)
    for core, j, b, n, kk in [(0, 0, 0, 0, 0), (3, 7, 21, 9, 30), (7, 15, 31, 15, 31), (5, 2, 4, 1, 17)]:
        # action_gate_up_silu_mxint8: tile (local_nblock*512 + core*2) units +
        # kblock * 4096 B + thread n * 32 B; scales (nblock*8 + core)*2 units.
        offset = (j * 512 + core * 2) * 256 + b * 4096 + n * 32 + kk
        assert tiles[offset] == q[core * 256 + j * 16 + n, b * 32 + kk]
        assert scales[(j * 8 + core) * 512 + n * 32 + b] == e[core * 256 + j * 16 + n, b]


def test_row_tiles_follow_the_down_kernel_addressing():
    q = torch.randint(0, 255, (1024, 2048), dtype=torch.uint8)
    e = torch.randint(97, 135, (1024, 64), dtype=torch.uint8)
    tiles, scales = mx.row_tiles(q).reshape(-1), mx.row_scales(e).reshape(-1)
    for core, nb, b, n, kk in [(0, 0, 0, 0, 0), (6, 63, 7, 15, 31), (2, 17, 3, 8, 5), (7, 40, 5, 1, 30)]:
        # action_down_allreduce_rmsnorm_mxint8: tile (nblock*128 + core*2)
        # units + kblock * 4096 B; scales (pair*8 + core) units, thread *16,
        # lane (nblock & 1) * 8 + kblock.
        offset = (nb * 128 + core * 2) * 256 + b * 4096 + n * 32 + kk
        assert tiles[offset] == q[nb * 16 + n, core * 256 + b * 32 + kk]
        scale = ((nb // 2) * 8 + core) * 256 + n * 16 + (nb & 1) * 8 + b
        assert scales[scale] == e[nb * 16 + n, core * 8 + b]


def _layer(full: bool, seed: int):
    generator = torch.Generator().manual_seed(seed)

    def weight(rows, k):
        return (torch.randn(rows, k, generator=generator) * 0.05).half()

    entry = {"gate": weight(2048, 1024), "up": weight(2048, 1024), "down": weight(1024, 2048)}
    if full:
        entry.update(q=weight(2048, 1024), k=weight(512, 1024), v=weight(512, 1024),
                     g=weight(2048, 1024), o=weight(1024, 2048))
    return entry


def test_device_weight_verification_accepts_exact_bytes_and_names_a_difference():
    sources = [_layer(False, 1), _layer(True, 2)]
    device = []
    for entry in sources:
        expected = wall_mx.expected_device_bytes(entry)
        device += [expected.get(key, torch.empty(0, dtype=torch.uint8)).clone()
                   for key in wall_mx.DEVICE_KEYS]
    sizes = [t.numel() for t in device[10:]]
    assert sizes == [2 << 20, 64 << 10, 2 << 20, 64 << 10, 2 << 20, 64 << 10,
                     2 << 20, 64 << 10, 8 << 20, 256 << 10]
    wall_mx.verify_device_weights(sources, device)
    device[10 + wall_mx.DEVICE_KEYS.index("qkvg_scale")][77] ^= 1
    with pytest.raises(RuntimeError, match=r"layer 1 qkvg_scale: .*\(1 of 262144 bytes\)"):
        wall_mx.verify_device_weights(sources, device)


def test_replicated_kv_planes_are_quantized_per_row():
    from rpu_backend.adapters.qwen3_5.text import _replicate_kv_heads

    entry = _layer(True, 3)
    expected = wall_mx.expected_device_bytes(entry)
    q, _ = mx.quantize_rows(entry["k"])
    assert torch.equal(expected["qkvg"][2 << 20:4 << 20],
                       mx.col_tiles(_replicate_kv_heads(q, 2, 256, 4)).reshape(-1))


def test_precision_resolution(monkeypatch):
    # Environment precedence, independent of which programs the loaded
    # extension carries.
    monkeypatch.setattr(wall_mx, "_mxint8_programs_available", lambda kind: True)
    monkeypatch.delenv(wall_mx.PRECISION_ENV, raising=False)
    assert wall_mx.resolve_precision() == "fp16"
    monkeypatch.setenv(wall_mx.PRECISION_ENV, "mxint8")
    assert wall_mx.resolve_precision() == "mxint8" and wall_mx.resolve_precision("fp16") == "fp16"
    with pytest.raises(ValueError):
        wall_mx.resolve_precision("int8")
    monkeypatch.setenv(wall_mx.VERIFY_ENV, "2")
    with pytest.raises(ValueError):
        wall_mx.verify_requested()


def test_mxint8_falls_back_to_fp16_when_programs_are_absent(monkeypatch):
    # rpu_ops does not compile the MXINT8 programs by default, so a requested
    # MXINT8 Action degrades to fp16 instead of failing; strict mode keeps the
    # hard failure so a validation run cannot record fp16 under an mxint8 label.
    monkeypatch.setattr(wall_mx, "_mxint8_programs_available", lambda kind: False)
    monkeypatch.delenv(wall_mx.STRICT_ENV, raising=False)
    monkeypatch.setenv(wall_mx.PRECISION_ENV, "mxint8")
    with pytest.warns(RuntimeWarning, match="Falling back to fp16"):
        assert wall_mx.resolve_precision() == "fp16"
    monkeypatch.setenv(wall_mx.STRICT_ENV, "1")
    with pytest.raises(RuntimeError, match="Falling back to fp16"):
        wall_mx.resolve_precision()


def test_mxint8_install_rejects_before_any_transform(monkeypatch):
    expert = action.WallQwen35ActionModule()
    monkeypatch.setattr(action, "require_wall_fp16_loop_runtime", lambda *_a, **_kw: None)
    with pytest.raises(ValueError, match="action_precision"):
        action.patch_wall_qwen35_action_for_rpu(expert, action_precision="int8")
    # The default (legacy H32) shell is not an MXINT8 profile.
    with pytest.raises(ValueError, match="MXINT8 Action supports only"):
        action.patch_wall_qwen35_action_for_rpu(expert, action_precision="mxint8")
    assert not getattr(expert, "_wall_qwen35_install_started", False)


def test_installed_precision_is_cold(monkeypatch):
    expert = action.WallQwen35ActionModule()
    expert._wall_qwen35_action_ready = True
    expert._rpu_qwen3_5 = SimpleNamespace(action_graph_cache=object(), action_one_graph=True,
                                         action_rtc_enabled=False, action_num_flow_steps=10,
                                         action_precision="fp16")
    monkeypatch.setattr(action, "require_wall_fp16_loop_runtime", lambda *_a, **_kw: None)
    monkeypatch.setattr(action, "_source_action_prefix_selected", lambda: False)
    monkeypatch.setattr(action, "_require_wall_mxint8_runtime", lambda *_a: None)
    assert action.patch_wall_qwen35_action_for_rpu(expert) is expert
    with pytest.raises(RuntimeError, match="precision cannot change"):
        action.patch_wall_qwen35_action_for_rpu(expert, action_precision="mxint8")


def test_native_mxint8_contract_is_wired():
    model = (ROOT / "src/fused/rpu_qwen3_5_model.cpp").read_text()
    source = (ROOT / "src/fused/rpu_qwen3_5_action_source.h").read_text()
    # Every Action GEMM program has an MXINT8 arm, weights are quantized on the
    # device from the installed FP16 weights, and the cold mode is part of the
    # Graph layout identity. Activations stay FP16: no sigmoid_mul program, no
    # layer-0 activation quantization and no epilogue quantization in the
    # W8A16 profile (the quant_rows wrapper stays for the shipped rpu_ops
    # kernel; the model path no longer calls it).
    for call in ("gate_up_silu_mxint8(", "qkv_rope_mxint8(",
                 "down_allreduce_rmsnorm_mxint8(", "quant_weight("):
        assert f"qwen35_action_source::{call}" in model and f"inline void {call}" in source
    assert "quant_weight(qkvg, w.qkvg, w.qkvg_scale, 64, true)" in model
    assert "if (wall_action_mxint8_) hash = detail::layout_mix" in model
    assert "Wall Action MXINT8 runs only inside the fused Action" in model
    registrations = (ROOT / "src/core/rpu_dispatch_registrations.inc").read_text()
    # Tensor-less op: one catch-all definition, no per-key impls.
    assert registrations.count("\"qwen3_5_quantize_action_mxint8_weights") == 1
    assert "TORCH_FN(rpu_qwen3_5_quantize_action_mxint8_weights)" in registrations
    # Every MXINT8 program is preloaded into the named-kernel cache.
    cache = (ROOT / "src/core/rpu_kernel_cache.inc").read_text()
    for name in ("mxint8_quant_rows_f16", "mxint8_quant_col_weight_f16", "mxint8_quant_row_weight_f16",
                 "action_gate_up_silu_mxint8_m16n256k1024", "action_qkv_rope_mxint8_m16k1024",
                 "action_down_allreduce_rmsnorm_mxint8_m16n1024k256"):
        assert f'"{name}"' in cache


def test_action_spm_w_env_resolution_and_budget(monkeypatch):
    from rpu_backend.adapters.wall_qwen35 import mxint8 as wall_mx
    monkeypatch.delenv(wall_mx.ACTION_SPM_W_ENV, raising=False)
    assert wall_mx.resolve_action_w_spm_layers() == ()
    monkeypatch.setenv(wall_mx.ACTION_SPM_W_ENV, "0")
    assert wall_mx.resolve_action_w_spm_layers() == ()
    monkeypatch.setenv(wall_mx.ACTION_SPM_W_ENV, "1")
    assert wall_mx.resolve_action_w_spm_layers() == (0,)
    assert wall_mx.action_w_spm_bytes((0,)) == 811_008
    monkeypatch.setenv(wall_mx.ACTION_SPM_W_ENV, "4,0,2,1,3")
    assert wall_mx.resolve_action_w_spm_layers() == (0, 1, 2, 3, 4)
    assert wall_mx.action_w_spm_bytes((0, 1, 2, 3, 4)) == 4 * 811_008 + 2_162_688
    assert wall_mx.action_w_spm_bytes((0, 1, 2, 3, 4)) <= wall_mx.ACTION_SPM_W_CEILING_BYTES
    monkeypatch.setenv(wall_mx.ACTION_SPM_W_ENV, "3,7,11")  # 3 full layers = 6,488,064 > 6 MiB
    with pytest.raises(ValueError, match="staging ceiling"):
        wall_mx.resolve_action_w_spm_layers()
    monkeypatch.setenv(wall_mx.ACTION_SPM_W_ENV, "24")
    with pytest.raises(ValueError, match="out of range"):
        wall_mx.resolve_action_w_spm_layers()


def test_w_spm_layers_opt_in_is_gated_and_validated(monkeypatch):
    expert = action.WallQwen35ActionModule()
    monkeypatch.setattr(action, "require_wall_fp16_loop_runtime", lambda *_a, **_kw: None)
    with pytest.raises(ValueError, match="w_spm_layers requires action_precision"):
        action.patch_wall_qwen35_action_for_rpu(expert, w_spm_layers=[3])
    monkeypatch.setattr(action, "_require_wall_mxint8_runtime", lambda *_a: None)
    with pytest.raises(ValueError, match="one-graph"):
        action.patch_wall_qwen35_action_for_rpu(
            expert, action_precision="mxint8", one_graph=False, w_spm_layers=[3]
        )
    with pytest.raises(ValueError, match="integers"):
        action.patch_wall_qwen35_action_for_rpu(
            expert, action_precision="mxint8", w_spm_layers=[3, "7"]
        )
    with pytest.raises(ValueError, match="must index the 24 Action layers"):
        action.patch_wall_qwen35_action_for_rpu(
            expert, action_precision="mxint8", w_spm_layers=[3, 24]
        )
    with pytest.raises(ValueError, match="at least one layer"):
        action.patch_wall_qwen35_action_for_rpu(
            expert, action_precision="mxint8", w_spm_layers=[]
        )
    assert not getattr(expert, "_wall_qwen35_install_started", False)


def test_installed_w_spm_selection_is_cold(monkeypatch):
    from types import SimpleNamespace
    expert = action.WallQwen35ActionModule()
    expert._wall_qwen35_action_ready = True
    expert._rpu_qwen3_5 = SimpleNamespace(
        action_graph_cache=object(), action_one_graph=True, action_rtc_enabled=False,
        action_num_flow_steps=10, action_precision="mxint8", action_w_spm_layers=(0,),
    )
    monkeypatch.setattr(action, "require_wall_fp16_loop_runtime", lambda *_a, **_kw: None)
    monkeypatch.setattr(action, "_source_action_prefix_selected", lambda: False)
    monkeypatch.setattr(action, "_require_wall_mxint8_runtime", lambda *_a: None)
    assert (
        action.patch_wall_qwen35_action_for_rpu(expert, action_precision="mxint8", w_spm_layers=[0])
        is expert
    )
    with pytest.raises(RuntimeError, match="SPM weight residency cannot change"):
        action.patch_wall_qwen35_action_for_rpu(
            expert, action_precision="mxint8", w_spm_layers=[0, 1]
        )


def test_native_w_spm_contract_is_wired():
    model = (ROOT / "src/fused/rpu_qwen3_5_model.cpp").read_text()
    header = (ROOT / "src/fused/rpu_qwen3_5_model.h").read_text()
    source = (ROOT / "src/fused/rpu_qwen3_5_action_source.h").read_text()
    assert "void enable_wall_action_w_spm(at::IntArrayRef staged_layers);" in header
    assert "void stage_action_w_spm();" in header
    for guard in (
        "wall_action_mxint8_",
        "mxint8_spm_available()",
        "get_last_resolved_chunk_size() == 0",
        "staging ceiling of the 7.9 MiB per-core SPM budget",
        "SPM_ALLOC.persistent_generation()",
        "StorageClass::Persistent",
    ):
        assert guard in model
    assert model.count('addr(0, "action_mx_w")') >= 4
    for call in ("gate_up_silu_mxint8_spm(", "qkv_rope_mxint8_spm(", "down_allreduce_rmsnorm_mxint8_spm("):
        assert f"qwen35_action_source::{call}" in model and f"inline void {call}" in source
    cache = (ROOT / "src/core/rpu_kernel_cache.inc").read_text()
    for name in ("action_gate_up_silu_mxint8_m16n256k1024_spm",
                 "action_qkv_rope_mxint8_m16k1024_spm",
                 "action_down_allreduce_rmsnorm_mxint8_m16n1024k256_spm"):
        assert f'"{name}"' in cache
    cmake = (ROOT / "src/CMakeLists.txt").read_text()
    assert "RPU_OPS_HAS_ACTION_MXINT8_SPM" in cmake
    assert "RPU_HAS_SOURCE_ACTION_MXINT8_SPM" in cmake
