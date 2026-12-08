"""CPU gates for selective CES preprocessing and pre-load native admission."""

from types import SimpleNamespace

import numpy as np
from PIL import Image
import pytest
import torch

from rpu_backend.adapters.wall_qwen35 import preprocessing
from rpu_backend.adapters.wall_qwen35.profile import (
    CES_V1010_PROFILE, LEGACY_PROFILE, MIDTRAIN_PROFILE, YICHENG_V1116_PROFILE,
    _resolve_normalizer_clamp, read_wall_qwen35_profile, require_ces_v1010_runtime,
)


class _Tokenizer:
    def __init__(self, prefix_length):
        self.prefix_length = prefix_length

    def __call__(self, values, **kwargs):
        length = self.prefix_length + values[0].count("<|action|>")
        return SimpleNamespace(input_ids=torch.zeros((1, length), dtype=torch.int64),
                               attention_mask=torch.ones((1, length), dtype=torch.int64))

    def convert_tokens_to_ids(self, value):
        return 99


def _processor(prefix_length):
    from transformers.models.qwen2_vl.image_processing_qwen2_vl import Qwen2VLImageProcessor

    return SimpleNamespace(
        tokenizer=_Tokenizer(prefix_length),
        image_processor=Qwen2VLImageProcessor(
            patch_size=16, merge_size=2, temporal_patch_size=2,
            image_mean=[0.5] * 3, image_std=[0.5] * 3, do_resize=True,
            size={"shortest_edge": 65536, "longest_edge": 16777216},
        ),
    )


def _images():
    # All colours and spatial variation expose resampling and packing errors.
    return {name: Image.fromarray((np.arange(h * w * 3, dtype=np.uint32)
                                  .reshape(h, w, 3) + index * 31).astype(np.uint8))
            for index, (name, (h, w)) in enumerate(zip(
                preprocessing.DEFAULT_CAMERAS, ((720, 1280), (480, 640), (480, 640))))}


def _prepare(processor, images):
    return preprocessing.prepare_wall_qwen35_input(
        processor, object(), images=images, instruction="show the barcode",
        state=torch.zeros(26), state_min=torch.full((26,), -1.0),
        state_delta=torch.full((26,), 2.0), dataset_key="x2_normal",
        profile=CES_V1010_PROFILE, pixel_dtype=torch.float16,
    )


def test_ces_two_stage_pixels_equal_independent_checkpoint_processor():
    processor = _processor(442)
    images = _images()
    # Independent first-stage expected sizes for the frozen camera geometry.
    stage1 = [image.resize(size, Image.Resampling.BICUBIC)
              for image, size in zip(images.values(), ((224, 128), (224, 160), (224, 160)))]
    expected = processor.image_processor(images=stage1, return_tensors="pt")
    prepared = _prepare(processor, images)
    assert processor.image_processor.do_resize is True
    assert prepared.prefix_length == 442
    assert prepared.input_ids.shape == (1, 458)
    assert prepared.pixel_values.shape == (868, 1536)
    assert prepared.image_grid_thw.tolist() == [[1, 14, 22], [1, 14, 20], [1, 14, 20]]
    assert torch.equal(prepared.pixel_values, expected["pixel_values"].half())


@pytest.mark.parametrize("prefix", [512, 513])
def test_ces_prefix_boundary(prefix):
    if prefix == 512:
        assert _prepare(_processor(prefix), _images()).prefix_length == 512
    else:
        with pytest.raises(ValueError, match="512 prefix tokens"):
            _prepare(_processor(prefix), _images())


def test_ces_rejects_different_second_stage_geometry():
    images = _images()
    images["face_view"] = Image.new("RGB", (224, 224))
    with pytest.raises(ValueError, match="camera grids"):
        _prepare(_processor(442), images)


def test_historical_profiles_keep_their_original_execution_contract():
    for profile in (LEGACY_PROFILE, MIDTRAIN_PROFILE):
        assert profile.image_processor_resize is False
        assert profile.max_prefix_length == 384
        assert profile.default_num_flow_steps == profile.inference_steps == 10
    assert CES_V1010_PROFILE.default_num_flow_steps == 8
    assert CES_V1010_PROFILE.inference_steps == 10


def test_ces_rejects_old_native_and_unset_fusion_before_weight_loading(monkeypatch):
    import rpu_backend

    monkeypatch.setenv("RPU_SOURCE_OPS", "1")
    monkeypatch.setenv("RPU_QWEN35_VISION_FUSION", "0")
    monkeypatch.setenv("RPU_QWEN35_LANG_FUSION", "1")
    monkeypatch.setattr(rpu_backend, "_cpp_ext", SimpleNamespace())
    with pytest.raises(RuntimeError, match="ABI 11"):
        require_ces_v1010_runtime()
    monkeypatch.setattr(rpu_backend, "_cpp_ext", SimpleNamespace(
        wall_v1010_vision_abi=1, wall_v1010_envelope_abi=1,
        _wall_v1010_ready=lambda: True))
    require_ces_v1010_runtime()
    # Both Vision arms are admitted with the ABI 11 build (SDK v4 pinned by the launcher).
    monkeypatch.setenv("RPU_QWEN35_VISION_FUSION", "1")
    require_ces_v1010_runtime()
    monkeypatch.delenv("RPU_QWEN35_VISION_FUSION")
    with pytest.raises(RuntimeError, match="VISION_FUSION"):
        require_ces_v1010_runtime()


def test_yicheng_v1116_profile_contract_and_rtc_delay_six():
    import sys
    from pathlib import Path
    examples = str(Path(__file__).resolve().parents[1] / 'examples')
    if examples not in sys.path:
        sys.path.insert(0, examples)
    import wall_qwen35_protocol as protocol
    from rpu_backend.adapters.wall_qwen35.rtc import validate_rtc_prefix

    assert YICHENG_V1116_PROFILE.uses_v1010_envelope is True
    assert YICHENG_V1116_PROFILE.image_processor_resize is True
    assert YICHENG_V1116_PROFILE.max_prefix_length == 512
    assert YICHENG_V1116_PROFILE.action_horizon == 16
    assert YICHENG_V1116_PROFILE.rtc_max_delay == 6
    assert YICHENG_V1116_PROFILE.fp16_action_down_scale == 4
    prepared = preprocessing.prepare_wall_qwen35_input(
        _processor(442), object(), images=_images(), instruction="show the barcode",
        state=torch.zeros(26), state_min=torch.full((26,), -1.0),
        state_delta=torch.full((26,), 2.0), dataset_key="x2_normal",
        profile=YICHENG_V1116_PROFILE, pixel_dtype=torch.float16,
    )
    assert prepared.pixel_values.shape == (868, 1536)
    assert prepared.image_grid_thw.tolist() == [[1, 14, 22], [1, 14, 20], [1, 14, 20]]

    wire = protocol.WireProfile(action_horizon=16, num_flow_steps=4, max_inference_delay=6)
    assert wire.max_inference_delay == 6
    prefix = torch.zeros((1, 8, 26), dtype=torch.float32)
    out, delay = validate_rtc_prefix(prefix, 6, enabled=True, action_horizon=16, max_delay=6)
    assert delay == 6 and tuple(out.shape) == (1, 6, 26)
    with pytest.raises(ValueError, match=r"\[0,6\]"):
        validate_rtc_prefix(prefix, 7, enabled=True, action_horizon=16, max_delay=6)
def test_yicheng_v1116_fp16_scales_preserve_historical_profiles_and_algebra(monkeypatch):
    from rpu_backend.adapters.wall_qwen35 import action

    for historical in (LEGACY_PROFILE, MIDTRAIN_PROFILE, CES_V1010_PROFILE):
        assert historical.fp16_action_up_scale == 1
        assert historical.fp16_residual_extra_scale == 1
    assert YICHENG_V1116_PROFILE.fp16_residual_scale == 256
    assert YICHENG_V1116_PROFILE.fp16_action_down_scale == 4
    assert YICHENG_V1116_PROFILE.fp16_action_up_scale == 4
    assert YICHENG_V1116_PROFILE.fp16_residual_extra_scale == 8

    # Verify _adaptive_modulation_cpu gate scaling:
    # even rows (attn): raw_gate / (256 * 8) = raw_gate / 2048
    # odd rows (MLP):   raw_gate * (4 * 4) / (256 * 8) = raw_gate / 128
    raw = torch.cat((
        torch.full((1, 1024), 3.0),
        torch.full((1, 1024), -2.0),
        torch.full((1, 1024), 256.0),
    ), dim=-1)
    monkeypatch.setattr(action.F, "linear", lambda *args, **kwargs: raw.clone())
    proj = SimpleNamespace(weight=None, bias=None)
    expert = SimpleNamespace(profile=YICHENG_V1116_PROFILE, _wall_ada_rows=(proj,) * 49)
    packed = action._adaptive_modulation_cpu(expert, torch.zeros(1, 1024))
    assert packed[:, :1024].eq(4.0).all()
    assert packed[:, 1024:2048].eq(-2.0).all()
    assert packed[0::2, 2048:].eq(0.125).all()  # 256 / 2048
    assert packed[1::2, 2048:].eq(2.0).all()    # 256 * 16 / 2048

    # Verify _wall_fp16_io_weights folds extra_scale=8 into W1 without touching wo
    wi = torch.full((1024, 52), 1.0)
    wo = torch.full((26, 1024), 0.5)
    proc = SimpleNamespace(w1=action.WallHostLinear(wi), action_proj_back=action.WallHostLinear(wo))
    monkeypatch.setattr(action, "_processor", lambda _: proc)
    yc_wi, yc_wo = action._wall_fp16_io_weights(SimpleNamespace(profile=YICHENG_V1116_PROFILE))
    ces_wi, ces_wo = action._wall_fp16_io_weights(SimpleNamespace(profile=CES_V1010_PROFILE))
    torch.testing.assert_close(yc_wi[:, :52].float() * 8.0, ces_wi[:, :52].float())
    assert torch.equal(yc_wo, ces_wo)


def test_normalizer_clamp_profile_flags_and_config_resolution(tmp_path):
    import json
    from pathlib import Path
    import yaml

    for clamped in (LEGACY_PROFILE, MIDTRAIN_PROFILE, CES_V1010_PROFILE):
        assert clamped.normalizer_clamp is True
    assert YICHENG_V1116_PROFILE.normalizer_clamp is False

    # Precedence: effective globals.normalizer_config.clip > data.normalizer_config.clip
    # > disable_normalizer_clamp (effective globals / data.normalizer_config / top-level) > True.
    assert _resolve_normalizer_clamp({}) is True
    assert _resolve_normalizer_clamp({"disable_normalizer_clamp": True}) is False
    assert _resolve_normalizer_clamp({"disable_normalizer_clamp": False}) is True
    assert _resolve_normalizer_clamp(
        {"data": {"normalizer_config": {"disable_normalizer_clamp": True}}}
    ) is False
    assert _resolve_normalizer_clamp(
        {"data": {"normalizer_config": {"clip": True, "disable_normalizer_clamp": True}}}
    ) is True
    assert _resolve_normalizer_clamp(
        {"data": {"normalizer_config": {"clip": False, "disable_normalizer_clamp": False}}}
    ) is False
    assert _resolve_normalizer_clamp({
        "data": {
            "normalizer_config": {"clip": True, "disable_normalizer_clamp": False},
            "dataset_config_effective": {"dataset": {"globals": {"normalizer_config": {"clip": False}}}},
        }
    }) is False
    assert _resolve_normalizer_clamp({
        "data": {
            "normalizer_config": {"disable_normalizer_clamp": True},
            "dataset_config_effective": {"dataset": {"globals": {"normalizer_config": {"clip": True}}}},
        }
    }) is True
    assert _resolve_normalizer_clamp({
        "data": {
            "normalizer_config": "normalizer_config",
            "dataset_config_effective": {"dataset": {"globals": {"normalizer_config": "normalizer_config"}}},
        }
    }) is True

    # Drift in clip / disable_normalizer_clamp must be rejected for clamped profiles.
    cfg = {
        "task": {"action_horizon": 16, "action_horizon_flow": 16,
                 "dof_config": {"all": 26}, "use_state_string_representation": True},
        "data": {
            "normalizer_config": {"disable_normalizer_clamp": True},
            "dataset_config_effective": {"dataset": {
                "window": {"action_horizon": 16},
                "processors": {
                    "text": {"params": {"embodiment_type_to_name": {"EX001_DESKTOP": MIDTRAIN_PROFILE.embodiment_name}}},
                    "vision": {"params": {"resolution": dict.fromkeys(preprocessing.DEFAULT_CAMERAS, 224)}},
                    "epilogue": {"params": {
                        "state_bins": 512, "max_seq_length": 780,
                        "use_state_string_representation": True,
                        "rtc_train": {"max_delay": 8, "rope_gap": 10},
                    }},
                },
                "globals": {"embodiment_type": "EX001_DESKTOP", "normalizer_config": {"clip": False}},
            }},
        },
    }
    (tmp_path / "config.yml").write_text(yaml.safe_dump(cfg))
    (tmp_path / "config.json").write_text(json.dumps({"vla_config": {
        "noise_scheduler": {"num_inference_timesteps": 10}}}))
    with pytest.raises(ValueError, match="unsupported Wall inference configuration"):
        read_wall_qwen35_profile(tmp_path)

    # Real checkpoints on host (when present) must resolve exact clamp flags.
    real_checks = [
        (Path("/mnt/nvme/miyaa/work/ckpt/qwen35_2B_v1010_midtrain_30k"), CES_V1010_PROFILE, True),
        (Path("/mnt/nvme/miyaa/work/ckpt/gzw_yc_v1116_meta_v1_c_qspeed_resume10k20k_1203/10_20000"),
         YICHENG_V1116_PROFILE, False),
    ]
    for ckpt_dir, expected_profile, expected_clamp in real_checks:
        if ckpt_dir.is_dir():
            loaded = read_wall_qwen35_profile(ckpt_dir)
            assert loaded == expected_profile
            assert loaded.normalizer_clamp is expected_clamp
