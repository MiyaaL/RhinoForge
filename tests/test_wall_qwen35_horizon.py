"""Board-free semantic gates for checkpoint-owned Wall H16/H32 settings."""

import json
from pathlib import Path
import re
from types import SimpleNamespace

import pytest
import torch
import yaml

from rpu_backend.adapters.wall_qwen35 import action, preprocessing, rtc
from rpu_backend.adapters.wall_qwen35.profile import (
    LEGACY_PROFILE, MIDTRAIN_PROFILE, read_wall_qwen35_profile,
)
from rpu_backend.api.wall_qwen35 import _finite_initial_noise


def _write_config(root, profile):
    horizon = profile.action_horizon
    data = {"task": {"action_horizon": horizon, "action_horizon_flow": horizon,
                     "dof_config": {"all": 26}, "use_state_string_representation": True},
            "data": {"dataset_config_effective": {"dataset": {
                "window": {"action_horizon": horizon}, "processors": {
                    "text": {"params": {
                        "embodiment_type_to_name": {"EX001_DESKTOP": profile.embodiment_name},
                    }},
                    "vision": {"params": {"resolution": dict.fromkeys(
                        preprocessing.DEFAULT_CAMERAS, 224)}},
                    "epilogue": {"params": {
                        "state_bins": profile.state_bins, "max_seq_length": 780,
                        "use_state_string_representation": True, "num_flow_samples": 8,
                        "rtc_train": {"max_delay": 8, "rope_gap": profile.rtc_rope_gap},
                    }},
                }, "globals": {"embodiment_type": "EX001_DESKTOP"}}}}}
    (root / "config.yml").write_text(yaml.safe_dump(data))
    (root / "config.json").write_text(json.dumps({"vla_config": {
        "noise_scheduler": {"num_inference_timesteps": 10}}}))
    return data


@pytest.mark.parametrize("profile", [LEGACY_PROFILE, MIDTRAIN_PROFILE])
def test_effective_config_owns_inference_settings(tmp_path, profile):
    _write_config(tmp_path, profile)
    assert read_wall_qwen35_profile(tmp_path) == profile
    # Training samples must never choose the inference Euler count.
    assert read_wall_qwen35_profile(tmp_path).inference_steps == 10


def test_horizon_must_agree_across_effective_window_and_task(tmp_path):
    data = _write_config(tmp_path, MIDTRAIN_PROFILE)
    data["data"]["dataset_config_effective"]["dataset"]["window"]["action_horizon"] = 32
    (tmp_path / "config.yml").write_text(yaml.safe_dump(data))
    with pytest.raises(ValueError, match="settings disagree"):
        read_wall_qwen35_profile(tmp_path)


def test_legacy_embodied_prompt_defaults_match_the_frozen_dataset_constants(tmp_path):
    data = _write_config(tmp_path, LEGACY_PROFILE)
    dataset = data["data"]["dataset_config_effective"]["dataset"]
    dataset.pop("globals")
    dataset["processors"]["text"]["params"].pop("embodiment_type_to_name")
    (tmp_path / "config.yml").write_text(yaml.safe_dump(data))
    assert read_wall_qwen35_profile(tmp_path) == LEGACY_PROFILE


@pytest.mark.parametrize("change", ["embodiment", "frequency"])
def test_effective_embodied_prompt_drift_is_rejected(tmp_path, change):
    data = _write_config(tmp_path, MIDTRAIN_PROFILE)
    text = data["data"]["dataset_config_effective"]["dataset"]["processors"]["text"]["params"]
    if change == "embodiment":
        text["embodiment_type_to_name"]["EX001_DESKTOP"] = "X2 ex001_desktop"
    else:
        text["freq_mapping"] = {"x2_normal": 20}
    (tmp_path / "config.yml").write_text(yaml.safe_dump(data))
    with pytest.raises(ValueError, match="unsupported Wall inference configuration"):
        read_wall_qwen35_profile(tmp_path)


@pytest.mark.parametrize("horizon", [16, 32])
def test_action_tokens_noise_and_euler_follow_horizon(horizon):
    _, suffix = preprocessing.build_prompt("move", state_string="0", action_horizon=horizon)
    assert suffix.count("<|action|>") == horizon
    noise = _finite_initial_noise(torch.zeros(horizon, 26), horizon)
    mask = torch.tensor([1] * 20 + [0] * 6)
    velocity = torch.full_like(noise, 2)
    padding = torch.full_like(noise, 3)
    result = action.wall_qwen35_host_euler_step(noise, velocity, mask, padding, delta_t=0.1)
    torch.testing.assert_close(result[..., :20], torch.full((1, horizon, 20), 0.2))
    torch.testing.assert_close(result[..., 20:], torch.full((1, horizon, 6), 0.3))
    packed, keep, padded = action._pack_wall_fp16_loop_inputs(noise, mask, padding)
    assert packed.shape == padded.shape == (1, horizon, 64)
    assert keep.shape == (64,)


def test_perstep_rtc_statistics_use_corresponding_time_rows():
    minimum = torch.arange(16).float()[:, None].expand(16, 26)
    delta = torch.full((16, 26), 2.)
    prefix = minimum[:8].unsqueeze(0) + 1
    result = rtc.normalize_rtc_prefix(prefix, minimum, delta)
    assert torch.equal(result, torch.zeros(1, 8, 26))
    with pytest.raises(ValueError, match="checkpoint horizon"):
        rtc.validate_rtc_prefix(torch.zeros(1, 32, 26), 8, enabled=True, action_horizon=16)


def test_h16_rejects_old_sdk_before_model_loading(monkeypatch):
    import rpu_backend
    monkeypatch.setattr(action, "_source_action_prefix_selected", lambda: True)
    monkeypatch.setattr(rpu_backend, "_cpp_ext", SimpleNamespace(
        _source_action_enabled=lambda: True, _source_action_rows_available=lambda: False))
    with pytest.raises(RuntimeError, match="rows-capable"):
        action.require_wall_fp16_loop_runtime(16)


def test_proprio_projection_is_absent_only_in_admitted_state_string_profile():
    name = "model.action_processor.propri_proj.weight"
    assert name in action._expected_structural_shapes(LEGACY_PROFILE)
    assert name not in action._expected_structural_shapes(MIDTRAIN_PROFILE)
    assert MIDTRAIN_PROFILE.use_state_string_representation


def test_h16_action_rope_retains_logical_positions():
    positions = torch.arange(231, 247).expand(3, 1, 16)
    actual = action._canonical_action_positions(positions, 308, action_horizon=16)
    assert actual.shape == (3, 16)
    assert torch.equal(actual[0], torch.arange(231, 247))


def test_every_action_m32_source_program_has_a_loadable_m16_counterpart():
    # GET_KERNEL's dynamic fallback only opens the opaque release asset. Source
    # programs must all be registered here, including fused and IO projections.
    cache = (Path(__file__).resolve().parents[1] /
             "src/core/rpu_kernel_cache.inc").read_text()
    entries = dict(re.findall(
        r'std::make_pair\("([^"]*_m(?:16|32)[^"]*)",\s*'
        r'(source\.action|rpu_source_ops::action_fusion_enabled\(\))\)',
        cache))
    m32 = {name: selected for name, selected in entries.items() if "_m32" in name}
    # MXINT8 W8A16 programs are M16 (H16) only and live in their own guard.
    m16 = {name: selected for name, selected in entries.items()
           if "_m16" in name and "mxint8" not in name}
    mxint8 = cache.split("#ifdef RPU_HAS_SOURCE_ACTION_MXINT8", 1)[1].split("#endif", 1)[0]
    assert all(f'"{name}"' in mxint8 for name in entries if "mxint8" in name)
    assert len(m32) == 14
    assert m16 == {name.replace("_m32", "_m16"): selected
                   for name, selected in m32.items()}
    rows_guard = cache.split("#ifdef RPU_OPS_HAS_ACTION_ROWS", 1)[1].split("#endif", 1)[0]
    assert all(f'"{name}"' in rows_guard for name in m16)
