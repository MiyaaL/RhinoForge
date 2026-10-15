"""CPU gates for selective CES preprocessing and pre-load native admission."""

from types import SimpleNamespace

import numpy as np
from PIL import Image
import pytest
import torch

from rpu_backend.adapters.wall_qwen35 import preprocessing
from rpu_backend.adapters.wall_qwen35.profile import (
    CES_V1010_PROFILE, LEGACY_PROFILE, MIDTRAIN_PROFILE,
    require_ces_v1010_runtime,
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
