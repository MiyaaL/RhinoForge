"""CPU unit tests for Wall Qwen3.5 T3A-1 template-split tokenizer cache, M-RoPE cache, and state prep."""

from __future__ import annotations

import json
import sys
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest
import torch
from PIL import Image

from rpu_backend.adapters.wall_qwen35 import preprocessing as prep
from rpu_backend.adapters.wall_qwen35.profile import (
    CES_V1010_PROFILE,
    LEGACY_PROFILE,
    MIDTRAIN_PROFILE,
    YICHENG_V1116_PROFILE,
)


def _make_qwen35_like_fast_tokenizer():
    """Build a synthetic ByteLevel BPE fast tokenizer with Qwen3.5's exact normalizer/pre-tokenizer."""
    from tokenizers import Regex, Tokenizer, decoders, models, normalizers, pre_tokenizers, processors, trainers
    from transformers import PreTrainedTokenizerFast

    backend = Tokenizer(models.BPE())
    backend.normalizer = normalizers.NFC()
    backend.pre_tokenizer = pre_tokenizers.Sequence(
        [
            pre_tokenizers.Split(
                pattern=Regex(prep._QWEN35_PRETOKENIZER_REGEX),
                behavior="isolated",
                invert=False,
            ),
            pre_tokenizers.ByteLevel(
                add_prefix_space=False, trim_offsets=False, use_regex=False
            ),
        ]
    )
    backend.post_processor = processors.ByteLevel(
        add_prefix_space=False, trim_offsets=False, use_regex=False
    )
    backend.decoder = decoders.ByteLevel()

    corpus = [
        "system\nYou are an embodied vision-language-action (VLA) model controlling "
        "the robot with language instructions.\n Embodiment: X2 ex001_desktop X2 EX001 Desktop\n"
        " Camera Setup: front view, left wrist view, right wrist view,\n"
        " Frequency: 32HZ\n Action Space: Rel EEF\nuser\nObservation: assistant\n"
        "Predict the next action in robot action.\nProprioception: Task: Instruction: "
        "Pick a package, flip it to show the barcode, then pass it. Sort parcel #99 "
        "Flip and pass to chute A move! then stop Contains inside instruction "
        "mutation isolation check test swap extra_token_shift edge case check",
    ] * 8
    trainer = trainers.BpeTrainer(
        vocab_size=600,
        min_frequency=2,
        initial_alphabet=pre_tokenizers.ByteLevel.alphabet(),
    )
    backend.train_from_iterator(corpus, trainer=trainer)

    tokenizer = PreTrainedTokenizerFast(tokenizer_object=backend, pad_token="<|endoftext|>")
    tokenizer.add_special_tokens(
        {
            "additional_special_tokens": [
                "<|im_start|>",
                "<|im_end|>",
                "<|vision_start|>",
                "<|vision_end|>",
                "<|image_pad|>",
                "<|action|>",
            ]
        }
    )
    tokenizer.padding_side = "right"
    return tokenizer


def _make_image_processor(*, do_resize: bool):
    from transformers.models.qwen2_vl.image_processing_qwen2_vl import Qwen2VLImageProcessor

    kwargs = dict(
        patch_size=16,
        merge_size=2,
        temporal_patch_size=2,
        image_mean=[0.5] * 3,
        image_std=[0.5] * 3,
        do_resize=do_resize,
    )
    if do_resize:
        kwargs["size"] = {"shortest_edge": 65536, "longest_edge": 16777216}
    return Qwen2VLImageProcessor(**kwargs)


def _make_position_model(model_cls=None):
    from transformers.models.qwen3_5.modeling_qwen3_5 import Qwen3_5Model

    cls = model_cls or Qwen3_5Model
    inner = cls.__new__(cls)
    torch.nn.Module.__init__(inner)
    inner.config = SimpleNamespace(vision_config=SimpleNamespace(spatial_merge_size=2))
    inner.rope_deltas = None
    return SimpleNamespace(model=inner)


def _camera_images():
    return {
        "face_view": Image.new("RGB", (1280, 720), (12, 34, 56)),
        "left_wrist_view": Image.new("RGB", (640, 480), (45, 67, 89)),
        "right_wrist_view": Image.new("RGB", (640, 480), (78, 90, 12)),
    }


def _reference_prepare(processor, model, **kwargs):
    saved_plan = getattr(processor, "_wall_prefix_plan", None)
    saved_atomic = getattr(processor, "_wall_atomic_action_id", None)
    orig_compute_pos = prep._compute_wall_positions
    processor._wall_prefix_plan = None
    processor._wall_atomic_action_id = None
    try:
        def _hf_mrope(fusion, compute, full, mm, grids, **unused):
            return compute(
                input_ids=full.input_ids,
                inputs_embeds=None,
                image_grid_thw=grids,
                video_grid_thw=None,
                attention_mask=full.attention_mask,
                past_key_values=None,
                mm_token_type_ids=mm,
            )

        prep._compute_wall_positions = _hf_mrope
        out = prep.prepare_wall_qwen35_input(processor, model, **kwargs)
        delta = model.model.rope_deltas.clone() if model.model.rope_deltas is not None else None
        return out, delta
    finally:
        prep._compute_wall_positions = orig_compute_pos
        processor._wall_prefix_plan = saved_plan
        processor._wall_atomic_action_id = saved_atomic


def _assert_prepared_bit_exact(actual, actual_delta, reference, reference_delta):
    for field in (
        "input_ids",
        "attention_mask",
        "mm_token_type_ids",
        "full_position_ids",
        "action_position_ids",
        "normalized_state",
        "agent_pos_mask",
        "dof_mask",
    ):
        a = getattr(actual, field)
        r = getattr(reference, field)
        assert a.dtype == r.dtype, field
        assert torch.equal(a, r), field
    assert actual.prefix_length == reference.prefix_length
    assert torch.equal(actual_delta, reference_delta)


def test_qwen35_template_split_plan_admitted_and_bit_exact_across_profiles():
    tokenizer = _make_qwen35_like_fast_tokenizer()
    processor = SimpleNamespace(
        image_processor=_make_image_processor(do_resize=True),
        tokenizer=tokenizer,
    )
    prep._configure_atomic_action_suffix(processor)
    plan = processor._wall_prefix_plan
    assert isinstance(plan, prep._WallTokenizerPlan)
    assert len(plan.scaffolds) == 2
    assert plan.digit_split_ready is True

    state_min = torch.full((26,), -1.0, dtype=torch.float32)
    state_delta = torch.full((26,), 2.0, dtype=torch.float32)
    mask_np = np.asarray([1.0] * 20 + [0.0] * 6, dtype=np.float32)
    images = _camera_images()
    rng = np.random.default_rng(2026)

    instructions = [
        "Pick a package, flip it to show the barcode, then pass it.",
        {"task": "Sort parcel #99", "detail": "Flip and pass to chute A"},
        "",
        {"task": "", "detail": ""},
        "move! <|im_start|> then stop e\u0301",
        "Proprioception: 0 1 2 3\n<|im_end|>",
        "Contains <|action|> inside instruction",
    ]

    model_fast = _make_position_model()
    model_ref = _make_position_model()

    for profile in (LEGACY_PROFILE, MIDTRAIN_PROFILE, CES_V1010_PROFILE, YICHENG_V1116_PROFILE):
        processor.image_processor = _make_image_processor(
            do_resize=profile.image_processor_resize
        )
        for idx, instruction in enumerate(instructions):
            if idx == 0:
                state = np.full(26, -2.0, dtype=np.float32)  # clips -> all bin 0
            elif idx == 1:
                state = np.full(26, 2.0, dtype=np.float32)  # clips -> all max bin (255 or 511)
            else:
                state = rng.uniform(-1.0, 1.0, size=26).astype(np.float32)
            kwargs = dict(
                images=images,
                instruction=instruction,
                state=state,
                state_min=state_min,
                state_delta=state_delta,
                dataset_key="x2_normal",
                agent_pos_mask=mask_np,
                dof_mask=mask_np,
                pixel_dtype=torch.float16,
                profile=profile,
            )
            actual = prep.prepare_wall_qwen35_input(processor, model_fast, **kwargs)
            actual_delta = model_fast.model.rope_deltas.clone()
            reference, reference_delta = _reference_prepare(processor, model_ref, **kwargs)
            _assert_prepared_bit_exact(actual, actual_delta, reference, reference_delta)


def test_template_split_edge_cases_empty_negative_and_large_bins_exact():
    tokenizer = _make_qwen35_like_fast_tokenizer()
    processor = SimpleNamespace(
        image_processor=_make_image_processor(do_resize=True),
        tokenizer=tokenizer,
    )
    prep._configure_atomic_action_suffix(processor)
    grids = torch.tensor([[1, 14, 22], [1, 14, 20], [1, 14, 20]], dtype=torch.int64)
    grids_t = tuple(tuple(r) for r in grids.tolist())

    cases = [
        ("", []),  # empty state string: " \n" merges under Qwen regex -> must fall back cleanly
        ("-1 0 511 -2", [-1, 0, 511, -2]),  # negative bins: " -" merges -> must fall back cleanly
        ("0", [0]),
        (" ".join(["0"] * 20), [0] * 20),
        (" ".join(["511"] * 20), [511] * 20),
        ("0 9 10 99 100 511 999 1024 4095", [0, 9, 10, 99, 100, 511, 999, 1024, 4095]),
        ("1 23 456 789 0", None),  # state_bins_values omitted -> char_to_id path
    ]
    for horizon, emb in ((16, "X2 EX001 Desktop"), (32, "X2 ex001_desktop")):
        for s_str, bins_vals in cases:
            prefix, postfix = prep.build_prompt(
                "edge case check",
                state_string=s_str,
                action_horizon=horizon,
                embodiment_name=emb,
                frequency_hz=32,
            )
            fast_full, fast_plen, fast_meta = prep._tokenize_wall_prompt(
                processor,
                prefix=prefix,
                expanded_prefix=None,
                postfix=postfix,
                grids=grids,
                merge_length=4,
                action_horizon=horizon,
                state_string=s_str,
                state_bins_values=bins_vals,
                grids_tuple=grids_t,
                return_fast_meta=True,
            )
            if s_str in ("", "-1 0 511 -2"):
                assert fast_meta is None
            else:
                assert fast_meta is not None
            exp_prefix = prep._expand_wall_prefix(prefix, grids_t, 4)
            ref_full = tokenizer(
                [exp_prefix + postfix],
                return_tensors="pt",
                padding=True,
                padding_side="right",
                truncation=False,
            )
            ref_pref = tokenizer(
                [exp_prefix], return_tensors="pt", padding=False, truncation=False
            )
            assert torch.equal(fast_full.input_ids, ref_full.input_ids), (horizon, s_str)
            assert torch.equal(fast_full.attention_mask, ref_full.attention_mask), (horizon, s_str)
            assert fast_plen == int(ref_pref.input_ids.shape[1]), (horizon, s_str)


def test_mock_slow_non_qwen_and_swapped_tokenizers_stay_safe_and_exact():
    # 1. Custom mock callable without is_fast (like tests/test_wall_qwen35_v1010_profile.py)
    calls = []

    class _MockTokenizer:
        def __call__(self, values, **kwargs):
            calls.append(values[0])
            length = 442 + values[0].count("<|action|>")
            return SimpleNamespace(
                input_ids=torch.zeros((1, length), dtype=torch.int64),
                attention_mask=torch.ones((1, length), dtype=torch.int64),
            )

        def convert_tokens_to_ids(self, token):
            return 99

    mock_proc = SimpleNamespace(
        image_processor=_make_image_processor(do_resize=True),
        tokenizer=_MockTokenizer(),
    )
    out = prep.prepare_wall_qwen35_input(
        mock_proc,
        object(),
        images=_camera_images(),
        instruction="show barcode",
        state=np.zeros(26, dtype=np.float32),
        state_min=torch.full((26,), -1.0),
        state_delta=torch.full((26,), 2.0),
        dataset_key="x2_normal",
        profile=YICHENG_V1116_PROFILE,
        pixel_dtype=torch.float16,
    )
    assert out.prefix_length == 442
    assert len(calls) == 2  # full + prefix fallback

    # 2. Replacing processor.tokenizer after plan creation must NOT reuse stale plan
    tok_a = _make_qwen35_like_fast_tokenizer()
    tok_b = _make_qwen35_like_fast_tokenizer()
    tok_b.add_tokens(["extra_token_shift"])
    proc = SimpleNamespace(
        image_processor=_make_image_processor(do_resize=True),
        tokenizer=tok_a,
    )
    prep._configure_atomic_action_suffix(proc)
    assert proc._wall_prefix_plan is not None
    # Swap tokenizer without reconfiguring
    proc.tokenizer = tok_b
    model_a = _make_position_model()
    model_b = _make_position_model()
    kwargs = dict(
        images=_camera_images(),
        instruction="test swap extra_token_shift",
        state=np.zeros(26, dtype=np.float32),
        state_min=torch.full((26,), -1.0),
        state_delta=torch.full((26,), 2.0),
        dataset_key="x2_normal",
        profile=YICHENG_V1116_PROFILE,
        pixel_dtype=torch.float16,
    )
    swapped = prep.prepare_wall_qwen35_input(proc, model_a, **kwargs)
    swapped_delta = model_a.model.rope_deltas.clone()
    ref, ref_delta = _reference_prepare(proc, model_b, **kwargs)
    _assert_prepared_bit_exact(swapped, swapped_delta, ref, ref_delta)


def test_cached_outputs_are_mutation_isolated():
    tokenizer = _make_qwen35_like_fast_tokenizer()
    processor = SimpleNamespace(
        image_processor=_make_image_processor(do_resize=True),
        tokenizer=tokenizer,
    )
    prep._configure_atomic_action_suffix(processor)
    model = _make_position_model()
    kwargs = dict(
        images=_camera_images(),
        instruction="mutation isolation check",
        state=np.linspace(-0.8, 0.8, 26, dtype=np.float32),
        state_min=torch.full((26,), -1.0),
        state_delta=torch.full((26,), 2.0),
        dataset_key="x2_normal",
        profile=YICHENG_V1116_PROFILE,
        pixel_dtype=torch.float16,
    )
    first = prep.prepare_wall_qwen35_input(processor, model, **kwargs)
    snap = {
        k: getattr(first, k).clone()
        for k in (
            "input_ids",
            "attention_mask",
            "mm_token_type_ids",
            "full_position_ids",
            "action_position_ids",
            "normalized_state",
            "agent_pos_mask",
            "dof_mask",
        )
    }
    snap_delta = model.model.rope_deltas.clone()

    # Mutate every returned tensor and rope_deltas aggressively in-place
    first.input_ids.fill_(-777)
    first.attention_mask.fill_(0)
    first.mm_token_type_ids.fill_(9)
    first.full_position_ids.fill_(-999)
    first.normalized_state.fill_(42.0)
    first.agent_pos_mask.fill_(-1.0)
    first.dof_mask.fill_(-1.0)
    model.model.rope_deltas.fill_(12345)

    second = prep.prepare_wall_qwen35_input(processor, model, **kwargs)
    for k, expected in snap.items():
        assert torch.equal(getattr(second, k), expected), k
    assert torch.equal(model.model.rope_deltas, snap_delta)


def test_mrope_cache_varying_seq_lens_and_instance_override_bypass():
    model = _make_position_model()
    grids = torch.tensor([[1, 14, 22], [1, 14, 20], [1, 14, 20]], dtype=torch.int64)
    prep._cached_wall_positions_base.cache_clear()

    # Fixed 3 image spans (77, 70, 70), varying trailing text length including > MAX_SEQ_LENGTH
    for idx, tail in enumerate((16, 48, 120, 250, 600)):
        types = [0] * 67 + [1] * 77 + [0] * 6 + [1] * 70 + [0] * 6 + [1] * 70 + [0] * tail
        mm = torch.tensor([types], dtype=torch.int32)
        full = SimpleNamespace(
            input_ids=torch.zeros((1, len(types)), dtype=torch.int64),
            attention_mask=torch.ones((1, len(types)), dtype=torch.int64),
        )
        ref = model.model.compute_3d_position_ids(
            full.input_ids,
            None,
            image_grid_thw=grids,
            attention_mask=full.attention_mask,
            mm_token_type_ids=mm,
        )
        ref_delta = model.model.rope_deltas.clone()
        model.model.rope_deltas = torch.tensor([[9999]])
        actual = prep._compute_wall_positions(
            model.model, model.model.compute_3d_position_ids, full, mm, grids
        )
        assert actual.is_contiguous()
        assert torch.equal(actual, ref)
        assert torch.equal(model.model.rope_deltas, ref_delta)
        if idx == 3:
            # First 4 lengths <= MAX_SEQ_LENGTH share 1 cached base entry -> 3 hits!
            info = prep._cached_wall_positions_base.cache_info()
            assert info.misses == 1 and info.hits >= 3

    # Instance-level override on get_vision_position_ids must bypass cache
    inner = _make_position_model().model
    orig_fn = inner.get_vision_position_ids
    inner.get_vision_position_ids = lambda *a, **kw: orig_fn(*a, **kw) + 5
    mm = torch.tensor([[0, 1, 1, 1, 1, 0]], dtype=torch.int32)
    g = torch.tensor([[1, 4, 4]], dtype=torch.int64)
    full = SimpleNamespace(
        input_ids=torch.zeros((1, 6), dtype=torch.int64),
        attention_mask=torch.ones((1, 6), dtype=torch.int64),
    )
    expected = inner.compute_3d_position_ids(
        full.input_ids, None, image_grid_thw=g, attention_mask=full.attention_mask, mm_token_type_ids=mm
    )
    actual = prep._compute_wall_positions(inner, inner.compute_3d_position_ids, full, mm, g)
    assert torch.equal(actual, expected)


def test_state_preparation_numpy_fast_paths_and_validation():
    rng = np.random.default_rng(77)
    minimum = torch.from_numpy(rng.normal(size=26).astype(np.float32))
    delta = torch.from_numpy((rng.uniform(0.1, 2.0, size=26)).astype(np.float32))
    for dtype in (np.float32, np.float64):
        raw = rng.normal(scale=3.0, size=26).astype(dtype)
        actual = prep.normalize_vector(raw, minimum, delta, name="state")
        expected = (
            ((torch.as_tensor(raw, dtype=torch.float32) - minimum) / delta) * 2.0 - 1.0
        ).clamp(-1.0, 1.0).view(1, 1, 26)
        assert torch.equal(actual, expected)

    # _mask26 numpy/None/torch fast paths + error contracts
    for candidate in (
        None,
        np.asarray([1] * 20 + [0] * 6, dtype=np.float32),
        np.asarray([1] * 20 + [0] * 6, dtype=np.int64),
        np.asarray([True] * 20 + [False] * 6, dtype=np.bool_),
        torch.tensor([1] * 20 + [0] * 6, dtype=torch.int64),
    ):
        mask = prep._mask26(candidate, name="agent_pos_mask")
        assert mask.shape == (1, 1, 26) and mask.dtype == torch.float32 and mask.is_contiguous()
        assert mask[0, 0, :20].eq(1.0).all() and mask[0, 0, 20:].eq(0.0).all()

    with pytest.raises(ValueError, match="26 entries"):
        prep._mask26(np.ones(25, dtype=np.float32), name="agent_pos_mask")
    with pytest.raises(ValueError, match="zero or one"):
        prep._mask26(np.full(26, 2.0, dtype=np.float32), name="agent_pos_mask")
    with pytest.raises(ValueError, match="exact X2 profile"):
        prep._mask26(np.ones(26, dtype=np.float32), name="agent_pos_mask")


def test_real_yicheng_checkpoint_162_states_bit_exact():
    ckpt = Path("/mnt/nvme/miyaa/work/ckpt/gzw_yc_v1116_meta_v1_c_qspeed_resume10k20k_1203/10_20000")
    ds = Path("/mnt/nvme/miyaa/work/dataset/20261203-day-desktop_sf_lg_sort_pkg_v3-lzy@MASTER_SLAVE_MODE@2026_12_03_11_53_34")
    if not (ckpt.is_dir() and ds.is_dir()):
        pytest.skip("Yicheng checkpoint/dataset not present on this host")

    examples_dir = str(Path(__file__).resolve().parents[1] / "examples")
    if examples_dir not in sys.path:
        sys.path.insert(0, examples_dir)
    import wall_qwen35_openloop as ol
    from rpu_backend.adapters.wall_qwen35 import checkpoint as ckpt_mod

    proc = ckpt_mod._load_wall_qwen35_hf_processor(ckpt)
    ckpt_mod.extend_wall_qwen35_tokenizer(proc.tokenizer, target_vocab=prep.CHECKPOINT_VOCAB_SIZE)
    proc.tokenizer.padding_side = "right"
    prep._configure_atomic_action_suffix(proc)
    assert proc._wall_prefix_plan is not None and proc._wall_prefix_plan.digit_split_ready is True

    norm = torch.load(ckpt / "normalizer_propri.pth", map_location="cpu", weights_only=True)
    state_min = norm["min.x2_normal"].detach().float().contiguous()
    state_delta = norm["delta.x2_normal"].detach().float().contiguous()
    meta = json.loads((ds / "openloop_meta.json").read_text())
    inst_entry = next(iter(json.loads((ds / "instruction.json").read_text()).values()))
    traj_data = json.loads(
        (ds / "20261203-day-desktop_sf_lg_sort_pkg_v3-lzy@MASTER_SLAVE_MODE@2026_12_03_11_53_34.json").read_text()
    )["data"]
    starts = list(range(0, len(traj_data), 16))
    assert len(starts) == 162

    grids = torch.tensor([[1, 14, 22], [1, 14, 20], [1, 14, 20]], dtype=torch.int64)
    grids_t = tuple(tuple(r) for r in grids.tolist())
    model_fast = _make_position_model()
    model_ref = _make_position_model()
    apos = prep._mask26(ol.MASK26, name="agent_pos_mask")

    img_id = proc.tokenizer.convert_tokens_to_ids("<|image_pad|>")
    neg1_frames = 0
    fast_frames = 0
    for start in starts:
        state = ol._make_state26(traj_data[start])
        norm_s = prep.normalize_vector(
            state, state_min, state_delta, name="state", clamp=YICHENG_V1116_PROFILE.normalizer_clamp
        )
        bins_vals = prep._digitize_state_bins(norm_s, apos, bins=512)
        s_str = " ".join(map(str, bins_vals))
        instruction = {
            "task": meta["base_instruction"] + meta["frame_meta_blocks"][start],
            "detail": inst_entry["detailed_instruction"],
        }
        prefix, postfix = prep.build_prompt(
            instruction,
            state_string=s_str,
            action_horizon=16,
            embodiment_name=YICHENG_V1116_PROFILE.embodiment_name,
            frequency_hz=32,
        )
        fast_full, fast_plen, fast_meta = prep._tokenize_wall_prompt(
            proc,
            prefix=prefix,
            expanded_prefix=None,
            postfix=postfix,
            grids=grids,
            merge_length=4,
            action_horizon=16,
            state_string=s_str,
            state_bins_values=bins_vals,
            grids_tuple=grids_t,
            return_fast_meta=True,
        )
        has_neg1 = any(b < 0 for b in bins_vals)
        if has_neg1:
            neg1_frames += 1
            assert fast_meta is None
        else:
            fast_frames += 1
            assert fast_meta is not None
        exp_prefix = prep._expand_wall_prefix(prefix, grids_t, 4)
        ref_full = proc.tokenizer(
            [exp_prefix + postfix],
            return_tensors="pt",
            padding=True,
            padding_side="right",
            truncation=False,
        )
        ref_pref = proc.tokenizer([exp_prefix], return_tensors="pt", padding=False, truncation=False)
        assert torch.equal(fast_full.input_ids, ref_full.input_ids)
        assert torch.equal(fast_full.attention_mask, ref_full.attention_mask)
        assert fast_plen == int(ref_pref.input_ids.shape[1])

        total_len = int(fast_full.input_ids.shape[1])
        mm_ref = torch.from_numpy((ref_full.input_ids.numpy() == img_id).astype(np.int32))
        if fast_meta is not None:
            image_spans, meta_img_id = fast_meta
            assert meta_img_id == img_id
            mm_fast = torch.from_numpy(
                prep._cached_wall_mm_base(image_spans, prep.MAX_SEQ_LENGTH)[:, :total_len].copy(order="C")
            )
            assert torch.equal(mm_fast, mm_ref)
        else:
            image_spans = None
            mm_fast = torch.from_numpy((fast_full.input_ids.numpy() == img_id).astype(np.int32))
            assert torch.equal(mm_fast, mm_ref)

        pos_fast = prep._compute_wall_positions(
            model_fast.model,
            model_fast.model.compute_3d_position_ids,
            fast_full,
            mm_fast,
            grids,
            image_spans=image_spans,
            grids_tuple=grids_t,
            all_ones_mask=(fast_meta is not None),
        )
        pos_ref = model_ref.model.compute_3d_position_ids(
            input_ids=ref_full.input_ids,
            inputs_embeds=None,
            image_grid_thw=grids,
            video_grid_thw=None,
            attention_mask=ref_full.attention_mask,
            past_key_values=None,
            mm_token_type_ids=mm_ref,
        )
        assert torch.equal(pos_fast, pos_ref)
        assert torch.equal(model_fast.model.rope_deltas, model_ref.model.rope_deltas)

    assert neg1_frames == 43 and fast_frames == 119


def test_prepare_wall_qwen35_input_normalizer_clamp_neg1_and_511_parity():
    tokenizer = _make_qwen35_like_fast_tokenizer()
    processor = SimpleNamespace(
        image_processor=_make_image_processor(do_resize=True),
        tokenizer=tokenizer,
    )
    prep._configure_atomic_action_suffix(processor)
    state_min = torch.full((26,), -1.0, dtype=torch.float32)
    state_delta = torch.full((26,), 2.0, dtype=torch.float32)
    mask_np = np.asarray([1.0] * 20 + [0.0] * 6, dtype=np.float32)
    images = _camera_images()
    model_fast = _make_position_model()
    model_ref = _make_position_model()

    # Out-of-range < q001 on first, middle, and last active dims + > q999 on dim 5.
    state_oob = np.zeros(26, dtype=np.float32)
    state_oob[0] = -1.5   # normalized = -1.5 -> bin -1 when unclamped, 0 when clamped
    state_oob[11] = -1.36
    state_oob[19] = -1.1
    state_oob[5] = 1.4    # normalized = +1.4 -> bin 511 either way

    base_kwargs = dict(
        images=images,
        instruction="Sort the parcel into chute A",
        state=state_oob,
        state_min=state_min,
        state_delta=state_delta,
        dataset_key="x2_normal",
        agent_pos_mask=mask_np,
        dof_mask=mask_np,
        pixel_dtype=torch.float16,
    )

    # Yicheng profile disables clamping -> "-1" enters prompt and matches HF tokenizer bit-for-bit.
    yc_out = prep.prepare_wall_qwen35_input(
        processor, model_fast, profile=YICHENG_V1116_PROFILE, **base_kwargs
    )
    yc_delta = model_fast.model.rope_deltas.clone()
    yc_ref, yc_ref_delta = _reference_prepare(
        processor, model_ref, profile=YICHENG_V1116_PROFILE, **base_kwargs
    )
    _assert_prepared_bit_exact(yc_out, yc_delta, yc_ref, yc_ref_delta)
    assert float(yc_out.normalized_state[0, 0, 0]) == pytest.approx(-1.5)
    assert float(yc_out.normalized_state[0, 0, 5]) == pytest.approx(1.4)
    decoded_yc = tokenizer.decode(yc_out.input_ids[0].tolist(), skip_special_tokens=False)
    assert "Proprioception: -1 " in decoded_yc
    assert " 511 " in decoded_yc
    assert " -1\n<|im_end|>" in decoded_yc

    # CES v1010 profile keeps clamping -> "-1" becomes "0" and matches HF tokenizer bit-for-bit.
    ces_out = prep.prepare_wall_qwen35_input(
        processor, model_fast, profile=CES_V1010_PROFILE, **base_kwargs
    )
    ces_delta = model_fast.model.rope_deltas.clone()
    ces_ref, ces_ref_delta = _reference_prepare(
        processor, model_ref, profile=CES_V1010_PROFILE, **base_kwargs
    )
    _assert_prepared_bit_exact(ces_out, ces_delta, ces_ref, ces_ref_delta)
    assert float(ces_out.normalized_state[0, 0, 0]) == pytest.approx(-1.0)
    assert float(ces_out.normalized_state[0, 0, 5]) == pytest.approx(1.0)
    decoded_ces = tokenizer.decode(ces_out.input_ids[0].tolist(), skip_special_tokens=False)
    assert "Proprioception: 0 " in decoded_ces
    assert "-1" not in decoded_ces.split("Proprioception:")[1]
    assert not torch.equal(yc_out.input_ids, ces_out.input_ids)

    # Explicit normalizer_clamp overrides profile default in both directions.
    yc_forced_clamp = prep.prepare_wall_qwen35_input(
        processor, model_fast, profile=YICHENG_V1116_PROFILE, normalizer_clamp=True, **base_kwargs
    )
    assert torch.equal(yc_forced_clamp.input_ids, ces_out.input_ids)
    ces_forced_unclamp = prep.prepare_wall_qwen35_input(
        processor, model_fast, profile=CES_V1010_PROFILE, normalizer_clamp=False, **base_kwargs
    )
    assert torch.equal(ces_forced_unclamp.input_ids, yc_out.input_ids)

    # High-only out-of-range (> q999 -> bin 511, no -1) under Yicheng stays on Level-2 fast path.
    state_high = np.zeros(26, dtype=np.float32)
    state_high[5] = 1.8
    high_kwargs = {**base_kwargs, "state": state_high}
    high_out = prep.prepare_wall_qwen35_input(
        processor, model_fast, profile=YICHENG_V1116_PROFILE, **high_kwargs
    )
    high_delta = model_fast.model.rope_deltas.clone()
    high_ref, high_ref_delta = _reference_prepare(
        processor, model_ref, profile=YICHENG_V1116_PROFILE, **high_kwargs
    )
    _assert_prepared_bit_exact(high_out, high_delta, high_ref, high_ref_delta)
    assert float(high_out.normalized_state[0, 0, 5]) == pytest.approx(1.8)
    assert " 511 " in tokenizer.decode(high_out.input_ids[0].tolist(), skip_special_tokens=False)
