"""End-to-end orchestration for the exact Wall Qwen3.5 checkpoint.

The base Qwen3.5 vision/text path uses the normal RhinoForge adapter.  The
action expert remains a separate Qwen3.5 native handle. Its projections and
Euler integration use FP16 on RPU in both Graph arms; time/Ada precomputation
and normalization remain CPU FP32. WALL_QWEN35_OPT binds the cold graph plan.
"""

from __future__ import annotations

import contextlib
import functools
import os
import threading
from concurrent.futures import ThreadPoolExecutor
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Any

import torch

from rpu_backend.adapters.qwen3_5 import Qwen3_5Adapter
from rpu_backend.api.qwen3_5_cache import Qwen3_5Cache

from .preprocessing import (
    CHECKPOINT_VOCAB_SIZE,
    DEFAULT_CAMERAS,
    DEFAULT_ROBOT_ID,
    MAX_SEQ_LENGTH,
    STATE_DIM,
    SPECIAL_TOKENS,
    WALL_PREFILL_GRAPH_MAX_ENTRIES,
    WALL_PREFIX_BUCKETS,
    WallQwen35PreparedInput,
    prepare_wall_qwen35_input,
    _configure_atomic_action_suffix,
)


_INSTALL_LOCK = threading.Lock()
_VISION_OPT_IN = "QWEN3_5_VISION_ALLOW_NUMERIC_BLOCKED"
_VISION_GRAPH_MAX_ENTRIES = "QWEN3_5_VISION_GRAPH_MAX_ENTRIES"
_COEXIST_PERSISTENT_ENV = "RPU_FUSED_COEXIST_KEEP_PERSISTENT_GEN"
_TRUE_ENV_VALUES = frozenset({"1", "true", "True", "on"})
# Cold opt-in: Vision and Prefill REPLAYs return after enqueue so the next
# stage's host preparation overlaps device execution (rpu_backend.graph).
_DEFERRED_GRAPHS_ENV = "RPU_WALL_QWEN35_DEFERRED_GRAPHS"


def _complete_deferred_on_error(method):
    """Wait for a deferred Prefill batch before an error leaves the request."""

    @functools.wraps(method)
    def wrapper(self, *args, **kwargs):
        try:
            return method(self, *args, **kwargs)
        except BaseException:
            if getattr(self, "_deferred_graphs", False):
                from rpu_backend.graph import wait_inflight

                wait_inflight()
            raise

    return wrapper


def _deferred_graphs_requested() -> bool:
    value = os.environ.get(_DEFERRED_GRAPHS_ENV, "0")
    if value not in ("0", "1"):
        raise ValueError(f"{_DEFERRED_GRAPHS_ENV} accepts only 0 or 1")
    return value == "1"


def _configure_prefill_chunks(text_state, *, optimized: bool, max_prefix_length: int = 384) -> None:
    """Cold Wall prefill envelope with whole-bucket co-resident SPM admission."""
    if not optimized:
        return
    maximum = max_prefix_length
    handle = text_state.handle
    torch.ops.rpu.qwen3_5_set_chunk_size_cap(handle, 0)
    torch.ops.rpu.qwen3_5_set_chunk_envelope(handle, maximum, maximum)
    # Native admission still checks kernel validity and current co-resident
    # SPM. Optimized Wall requires one outer chunk for every physical bucket;
    # reject a smaller resolved plan before entering a retained Graph instead
    # of silently selecting a split plan after Vision/Action allocations grow.
    # This is policy-owned state, not a public exact chunk request.
    torch.ops.rpu.qwen3_5_set_prefill_chunk_size(handle, 0)
    text_state.prefill_require_whole_bucket = True


def _configure_padded_embedding(text_owner, text_state, *, max_prefix_length: int = 384) -> None:
    """Bind the exact Wall vocabulary and stable per-request ID staging."""

    try:
        op = torch.ops.rpu.gather_embedding_padded
    except AttributeError as exc:
        raise RuntimeError(
            "Wall Qwen3.5 requires native gather_embedding_padded support; "
            "rebuild RhinoForge against the ABI-6 rpu_ops package"
        ) from exc
    if not callable(op):
        raise RuntimeError(
            "Wall Qwen3.5 native gather_embedding_padded entry is not callable"
        )
    embed = getattr(text_owner, "embed_tokens", None)
    vocab = getattr(embed, "weight", None)
    if (
        not isinstance(vocab, torch.Tensor)
        or vocab.device.type != "rpu"
        or vocab.dtype != torch.float16
        or tuple(vocab.shape) != (CHECKPOINT_VOCAB_SIZE, 2048)
        or not vocab.is_contiguous()
        or vocab.storage_offset() != 0
    ):
        raise RuntimeError(
            "Wall Qwen3.5 requires a contiguous RPU FP16 embedding vocabulary "
            f"[{CHECKPOINT_VOCAB_SIZE},2048] after text installation"
        )
    text_state.wall_embedding_vocab = vocab
    text_state.wall_embedding_ids = torch.empty(
        max_prefix_length, dtype=torch.int32, device="rpu"
    )
    buckets = list(range(64, max_prefix_length + 1, 64))
    if max_prefix_length >= 512 and 464 not in buckets:
        buckets.insert(buckets.index(512), 464)
    text_state.wall_embedding_buckets = tuple(buckets)


def _profile_scope(name: str):
    """Return a stable model-stage range for Torch profiler attribution.

    PyTorch's private ``_profiler_enabled`` predicate does not report Kineto's
    CPU + PrivateUse1 session reliably on this release. These four coarse model
    scopes are therefore always constructed, matching GraphCache's public range
    behavior and avoiding a false-negative trace with only generic ATen names.
    """

    return torch.profiler.record_function(name)


def _wall_modules():
    # Imports are delayed so importing rpu_backend remains cheap and so the
    # checkpoint/action modules can keep board-only dependencies private.
    from . import action as action_module
    from . import checkpoint as checkpoint_module

    return checkpoint_module, action_module


def _required(module, name):
    value = getattr(module, name, None)
    if not callable(value):
        raise RuntimeError(
            f"wall_qwen35 integration requires {module.__name__}.{name}()"
        )
    return value


def _text_config(config):
    return getattr(config, "text_config", config)


def _load_base_model(checkpoint: Path, checkpoint_module, *, manifest):
    """Instantiate the standard HF class and stream only its base tensors."""

    from transformers import AutoConfig
    from transformers.models.qwen3_5.modeling_qwen3_5 import (
        Qwen3_5ForConditionalGeneration,
    )

    config = AutoConfig.from_pretrained(checkpoint, local_files_only=True)
    tc = _text_config(config)
    tc.vocab_size = CHECKPOINT_VOCAB_SIZE
    tc._attn_implementation = "eager"
    config.vocab_size = CHECKPOINT_VOCAB_SIZE
    config._attn_implementation = "eager"
    stream = _required(checkpoint_module, "stream_load_wall_qwen35_base_model")

    # The exact helper owns meta construction and streams only admitted base
    # tensors. Never fall back to from_pretrained or mask a helper TypeError.
    model = stream(
        None,
        checkpoint,
        config=config,
        model_class=Qwen3_5ForConditionalGeneration,
        dtype=torch.float16,
        manifest=manifest,
    )
    if model is None:
        raise RuntimeError("base-model streaming helper returned no model")
    return model


def _load_processor(checkpoint: Path, checkpoint_module):
    processor = checkpoint_module._load_wall_qwen35_hf_processor(checkpoint)
    tokenizer = processor.tokenizer
    extender = _required(checkpoint_module, "extend_wall_qwen35_tokenizer")
    extender(tokenizer, target_vocab=CHECKPOINT_VOCAB_SIZE)
    if len(tokenizer) != CHECKPOINT_VOCAB_SIZE:
        raise ValueError(
            f"Wall tokenizer width {len(tokenizer)} != {CHECKPOINT_VOCAB_SIZE}"
        )
    expected_ids = tuple(range(248077, 248083))
    actual_ids = tuple(tokenizer.convert_tokens_to_ids(t) for t in SPECIAL_TOKENS)
    if actual_ids != expected_ids:
        raise ValueError(
            f"Wall special-token IDs {actual_ids} do not match {expected_ids}"
        )
    tokenizer.padding_side = "right"
    _configure_atomic_action_suffix(processor)
    return processor


def _load_norm_vectors(checkpoint: Path, kind: str, dataset_key: str, *, profile=None):
    if dataset_key != "x2_normal":
        raise ValueError(
            "initial Wall Qwen3.5 profile requires dataset_key='x2_normal'"
        )
    payload = torch.load(
        checkpoint / f"normalizer_{kind}.pth",
        map_location="cpu", weights_only=True,
    )
    try:
        minimum = payload[f"min.{dataset_key}"].detach().float().contiguous()
        delta = payload[f"delta.{dataset_key}"].detach().float().contiguous()
    except KeyError as error:
        raise KeyError(
            f"normalizer_{kind}.pth has no dataset key {dataset_key!r}"
        ) from error
    expected = ((profile.action_horizon, STATE_DIM) if kind == "action" and profile is not None and profile.action_normalizer_per_step else (STATE_DIM,))
    if tuple(minimum.shape) != expected or tuple(delta.shape) != expected:
        raise ValueError(f"{kind} normalizer must have shape {expected}")
    if not bool(torch.isfinite(minimum).all() and torch.isfinite(delta).all() and (delta > 0).all()):
        raise ValueError(f"{kind} normalizer must be finite with positive delta")
    return minimum, delta


def _require_wall_vision_mxint8_runtime():
    """Fail before weight loading on a stale extension or missing programs."""
    import torch

    import rpu_backend

    native = getattr(rpu_backend, "_cpp_ext", None)
    available = getattr(native, "_source_vision_mxint8_available", None)
    if not callable(available) or not available():
        raise RuntimeError(
            "MXINT8 vision tower requires rpu_ops with the vision MXINT8 "
            "programs and a RhinoForge extension rebuilt against it")
    if not hasattr(torch.ops.rpu, "qwen3_5_quantize_vision_mxint8_weights"):
        raise RuntimeError(
            "the loaded extension lacks qwen3_5_quantize_vision_mxint8_weights")


def _require_wall_vision_fp8_runtime():
    """Fail before weight loading on a stale extension or missing FP8 programs."""
    import torch
    import rpu_backend

    native = getattr(rpu_backend, "_cpp_ext", None)
    available = getattr(native, "_source_vision_fp8_w8a8_available", None)
    if not callable(available) or not available():
        raise RuntimeError(
            "FP8 W8A8 vision tower requires rpu_ops with the FP8 W8A8 "
            "programs and a RhinoForge extension rebuilt against it")
    if not hasattr(torch.ops.rpu, "qwen3_5_quantize_vision_fp8_weights"):
        raise RuntimeError(
            "the loaded extension lacks qwen3_5_quantize_vision_fp8_weights")


def _require_wall_lang_fp8_runtime():
    """Fail before weight loading on a stale extension or missing FP8 programs."""
    import torch
    import rpu_backend

    native = getattr(rpu_backend, "_cpp_ext", None)
    available = getattr(native, "_source_lang_fp8_w8a8_available", None)
    if not callable(available) or not available():
        raise RuntimeError(
            "FP8 W8A8 language prefill requires rpu_ops with the FP8 W8A8 "
            "programs and a RhinoForge extension rebuilt against it")
    if not hasattr(torch.ops.rpu, "qwen3_5_quantize_lang_fp8_weights"):
        raise RuntimeError(
            "the loaded extension lacks qwen3_5_quantize_lang_fp8_weights")


class WallQwen35Runtime:
    """One-process owner of the base and action Qwen3.5 RPU handles."""

    def __init__(
        self,
        checkpoint: str | Path,
        *,
        dataset_key: str = "x2_normal",
        robot_id: str | int = DEFAULT_ROBOT_ID,
        camera_names: Sequence[str] = DEFAULT_CAMERAS,
        max_seq_len: int = MAX_SEQ_LENGTH,
        allow_numeric_blocked_vision: bool = False,
        wall_qwen35_opt: bool | None = None,
        rtc_enabled: bool = False,
        num_flow_steps: int | None = None,
        profile: Any | None = None,
        action_precision: str | None = None,
        vision_precision: str | None = None,
        lang_precision: str | None = None,
    ):
        self.checkpoint = Path(checkpoint).expanduser().resolve()
        self.dataset_key = str(dataset_key)
        if isinstance(robot_id, bool) or str(robot_id) != DEFAULT_ROBOT_ID:
            raise ValueError(
                "initial Wall Qwen3.5 profile requires robot_id='10070'"
            )
        self.robot_id = str(robot_id)
        self.camera_names = tuple(camera_names)
        self.max_seq_len = int(max_seq_len)
        if self.camera_names != DEFAULT_CAMERAS:
            raise ValueError(f"Wall Qwen3.5 requires cameras {DEFAULT_CAMERAS!r}")
        if self.max_seq_len != MAX_SEQ_LENGTH:
            raise ValueError("initial Wall Qwen3.5 profile requires max_seq_len=780")
        if not isinstance(allow_numeric_blocked_vision, bool):
            raise ValueError("allow_numeric_blocked_vision must be bool")
        self.allow_numeric_blocked_vision = allow_numeric_blocked_vision
        from .execution import resolve_wall_qwen35_opt
        if wall_qwen35_opt is None:
            wall_qwen35_opt = resolve_wall_qwen35_opt()
        if type(wall_qwen35_opt) is not bool:
            raise ValueError("wall_qwen35_opt must be bool")
        self.wall_qwen35_opt = wall_qwen35_opt
        if type(rtc_enabled) is not bool:
            raise ValueError("rtc_enabled must be bool")
        if rtc_enabled and not wall_qwen35_opt:
            raise ValueError("RTC requires WALL_QWEN35_OPT=1")
        self.rtc_enabled = rtc_enabled
        self._deferred_graphs = _deferred_graphs_requested()
        if self._deferred_graphs and not wall_qwen35_opt:
            raise ValueError(f"{_DEFERRED_GRAPHS_ENV}=1 requires WALL_QWEN35_OPT=1")
        from .action import validate_wall_num_flow_steps
        if num_flow_steps is not None:
            num_flow_steps = validate_wall_num_flow_steps(num_flow_steps)
        self._closed = False
        self._installed = False
        self._owned_vision_env = False
        self._owned_vision_graph_entries_env = False
        self._owned_coexist_persistent_env = False
        self._previous_caching_allocator = None
        self._base_adapter = None
        self.base_model = None
        self.base_cache = None
        self.action_expert = None
        self._manifest = profile
        self._processor = None
        self._image_executor = None
        self._image_preprocessor = None

        checkpoint_module, _ = _wall_modules()
        if self._manifest is None:
            self._manifest = _required(
                checkpoint_module, "preflight_wall_qwen35_checkpoint"
            )(self.checkpoint)
        else:
            self._manifest = _required(
                checkpoint_module, "_admit_manifest"
            )(self.checkpoint, self._manifest)
        self.profile = self._manifest.profile
        self.num_flow_steps = (self.profile.default_num_flow_steps if num_flow_steps is None
                               else num_flow_steps)
        from . import mxint8 as action_mxint8
        self.action_precision = action_mxint8.resolve_precision(action_precision)
        if (self.action_precision == "mxint8"
                and self.profile.name not in action_mxint8.SUPPORTED_PROFILES):
            raise ValueError(
                f"MXINT8 Action supports only {action_mxint8.SUPPORTED_PROFILES}")
        self.action_w_spm_layers = action_mxint8.resolve_action_w_spm_layers()
        if self.action_w_spm_layers and self.action_precision != "mxint8":
            raise ValueError(
                f"{action_mxint8.ACTION_SPM_W_ENV} requires action_precision='mxint8'"
            )
        # Each module precision is configured independently via its own
        # argument / environment variable (ACTION / VISION / LANG).
        self.lang_precision = action_mxint8.resolve_lang_precision(lang_precision)
        if (self.lang_precision == "fp8_w8a8"
                and self.profile.name not in action_mxint8.SUPPORTED_PROFILES):
            raise ValueError(
                "FP8 W8A8 language prefill supports only "
                f"{action_mxint8.SUPPORTED_PROFILES}")
        self.vision_precision = action_mxint8.resolve_vision_precision(vision_precision)
        if (self.vision_precision in ("mxint8", "fp8_w8a8")
                and self.profile.name not in action_mxint8.VISION_SUPPORTED_PROFILES):
            raise ValueError(
                f"{self.vision_precision} vision tower supports only "
                f"{action_mxint8.VISION_SUPPORTED_PROFILES}")
        self.action_horizon = self.profile.action_horizon
        if self.action_horizon == 16 and not self.wall_qwen35_opt:
            raise ValueError("Wall horizon 16 requires WALL_QWEN35_OPT=1")
        self._state_min, self._state_delta = _load_norm_vectors(
            self.checkpoint, "propri", self.dataset_key, profile=self.profile
        )
        self._action_min, self._action_delta = _load_norm_vectors(
            self.checkpoint, "action", self.dataset_key, profile=self.profile
        )

    @classmethod
    def from_checkpoint(cls, checkpoint, **kwargs):
        return cls(checkpoint, **kwargs)

    def install(self):
        if self._closed:
            raise RuntimeError("WallQwen35Runtime is closed")
        if self._installed:
            return self
        if not self.allow_numeric_blocked_vision:
            raise NotImplementedError(
                "Wall Qwen3.5 image inference uses RhinoForge's numeric-blocked "
                "Qwen3.5 vision path; pass allow_numeric_blocked_vision=True for "
                "controlled evaluation"
            )
        if not _INSTALL_LOCK.acquire(blocking=False):
            raise RuntimeError("another Wall Qwen3.5 installation is in progress")
        checkpoint_module, action_module = _wall_modules()
        try:
            from .profile import require_ces_v1010_runtime

            if self.profile.uses_v1010_envelope:
                require_ces_v1010_runtime()
            from .execution import configure_wall_qwen35_execution
            configure_wall_qwen35_execution(
                self.wall_qwen35_opt,
                **({"rtc_enabled": True} if self.rtc_enabled else {}),
            )
            # Wall alternates three live FusedModelBase handles (vision, base
            # text, and action).  The native switch is sampled once, so bind it
            # before the first handle is installed.  Without it, each handle's
            # first allocation advances the process-wide persistent generation
            # and forces the other two back through allocation/Graph BUILD.
            coexist_value = os.environ.get(_COEXIST_PERSISTENT_ENV)
            if coexist_value is None:
                os.environ[_COEXIST_PERSISTENT_ENV] = "1"
                self._owned_coexist_persistent_env = True
            elif coexist_value not in _TRUE_ENV_VALUES:
                raise RuntimeError(
                    "Wall Qwen3.5 requires the cold runtime setting "
                    f"{_COEXIST_PERSISTENT_ENV}=1; start a fresh process "
                    f"instead of using {coexist_value!r}"
                )
            if os.environ.get(_VISION_OPT_IN) != "1":
                os.environ[_VISION_OPT_IN] = "1"
                self._owned_vision_env = True
            # Packed: one triple signature. Split: retain all camera shapes so
            # the face/wrist alternation cannot evict a READY entry.
            required_vision_entries = 1 if self.wall_qwen35_opt else 3
            vision_entries = os.environ.get(_VISION_GRAPH_MAX_ENTRIES)
            if vision_entries is None:
                os.environ[_VISION_GRAPH_MAX_ENTRIES] = str(required_vision_entries)
                self._owned_vision_graph_entries_env = True
            else:
                from rpu_backend.adapters.qwen3_5.vision import (
                    _parse_vision_graph_max_entries,
                )

                try:
                    if _parse_vision_graph_max_entries(vision_entries) < required_vision_entries:
                        raise ValueError("Vision cache is too small for the selected arm")
                except (TypeError, ValueError) as exc:
                    raise RuntimeError(
                        "Wall Qwen3.5 requires "
                        f"{_VISION_GRAPH_MAX_ENTRIES} to be a valid positive "
                        f"GraphCache capacity >= {required_vision_entries}"
                    ) from exc
            from rpu_backend.adapters.qwen3_5.vision import (
                _require_packed_spatial_vision_native,
            )

            _require_packed_spatial_vision_native()
            num_flow_steps = getattr(self, "num_flow_steps", self.profile.inference_steps)
            step_options = ({"num_flow_steps": num_flow_steps} if num_flow_steps != 10 else {})
            action_module.require_wall_fp16_loop_runtime(self.action_horizon, **step_options)
            if self.rtc_enabled:
                action_module.require_wall_rtc_runtime(self.action_horizon)
            # The source image-preprocess Graph stays out of the public runner:
            # its scalar DDR scatter kernels corrupted outputs and hung the RPU
            # during validation. CPU preprocessing remains the policy path.
            if self.wall_qwen35_opt:
                # Process-global allocator policy is owned for this live Wall
                # instance only. DataPtr deleters retain their allocator, so
                # restoring the switch never changes ownership of live tensors.
                self._previous_caching_allocator = torch.rpu.get_caching_allocator()
                torch.rpu.set_caching_allocator(True)
            self._processor = _load_processor(self.checkpoint, checkpoint_module)
            self.base_model = _load_base_model(
                self.checkpoint, checkpoint_module, manifest=self._manifest
            )
            self.base_model.config._attn_implementation = "eager"
            _text_config(self.base_model.config)._attn_implementation = "eager"
            self.base_model.eval()
            self.base_model.model.visual._wall_qwen35_packed_vision = self.wall_qwen35_opt
            is_ces = self.profile.uses_v1010_envelope
            if is_ces:
                self.base_model.model.visual._wall_qwen35_v1010 = True
                self.base_model.model.visual._wall_qwen35_checkpoint_manifest = self._manifest
            # Cold, policy-owned label for both packed and per-image Graphs.
            # Keep generic Qwen3.5 naming unchanged outside the Wall runtime.
            # Do not use _rpu_*: preinstall reserves that namespace for public
            # hardware settings and rejects pre-existing internal runtime state.
            self.base_model.model.visual._wall_qwen35_vision_graph_op_id = "rpu_wall_qwen35_vision"
            # This VLA uses the base decoder only to populate six physical K/V
            # prefixes for the action expert.  It never consumes language
            # logits, and its 256277-row tied head cannot satisfy the generic
            # RPU col-swizzle multiple.  Keep that exception explicit and local.
            self.base_model._wall_qwen35_cache_only_no_lm_head = True
            # The vision install is lazy (first forward after this point);
            # publish its precision before that install can run.
            vision_precision = getattr(self, "vision_precision", "fp16")
            lang_precision = getattr(self, "lang_precision", "fp16")
            if vision_precision == "mxint8":
                _require_wall_vision_mxint8_runtime()
            elif vision_precision == "fp8_w8a8":
                _require_wall_vision_fp8_runtime()
            if lang_precision == "fp8_w8a8":
                _require_wall_lang_fp8_runtime()
            os.environ["RPU_WALL_QWEN35_VISION_PRECISION"] = vision_precision
            os.environ["RPU_WALL_QWEN35_LANG_PRECISION"] = lang_precision
            self._base_adapter = Qwen3_5Adapter(self.base_model)
            self._base_adapter.to_rpu(max_seq_len=self.max_seq_len)
            # The generic adapter deliberately keeps variable-length prefill as
            # a one-shot graph.  Wall has a finite <=384 prefix envelope, so
            # opt into a retained bucket cache after the text handle is fully
            # installed.  This is process-local policy state, not a public
            # Qwen3.5 execution option.
            import rpu_backend as _rb

            text_owner = getattr(
                getattr(self.base_model, "model", None),
                "language_model",
                None,
            )
            text_state = getattr(text_owner, "_rpu_qwen3_5", None)
            if text_state is None:
                raise RuntimeError(
                    "Wall Qwen3.5 base install did not publish text runtime state"
                )
            if is_ces:
                torch.ops.rpu.qwen3_5_set_wall_v1010(text_state.handle)
                text_state.wall_v1010_profile = True
            prefix_limit = getattr(self.profile, "max_prefix_length", 384)
            if self.wall_qwen35_opt:
                _configure_padded_embedding(text_owner, text_state, **({"max_prefix_length": prefix_limit} if is_ces else {}))
            _configure_prefill_chunks(text_state, optimized=self.wall_qwen35_opt,
                                      **({"max_prefix_length": prefix_limit} if is_ces else {}))
            # A bucket's final GDN chunk has three possible native node/grid
            # envelopes (1, 2..31, or 32+ valid rows). Capacity covers the
            # finite cross-product; entries remain allocated lazily.
            text_state.prefill_graph_cache = _rb.graph.GraphCache(
                max_entries=(len(self.profile.prefix_buckets) * 3 if is_ces else WALL_PREFILL_GRAPH_MAX_ENTRIES),
                require_single_segment=self.wall_qwen35_opt,
            )
            text_state.prefill_graph_sig = None
            text_state.prefill_bucket_sizes = self.profile.prefix_buckets if is_ces else WALL_PREFIX_BUCKETS
            text_state.prefill_graph_op_id = "rpu_wall_qwen35_prefill"
            # Enable exact same-shape M-RoPE table reuse where the prompt
            # position tensor repeats; tables are still refreshed outside graph
            # capture whenever a request has different positions.
            text_state.prefill_rope_cache = None
            self.base_cache = Qwen3_5Cache.from_config(
                _text_config(self.base_model.config),
                max_seq_len=self.max_seq_len,
            )

            load_action = _required(
                action_module, "load_wall_qwen35_action_module"
            )
            self.action_expert = load_action(
                self.checkpoint,
                manifest=self._manifest,
                action_min=self._action_min,
                action_delta=self._action_delta,
            )
            patch_action = _required(
                action_module, "patch_wall_qwen35_action_for_rpu"
            )
            patched = patch_action(
                self.action_expert,
                max_seq_len=self.max_seq_len,
                one_graph=self.wall_qwen35_opt,
                **step_options,
                **({"rtc_enabled": True} if self.rtc_enabled else {}),
                **({"action_precision": "mxint8"}
                   if getattr(self, "action_precision", "fp16") == "mxint8" else {}),
                **({"w_spm_layers": self.action_w_spm_layers}
                   if getattr(self, "action_w_spm_layers", ()) else {}),
            )
            if patched is not None:
                self.action_expert = patched
            action_state = getattr(self.action_expert, "_rpu_qwen3_5", None)
            if action_state is None:
                raise RuntimeError(
                    "Wall Qwen3.5 action install did not publish runtime state"
                )
            if (
                self.wall_qwen35_opt
                and os.environ.get("RPU_WALL_QWEN35_SHARED_PREFIX_KV", "1") != "0"
            ):
                bind_shared = getattr(action_module, "bind_wall_qwen35_shared_prefix_kv", None)
                if bind_shared is not None:
                    bind_shared(self.action_expert, self.base_cache)
            if getattr(self, "_deferred_graphs", False) and not (
                getattr(action_state, "action_one_graph", False)
                and getattr(action_state, "action_prefix_source", False)
            ):
                # The host prefix copy reads the base KV cache that an
                # in-flight Prefill writes; only the in-Graph copy may overlap.
                raise RuntimeError(
                    f"{_DEFERRED_GRAPHS_ENV}=1 requires the one-Graph Action "
                    "with the in-Graph source prefix copy"
                )
            worker_count = min(16, max(6, os.cpu_count() or 6))
            self._image_executor = ThreadPoolExecutor(
                max_workers=worker_count, thread_name_prefix="wall-image"
            )
            # Start worker resources during installation, without reading any
            # request images or preparing/caching an observation.
            ready = threading.Barrier(worker_count + 1, timeout=10.0)
            try:
                started = [self._image_executor.submit(ready.wait)
                           for _ in range(worker_count)]
                ready.wait()
                for future in started:
                    future.result()
            except BaseException:
                ready.abort()
                raise
            if (
                os.environ.get("WALL_QWEN35_NEON_PREPROCESS", "1") != "0"
                and hasattr(torch.ops, "rpu")
                and hasattr(torch.ops.rpu, "wall_qwen35_neon_warmup")
            ):
                try:
                    n_thr = int(os.environ.get("WALL_QWEN35_NEON_THREADS", "0"))
                except ValueError:
                    n_thr = 0
                torch.ops.rpu.wall_qwen35_neon_warmup(n_thr)
            self._installed = True
            return self
        except BaseException:
            self.close()
            raise
        finally:
            _INSTALL_LOCK.release()

    def to(self, device):
        if str(device) not in {"rpu", "rpu:0"}:
            raise ValueError("WallQwen35Runtime supports only device='rpu'")
        return self.install()

    def _prepare(self, *, images, instruction, state, agent_pos_mask, dof_mask):
        with _profile_scope("wall_qwen35_preprocess"):
            return prepare_wall_qwen35_input(
                self._processor,
                self.base_model,
                images=images,
                instruction=instruction,
                state=state,
                state_min=self._state_min,
                state_delta=self._state_delta,
                dataset_key=self.dataset_key,
                robot_id=self.robot_id,
                agent_pos_mask=agent_pos_mask,
                dof_mask=dof_mask,
                camera_names=self.camera_names,
                max_seq_length=self.max_seq_len,
                image_executor=self._image_executor,
                pixel_dtype=torch.float16,
                image_preprocessor=self._image_preprocessor,
                action_horizon=self.action_horizon,
                state_bins=self.profile.state_bins,
                image_targets=self.profile.image_targets,
                normalizer_clamp=getattr(self.profile, "normalizer_clamp", True),
                profile=self.profile,
            )

    def _build_prefix(self, prepared: WallQwen35PreparedInput):
        # A completed action call may leave its temporary allocation high-water
        # mark behind, especially after an exact-prefix Graph miss/priming call.
        # Vision must start at the same temporary base on BUILD and REPLAY, not
        # append its packed workspace to the previous component's dead Temps.
        # These resets are OUTSIDE component capture scopes: persistent state
        # and retained Graphs survive, and no Graph is made non-replayable.
        torch.ops.rpu.spm_alloc_reset_temporary()
        try:
            # This path always submits a complete multi-token prefix at zero.
            # Native build_gdn initializes recurrent/conv SPM on its first
            # prefill chunk; full attention inserts current KV before reading.
            # DDR clearing here only repeats that work and flushes unused rows.
            # Keep the general Qwen3_5Cache.reset() clearing contract unchanged.
            if not 1 < prepared.prefix_length <= min(
                getattr(self.profile, "max_prefix_length", max(WALL_PREFIX_BUCKETS)), self.base_cache.max_seq_len
            ):
                raise ValueError("Wall cache restart requires a complete multi-token prefix")
            if not getattr(self, "_prefix_cache_initialized", False):
                self.base_cache.reset()
            self.base_cache.position = 0
            self.base_cache._seen_tokens = 0
            # Qwen3.5 vision STEP0 accepts host folded patches and performs the
            # explicit CPU/RPU handoff itself. Keep this pointer off RPU before
            # entering the lazy vision installer/captured graph.
            pixel_values = prepared.pixel_values.detach().to(
                device="cpu", dtype=torch.float16
            ).contiguous()
            # Opt-in: Vision and Prefill REPLAYs return after enqueue, so the
            # Prefill and Action host preparation overlap the device. Every
            # later submission or device read waits (rpu_backend.graph).
            if getattr(self, "_deferred_graphs", False):
                from rpu_backend.graph import deferred_completion

                deferred = deferred_completion()
            else:
                deferred = contextlib.nullcontext()
            with torch.inference_mode(), _profile_scope(
                "wall_qwen35_vision_text_prefill"
            ), deferred:
                output = self.base_model(
                    input_ids=prepared.prefix_input_ids,
                    attention_mask=prepared.prefix_attention_mask,
                    position_ids=prepared.prefix_position_ids,
                    past_key_values=self.base_cache,
                    pixel_values=pixel_values,
                    image_grid_thw=prepared.image_grid_thw,
                    mm_token_type_ids=prepared.prefix_mm_token_type_ids,
                    use_cache=True,
                    return_dict=True,
                    logits_to_keep=1,
                )
            logits = getattr(output, "logits", None)
            if not isinstance(logits, torch.Tensor) or tuple(logits.shape) != (1, 1, 0):
                raise RuntimeError(
                    "Wall base decoder must use the explicit cache-only/no-lm-head "
                    f"contract, got logits shape {getattr(logits, 'shape', None)}"
                )
            if int(self.base_cache.position) != prepared.prefix_length:
                raise RuntimeError(
                    "base prefix cache position drift: "
                    f"{self.base_cache.position} != {prepared.prefix_length}"
                )
            self._prefix_cache_initialized = True
            return self.base_cache
        except BaseException:
            self._prefix_cache_initialized = False
            raise
        finally:
            # Vision already closes its own boundary before Text. Close the
            # Text -> Action boundary even on failure; KV/GDN state is not Temp.
            torch.ops.rpu.spm_alloc_reset_temporary()

    @_complete_deferred_on_error
    def predict_action_chunk(
        self,
        *,
        images: Mapping[str, Any],
        instruction: str | Mapping[str, Any],
        state: Any | None = None,
        proprioception: Any | None = None,
        agent_pos_mask: Any | None = None,
        dof_mask: Any | None = None,
        noise_seed: int | None = None,
        initial_noise: Any | None = None,
        rtc_prefix_actions: Any | None = None,
        inference_delay: int = 0,
    ) -> dict[str, Any]:
        if not self._installed:
            raise RuntimeError("call runtime.to('rpu') before inference")
        if self._closed:
            raise RuntimeError("WallQwen35Runtime is closed")
        if noise_seed is not None and (
            isinstance(noise_seed, bool) or not isinstance(noise_seed, int)
        ):
            raise ValueError("noise_seed must be an integer or None")
        if initial_noise is not None and noise_seed is not None:
            raise ValueError("provide either noise_seed or initial_noise, not both")
        if (state is None) == (proprioception is None):
            raise ValueError(
                "provide exactly one of state or proprioception"
            )
        state_value = state if state is not None else proprioception
        from .rtc import validate_rtc_prefix, normalize_rtc_prefix
        rtc_prefix, delay = validate_rtc_prefix(
            rtc_prefix_actions, inference_delay,
            enabled=getattr(self, "rtc_enabled", False),
            action_horizon=self.action_horizon, max_delay=self.profile.rtc_max_delay,
        )
        rtc_norm = (normalize_rtc_prefix(rtc_prefix, self._action_min, self._action_delta)
                    if delay else None)
        prepared = self._prepare(
            images=images,
            instruction=instruction,
            state=state_value,
            agent_pos_mask=agent_pos_mask,
            dof_mask=dof_mask,
        )
        prefix_cache = self._build_prefix(prepared)
        _, action_module = _wall_modules()
        if initial_noise is None:
            resolved_noise_seed = 0 if noise_seed is None else noise_seed
            generator = torch.Generator(device="cpu").manual_seed(
                resolved_noise_seed
            )
            action = torch.randn(
                (1, self.action_horizon, STATE_DIM),
                generator=generator, dtype=torch.float32,
            )
            noise_source = "cpu_seed"
        else:
            try:
                action = torch.as_tensor(initial_noise, dtype=torch.float32)
            except (TypeError, ValueError, RuntimeError) as exc:
                raise ValueError("initial_noise must be tensor-like") from exc
            if action.device.type != "cpu":
                raise ValueError("initial_noise must be on CPU")
            if tuple(action.shape) == (self.action_horizon, STATE_DIM):
                action = action.unsqueeze(0)
            if tuple(action.shape) != (1, self.action_horizon, STATE_DIM):
                raise ValueError(
                    f"initial_noise must have shape [{self.action_horizon},26] or [1,{self.action_horizon},26], "
                    f"got {tuple(action.shape)}"
                )
            if not bool(torch.isfinite(action).all()):
                raise ValueError("initial_noise must contain only finite values")
            action = action.contiguous().clone()
            resolved_noise_seed = None
            noise_source = "explicit"
        noise_snapshot = action.clone()
        padding_action = ((-self._action_min) / self._action_delta) * 2.0 - 1.0
        if getattr(self.profile, "normalizer_clamp", True):
            padding_action = padding_action.clamp(-1.0, 1.0)
        padding_action = padding_action.view(1, -1, STATE_DIM)
        padding_velocity = padding_action - noise_snapshot
        with torch.inference_mode(), _profile_scope(
            "wall_qwen35_action_denoise_loop"
        ):
            action = action_module.run_wall_qwen35_action_loop(
                self.action_expert, action=action, dof_mask=prepared.dof_mask,
                padding_velocity=padding_velocity,
                position_ids=prepared.action_position_ids,
                prefix_cache=prefix_cache, prefix_len=prepared.prefix_length,
                **({"rtc_prefix_actions": rtc_norm, "inference_delay": delay} if delay else {}),
            )
        result = (action + 1.0) * 0.5
        result = result * self._action_delta.view(1, -1, STATE_DIM)
        result = result + self._action_min.view(1, -1, STATE_DIM)
        actions = result.to(
            device="cpu", dtype=torch.float32
        ).contiguous().clone()
        if delay:
            # The RPU conditions on the FP16 prefix at every step. Preserve the
            # client's exact FP32 physical prefix at the public boundary rather
            # than accumulate normalize/half/de-normalize roundoff across calls.
            actions[:, :delay] = rtc_prefix
        base_owner = getattr(
            getattr(self.base_model, "model", None), "language_model", None
        )
        base_plan = getattr(base_owner, "_rpu_last_execution_plan", None)
        plan_extra = {}
        if isinstance(base_plan, dict):
            for key in ("bucket_len", "execution_len", "padding_rows", "chunk_size"):
                if key in base_plan:
                    plan_extra[key] = base_plan[key]
        return {
            "actions": actions,
            "actions_norm": action.to(
                device="cpu", dtype=torch.float32
            ).contiguous().clone(),
            "prefix_length": prepared.prefix_length,
            "extra": {
                "action_horizon": self.action_horizon,
                "checkpoint_profile": self.profile.name,
                "noise_seed": resolved_noise_seed,
                "noise_source": noise_source,
                "wall_qwen35_opt": self.wall_qwen35_opt,
                "action_execution": "fp16_one_graph" if self.wall_qwen35_opt else "fp16_steps",
                "action_precision": getattr(self, "action_precision", "fp16"),
                "action_w_spm_layers": list(getattr(self, "action_w_spm_layers", ())),
                "vision_precision": getattr(self, "vision_precision", "fp16"),
                "lang_precision": getattr(self, "lang_precision", "fp16"),
                "num_flow_steps": getattr(self, "num_flow_steps", self.profile.inference_steps),
                "action_graph_calls": 1 if self.wall_qwen35_opt else getattr(self, "num_flow_steps", self.profile.inference_steps),
                "action_prefix_bucket": self.action_expert._rpu_qwen3_5.action_prefix_bucket,
                "vision_graph_calls": 1 if self.wall_qwen35_opt else 3,
                "prefix_bucket": plan_extra.pop("bucket_len", None),
                "base_prefill": plan_extra,
                "rtc_enabled": getattr(self, "rtc_enabled", False),
                "inference_delay": delay,
                "rtc_mode": "training_time" if delay else None,
            },
        }

    def close(self):
        if self._closed:
            return
        image_preprocessor = getattr(self, "_image_preprocessor", None)
        if image_preprocessor is not None:
            image_preprocessor.close()
            self._image_preprocessor = None
        image_executor = getattr(self, "_image_executor", None)
        if image_executor is not None:
            image_executor.shutdown(wait=True, cancel_futures=True)
            self._image_executor = None
        base_model = self.base_model

        # Vision is installed lazily by the first prefix forward.  Retire it
        # explicitly before dropping the model; otherwise its Graph queue and
        # native handle survive until cyclic GC happens to collect the patched
        # HF model.
        if base_model is not None:
            fusion = getattr(base_model, "model", None)
            vision = getattr(fusion, "visual", None)
            if vision is not None and any(
                hasattr(vision, name)
                for name in (
                    "_rpu_vision_handle",
                    "_rpu_vision_installing_handle",
                    "_rpu_vision_graph_cache",
                )
            ):
                from rpu_backend.adapters.qwen3_5.vision import (
                    _rollback_qwen3_5_vision_install,
                )

                _rollback_qwen3_5_vision_install(vision)

        # Both synthetic action and base text handles use the shared Qwen3.5
        # state shape.  Clear every retained GraphCache before invoking the
        # handle finalizer.  Cleanup errors deliberately propagate: releasing
        # process ownership after an unproven teardown could admit a second
        # policy over leaked native state.
        for owner, cache_names in (
            (self.action_expert, ("action_graph_cache", "graph_cache")),
            (
                getattr(
                    getattr(base_model, "model", None),
                    "language_model",
                    None,
                ),
                (
                    "graph_cache",
                    "prefill_graph_cache",
                    "prefill_debug_graph_cache",
                ),
            ),
        ):
            state = getattr(owner, "_rpu_qwen3_5", None)
            if state is None:
                continue
            for cache_name in cache_names:
                cache = getattr(state, cache_name, None)
                if cache is not None:
                    cache.clear()
            finalizer = getattr(state, "handle_finalizer", None)
            if finalizer is not None and getattr(finalizer, "alive", False):
                finalizer()

        if base_model is not None:
            from rpu_backend.api.causal_lm import _release_live_instance

            _release_live_instance(base_model)

        self.base_cache = None
        self.action_expert = None
        self.base_model = None
        self._base_adapter = None
        self._processor = None
        previous_allocator = getattr(self, "_previous_caching_allocator", None)
        if previous_allocator is not None:
            torch.rpu.set_caching_allocator(previous_allocator)
            self._previous_caching_allocator = None
        self._installed = False
        self._closed = True
        if getattr(self, "_owned_vision_env", False):
            os.environ.pop(_VISION_OPT_IN, None)
            self._owned_vision_env = False
        if getattr(self, "_owned_vision_graph_entries_env", False):
            os.environ.pop(_VISION_GRAPH_MAX_ENTRIES, None)
            self._owned_vision_graph_entries_env = False
        if getattr(self, "_owned_coexist_persistent_env", False):
            os.environ.pop(_COEXIST_PERSISTENT_ENV, None)
            self._owned_coexist_persistent_env = False

    def __enter__(self):
        return self.install()

    def __exit__(self, exc_type, exc, traceback):
        self.close()

    def __del__(self):
        try:
            self.close()
        except Exception:
            pass


__all__ = ["WallQwen35Runtime"]
