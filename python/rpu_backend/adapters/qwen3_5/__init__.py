"""Qwen3.5 adapter and multimodal orchestration entry.

Qwen3.5 (``Qwen3_5ForConditionalGeneration``) is a VL model whose text backbone
interleaves full-attention and Gated-DeltaNet (GDN) linear layers per
``text_config.layer_types``. The package follows the Hugging Face model hierarchy:

  ``Qwen3_5ForConditionalGeneration``   ← ``__init__.py``: top forward + lm_head + register
          ├── ``Qwen3_5VisionModel``      ← ``vision.py`` (experimental 2B/4B path)
          └── ``Qwen3_5Model`` (fusion)   ← ``__init__.py``: ``_rpu_qwen3_5_forward``
                    └── ``Qwen3_5TextModel``   ← ``text.py`` (text backbone)

This module owns the top-level forward, language-model head, adapter registration,
and the public ``Qwen3_5Adapter`` export. ``text.py`` owns the text backbone and
``vision.py`` owns the controlled vision path.
"""
from __future__ import annotations

import threading
import types

import torch
import torch.nn.functional as F
from transformers.models.qwen3_5.modeling_qwen3_5 import (
    Qwen3_5CausalLMOutputWithPast,
)

from rpu_backend.api.causal_lm import _claim_live_instance
from rpu_backend.runtime.device import extract_to_device_target, is_rpu_device_target
from rpu_backend.api.errors import RPUBackendError, UnsupportedModelError
from rpu_backend.api.qwen3_5_cache import (
    QWEN3_5_OPTIONAL_PADDING_CAP,
    QWEN3_5_TOTAL_PADDING_CAP,
    Qwen3_5Cache,
)
from rpu_backend.runtime.registry import register_adapter
from rpu_backend.runtime.weights import transform_linear_weight

# Text backbone (== HF Qwen3_5TextModel). Re-export the layer classifier from
# the package entry point.
from .text import (  # noqa: F401
    _text_config,
    _validate_text_install_options,
    _validate_layer_types,
    _selected_planar_lang_source_ops,
    layer_types_to_is_full,
    install_qwen3_5_text_for_rpu,
    run_qwen3_5_text,
)
# Vision tower (== HF Qwen3_5VisionModel).
from .vision import (
    _require_packed_spatial_vision_native,
    install_qwen3_5_vision_for_rpu,
    fuse_visual_embeds,
)


# (hidden_size, intermediate_size, num_hidden_layers, num_key_value_heads).
# Qwen3.5-0.8B uses head_dim=256 and num_attention_heads=8.
# Dense small models only — MoE rejected.
#
# Kept at module scope so package preflight and installation share one table.
_SUPPORTED_PROFILES = frozenset({
    (1024, 3584, 24, 2),   # Qwen3.5-0.8B
    (2048, 6144, 24, 2),   # Qwen3.5-2B
    (2560, 9216, 32, 4),   # Qwen3.5-4B
    (4096, 12288, 32, 4),  # Qwen3.5-9B (untied lm_head)
})


_SWIZZLE_LOCK = threading.Lock()
_WALL_CACHE_ONLY_MARKER = "_wall_qwen35_cache_only_no_lm_head"
_WALL_CACHE_ONLY_ADMITTED = "_wall_qwen35_cache_only_admitted"
_WALL_QWEN35_VOCAB_SIZE = 256277
_WALL_QWEN35_HIDDEN_SIZE = 2048
_WALL_QWEN35_MAX_PREFIX_ROWS = 384
_WALL_QWEN35_PREFIX_BUCKETS = (64, 128, 192, 256, 320, 384)


_QWEN3_5_TEXT_STATE_ATTRS = (
    "handle",
    "handle_finalizer",
    "graph_cache",
    "max_seq_len",
    "num_layers",
    "hidden_size",
    "rotary_dim",
    "rope_theta",
    "mrope_section",
    "padding_budget",
    "prefill_graph",
)


def _admit_wall_cache_only_model(model) -> bool:
    """Admit only the exact streamed Wall model to the no-lm-head path."""

    if getattr(model, _WALL_CACHE_ONLY_MARKER, False) is not True:
        return False
    tc = _text_config(model.config)
    fusion = getattr(model, "model", None)
    inner = getattr(fusion, "language_model", fusion)
    embed = getattr(inner, "embed_tokens", None)
    output = model.get_output_embeddings()
    problems = []
    manifest = getattr(model, "_wall_qwen35_checkpoint_manifest", None)
    try:
        # The process-local admission token and file identities are owned by
        # the exact Wall checkpoint loader.  Python marker attributes, model
        # geometry, and tied-weight identity alone are intentionally
        # insufficient to bypass the generic language head.
        from rpu_backend.adapters.wall_qwen35.checkpoint import _admit_manifest

        if manifest is None:
            raise ValueError("exact checkpoint manifest is missing")
        _admit_manifest(getattr(manifest, "root", None), manifest)
    except Exception as error:
        problems.append(f"exact checkpoint manifest is invalid: {error}")
    if getattr(model, "_wall_qwen35_load_complete", False) is not True:
        problems.append("exact checkpoint stream load is incomplete")
    if int(getattr(tc, "vocab_size", -1)) != _WALL_QWEN35_VOCAB_SIZE:
        problems.append(f"text vocab_size must be {_WALL_QWEN35_VOCAB_SIZE}")
    if not bool(getattr(tc, "tie_word_embeddings", False)):
        problems.append("text config must use tied word embeddings")
    if embed is None or output is None or not hasattr(output, "weight"):
        problems.append("tied input/output embedding is unavailable")
    elif (
        tuple(embed.weight.shape) != (_WALL_QWEN35_VOCAB_SIZE, int(tc.hidden_size))
        or output.weight is not embed.weight
    ):
        problems.append("input/output embedding identity or shape drifted")
    if problems:
        raise UnsupportedModelError(
            "Qwen3.5 cache-only/no-lm-head is private to the exact Wall "
            "checkpoint: " + "; ".join(problems)
        )
    setattr(model, _WALL_CACHE_ONLY_ADMITTED, True)
    return True


def _is_admitted_wall_cache_only(model) -> bool:
    return (
        getattr(model, _WALL_CACHE_ONLY_MARKER, False) is True
        and getattr(model, _WALL_CACHE_ONLY_ADMITTED, False) is True
        and getattr(model, "_wall_qwen35_load_complete", False) is True
    )


def _wall_qwen35_padded_embedding(text_model, input_ids, *, defer_to_vision=False):
    """Gather one exact Wall prefix directly into its physical RPU bucket.

    Installation publishes the model-owned FP16 vocabulary and one stable
    384-element int32 staging allocation on the text runtime state.  Only the
    valid prefix view is refreshed per request. Deferred Vision execution
    uploads a complete bucket with -1 tail IDs, then gathers and zeroes the tail
    inside its Graph into fresh output storage.

    Return ``None`` for ordinary Qwen3.5 state so the generic ``nn.Embedding``
    path remains byte-for-byte unchanged.
    """

    state = getattr(text_model, "_rpu_qwen3_5", None)
    names = (
        "wall_embedding_vocab",
        "wall_embedding_ids",
        "wall_embedding_buckets",
    )
    available = tuple(hasattr(state, name) for name in names) if state is not None else ()
    if not available or not any(available):
        return None
    if not all(available):
        missing = [name for name, present in zip(names, available) if not present]
        raise RuntimeError(
            "Wall Qwen3.5 padded embedding state is incomplete: "
            + ", ".join(missing)
        )
    if not isinstance(input_ids, torch.Tensor):
        raise TypeError("Wall Qwen3.5 input_ids must be a Tensor")
    if input_ids.device.type != "cpu":
        raise ValueError("Wall Qwen3.5 padded embedding requires CPU input_ids")
    if input_ids.dim() != 2 or int(input_ids.shape[0]) != 1:
        raise ValueError(
            "Wall Qwen3.5 padded embedding requires input_ids shape [1, N]"
        )
    if (
        input_ids.dtype is torch.bool
        or input_ids.dtype.is_floating_point
        or input_ids.dtype.is_complex
    ):
        raise TypeError("Wall Qwen3.5 input_ids must have an integer dtype")

    valid_rows = int(input_ids.shape[1])
    buckets = tuple(int(value) for value in state.wall_embedding_buckets)
    v1010 = getattr(state, "wall_v1010_profile", False) is True
    maximum = 512 if v1010 else _WALL_QWEN35_MAX_PREFIX_ROWS
    expected_buckets = (64, 128, 192, 256, 320, 384, 448, 464, 512) if v1010 else tuple(range(64, maximum + 1, 64))
    if buckets != expected_buckets:
        raise RuntimeError(
            "Wall Qwen3.5 embedding buckets drifted from the exact profile: "
            f"{buckets}"
        )
    output_rows = next((value for value in buckets if valid_rows <= value), None)
    if valid_rows < 1 or output_rows is None:
        raise ValueError(
            "Wall Qwen3.5 prefix length must satisfy "
            f"1 <= N <= {maximum}, got {valid_rows}"
        )

    vocab = state.wall_embedding_vocab
    staging = state.wall_embedding_ids
    if (
        vocab.dtype != torch.float16
        or vocab.dim() != 2
        or tuple(vocab.shape) != (
            _WALL_QWEN35_VOCAB_SIZE,
            _WALL_QWEN35_HIDDEN_SIZE,
        )
        or not vocab.is_contiguous()
        or vocab.storage_offset() != 0
    ):
        raise RuntimeError(
            "Wall Qwen3.5 embedding vocabulary must be contiguous RPU FP16 "
            f"[{_WALL_QWEN35_VOCAB_SIZE},{_WALL_QWEN35_HIDDEN_SIZE}]"
        )
    if (
        staging.dtype != torch.int32
        or staging.dim() != 1
        or int(staging.numel()) != maximum
        or not staging.is_contiguous()
        or staging.device != vocab.device
    ):
        raise RuntimeError(
            f"Wall Qwen3.5 embedding ID staging must be contiguous int32 [{maximum}] "
            "on the vocabulary device"
        )

    ids_cpu = input_ids.reshape(-1).contiguous()
    minimum_value, maximum_value = torch.aminmax(ids_cpu)
    minimum = int(minimum_value.item())
    maximum = int(maximum_value.item())
    if minimum < 0 or maximum >= _WALL_QWEN35_VOCAB_SIZE:
        raise ValueError(
            "Wall Qwen3.5 input_ids are outside the embedding vocabulary: "
            f"min={minimum}, max={maximum}, vocab={_WALL_QWEN35_VOCAB_SIZE}"
        )
    if defer_to_vision:
        # -1 is a private padding sentinel understood by the source gather.
        # A fixed bucket keeps kernel geometry stable when logical length changes.
        staged = torch.full((output_rows,), -1, dtype=torch.int32)
        staged[:valid_rows].copy_(ids_cpu)
        ids = staging.narrow(0, 0, output_rows)
        ids.copy_(staged)
    else:
        if v1010:
            raise ValueError("CES v1010 requires the admitted in-Graph source embedding boundary")
        ids = staging.narrow(0, 0, valid_rows)
        ids.copy_(ids_cpu.to(dtype=torch.int32))
    if defer_to_vision:
        hidden = torch.empty((output_rows, _WALL_QWEN35_HIDDEN_SIZE),
                             dtype=vocab.dtype, device=vocab.device)
    else:
        hidden = torch.ops.rpu.gather_embedding_padded(
            vocab, ids, valid_rows, output_rows
        )
    if (
        hidden.dtype != torch.float16
        or tuple(hidden.shape) != (output_rows, _WALL_QWEN35_HIDDEN_SIZE)
        or not hidden.is_contiguous()
        or hidden.device != vocab.device
    ):
        raise RuntimeError(
            "gather_embedding_padded returned an invalid Wall embedding tensor"
        )
    return hidden.unsqueeze(0), valid_rows


def _qwen3_5_text_runtime_state(model):
    """Return the complete live text state, or ``None`` for partial state."""
    if getattr(model, "_rpu_swizzled", False) is not True:
        return None
    if getattr(model, "_rpu_swizzle_started", False) is not True:
        return None
    fusion = getattr(model, "model", None)
    if fusion is None:
        return None
    inner = getattr(fusion, "language_model", fusion)
    state = getattr(inner, "_rpu_qwen3_5", None)
    if state is None or any(
        not hasattr(state, name) for name in _QWEN3_5_TEXT_STATE_ATTRS
    ):
        return None
    finalizer = state.handle_finalizer
    if state.handle is None or finalizer is None:
        return None
    if not getattr(finalizer, "alive", False):
        return None
    if state.graph_cache is None or state.prefill_graph is None:
        return None
    if getattr(inner, "_rpu_qwen3_5_text_install_started", False) is not True:
        return None
    if (
        not _is_admitted_wall_cache_only(model)
        and getattr(model, "_lm_head_w_rpu_keepalive", None) is None
    ):
        return None
    installed_forward = vars(model).get("forward")
    if not (
        getattr(installed_forward, "__self__", None) is model
        and getattr(installed_forward, "__func__", None)
        is _rpu_qwen3_5_forward
    ):
        return None
    return state


def _sync_adapter_text_state(adapter, state) -> None:
    adapter._handle = state.handle
    adapter._graph_cache = state.graph_cache
    adapter._rpu_is_ready = True


def _cleanup_failed_text_install(
    adapter, model, inner, had_instance_forward, original_forward
) -> None:
    """Retire a failed text install without unpoisoning mutated weights."""
    state = getattr(inner, "_rpu_qwen3_5", None) if inner is not None else None
    graph_cache = getattr(state, "graph_cache", None)
    if graph_cache is not None:
        try:
            graph_cache.clear()
        except Exception:
            pass

    finalizer = getattr(state, "handle_finalizer", None)
    if finalizer is not None and getattr(finalizer, "alive", False):
        try:
            finalizer()
        except Exception:
            pass
    if inner is not None:
        vars(inner).pop("_rpu_qwen3_5", None)
    model_state = vars(model)
    model_state.pop("_lm_head_w_rpu_keepalive", None)
    if had_instance_forward:
        model_state["forward"] = original_forward
    else:
        model_state.pop("forward", None)
    adapter._handle = None
    adapter._graph_cache = None
    adapter._rpu_is_ready = False


def _config_profile(config):
    tc = _text_config(config)
    return (int(tc.hidden_size), int(tc.intermediate_size),
            int(tc.num_hidden_layers), int(tc.num_key_value_heads))


def _check_profile(config) -> None:
    """Raise UnsupportedModelError for MoE or out-of-envelope profiles."""
    tc = _text_config(config)
    n_experts = int(getattr(tc, "num_experts", 0) or 0)
    if n_experts > 0:
        raise UnsupportedModelError(
            f"Qwen3.5 MoE (num_experts={n_experts}) is out of scope; only dense "
            "small models (0.8B/2B/4B/9B) are supported by the RPU graph-building port."
        )
    profile = _config_profile(config)
    if profile not in _SUPPORTED_PROFILES:
        raise UnsupportedModelError(
            f"Qwen3.5 profile {profile} is not supported (SPM envelope / not yet "
            f"validated). Supported profiles: {sorted(_SUPPORTED_PROFILES)}."
        )


class Qwen3_5Adapter:
    """Orchestration adapter for Qwen3.5 (== ForConditionalGeneration + fusion).

    Lifecycle:
      1. ``__init__(model)`` — profile + layer_types fail-fast guards.
      2. ``to_rpu()`` — install the text backbone C++ handle, prep lm_head,
         leave the vision tower for lazy first-image install, and replace the
         top-level forward. Returns the model.

    The adapter retains the C++ handle and per-model GraphCache.
    """

    def __init__(self, model, *, rpu_execution=None):
        from rpu_backend.api._execution import (
            bind_rpu_execution,
            normalize_rpu_execution,
        )

        supported_execution = {
            "prefill": ("chunk_size", "padding_rows", "padding_budget"),
        }
        normalized_execution = None
        if rpu_execution is not None:
            normalized_execution = normalize_rpu_execution(
                rpu_execution,
                entry_point="Qwen3_5Adapter",
                supported=supported_execution,
            )
            fixed_chunk = normalized_execution.get("prefill", {}).get(
                "chunk_size"
            )
            if isinstance(fixed_chunk, int) and fixed_chunk % 64 and fixed_chunk != 464:
                raise ValueError(
                    "Qwen3_5Adapter: prefill chunk_size must be a multiple of "
                    f"64, got {fixed_chunk}"
                )

        self.model = model
        _check_profile(model.config)
        _validate_layer_types(model.config)
        cache_only = _admit_wall_cache_only_model(model)
        vocab_size = int(getattr(_text_config(model.config), "vocab_size", -1))
        if not cache_only and vocab_size % 128:
            raise UnsupportedModelError(
                "Qwen3.5 lm_head vocab_size must be divisible by 128 before "
                f"RPU weight transformation, got {vocab_size}"
            )
        self._rpu_execution = bind_rpu_execution(
            model,
            normalized_execution if rpu_execution is not None else None,
            entry_point="Qwen3_5Adapter",
            supported=supported_execution,
        )
        self.preflight_execution(model.config, self._rpu_execution)
        state = _qwen3_5_text_runtime_state(model)
        self._handle = getattr(state, "handle", None)
        self._graph_cache = getattr(state, "graph_cache", None)
        self._rpu_is_ready = state is not None

        if getattr(model.to, "__rpu_wrapped__", False):
            return

        original_to = model.to

        def rpu_aware_to(*args, **kwargs):
            target = extract_to_device_target(args, kwargs)
            if target is not None and is_rpu_device_target(
                target, entry_point="Qwen3_5Adapter.model.to"
            ):
                if len(args) > 1 or set(kwargs) - {"device"}:
                    raise ValueError(
                        "model.to('rpu') takes no extra args/kwargs; call "
                        "Qwen3_5Adapter(model).to_rpu(max_seq_len=...) for a "
                        "non-default sequence horizon."
                    )
                return self.to_rpu()
            if (
                self._rpu_is_ready
                or getattr(self.model, "_rpu_swizzled", False)
                or getattr(self.model, "_rpu_swizzle_started", False)
            ):
                raise RPUBackendError(
                    f"model.to({target!r}) rejected: weights are swizzled for RPU "
                    "(irreversible). Reload the model to use another device."
                )
            return original_to(*args, **kwargs)

        rpu_aware_to.__rpu_wrapped__ = True
        model.to = rpu_aware_to

    @classmethod
    def preflight(cls, config) -> None:
        _check_profile(config)
        _validate_layer_types(config)

    @classmethod
    def preflight_execution(cls, config, execution_config) -> None:
        prefill = execution_config.get("prefill", {})
        padding_budget = prefill.get("padding_budget")
        if (
            isinstance(padding_budget, int)
            and padding_budget > QWEN3_5_OPTIONAL_PADDING_CAP
        ):
            raise ValueError(
                "Qwen3.5 prefill padding_budget exceeds the cache-backed "
                f"maximum {QWEN3_5_OPTIONAL_PADDING_CAP}: got "
                f"{padding_budget}. Refusing before loading model weights."
            )
        padding_rows = prefill.get("padding_rows")
        if (
            isinstance(padding_rows, int)
            and padding_rows > QWEN3_5_TOTAL_PADDING_CAP
        ):
            raise ValueError(
                "Qwen3.5 prefill padding_rows exceeds the cache-backed "
                f"maximum {QWEN3_5_TOTAL_PADDING_CAP}: got {padding_rows}. "
                "Refusing before loading model weights."
            )
        requested = prefill.get("chunk_size", "auto")
        if not isinstance(requested, int):
            return
        if requested % 64 and requested != 464:
            raise ValueError(
                "Qwen3.5 prefill chunk_size must be a multiple of 64, got "
                f"{requested}. Refusing before loading model weights."
            )
        tc = _text_config(config)
        from .text import CERTIFIED_CHUNK_ENVELOPE
        env = CERTIFIED_CHUNK_ENVELOPE.get(
            (int(tc.num_hidden_layers), int(tc.hidden_size))
        )
        if env is not None and env[1] > 0 and requested > env[1]:
            raise UnsupportedModelError(
                f"Qwen3.5 prefill chunk_size={requested} exceeds this profile's "
                f"certified ceiling {env[1]}; max certified KV length is "
                f"{env[0]}. Refusing before loading model weights."
            )

    def to_rpu(self, max_seq_len=8192):
        """Install text backbone + lm_head and patch the top-level forward.

        Order (A→B→C→D matters): text first (creates the handle the rest read),
        lm_head after (uses ``get_output_embeddings``), lazy vision state next,
        and forward replacement last.
        """
        model = self.model
        # Revalidate the process-local exact-checkpoint capability immediately
        # before any ownership claim, dtype conversion, or weight swizzle.
        # Constructor-time admission alone is insufficient across a delayed
        # install because checkpoint files may have changed in the meantime.
        cache_only = _admit_wall_cache_only_model(model)
        state = _qwen3_5_text_runtime_state(model)
        if state is not None:
            _sync_adapter_text_state(self, state)
            return model
        if self._rpu_is_ready or getattr(model, "_rpu_swizzled", False):
            self._handle = None
            self._graph_cache = None
            self._rpu_is_ready = False
            raise RPUBackendError(
                "Qwen3_5Adapter.to_rpu(): the ready marker exists but text "
                "runtime ownership is incomplete; reload the model."
            )
        if getattr(model, "_rpu_swizzle_started", False):
            raise RPUBackendError(
                "Qwen3_5Adapter.to_rpu(): a prior install failed after mutation; "
                "reload the model before retrying."
            )
        vision_model = getattr(getattr(model, "model", None), "visual", None)
        packed_vision = getattr(vision_model, "_wall_qwen35_packed_vision", False)
        if type(packed_vision) is not bool:
            raise ValueError("Wall packed vision mode must be a cold boolean setting")
        if packed_vision:
            # Vision installs lazily, but its ABI must be admitted before the
            # text tower's irreversible transformation in this shared model.
            _require_packed_spatial_vision_native()
        # Cold handle/environment settings must fail before live ownership is
        # claimed and before dtype conversion/weight swizzling can mutate the model.
        max_seq_len, _, _ = _validate_text_install_options(max_seq_len)
        import rpu_backend as _rb

        selected_planar_source = _selected_planar_lang_source_ops(_rb)
        if selected_planar_source and not cache_only:
            raise UnsupportedModelError(
                "Wall planar language source GEMMs require the admitted "
                "cache-only Wall Qwen3.5 checkpoint"
            )
        if not _SWIZZLE_LOCK.acquire(blocking=False):
            raise RPUBackendError(
                "Qwen3_5Adapter.to_rpu(): another Qwen3.5 swizzle is in progress."
            )

        inner = None
        had_instance_forward = "forward" in vars(model)
        original_forward = vars(model).get("forward")
        try:
            from rpu_backend.runtime.hw_attrs import (
                install_hw_attr_validator,
                validate_postinstall,
                validate_preinstall,
            )
            validate_preinstall(model)

            state = _qwen3_5_text_runtime_state(model)
            if state is not None:
                _sync_adapter_text_state(self, state)
                return model
            if getattr(model, "_rpu_swizzled", False):
                raise RPUBackendError(
                    "Qwen3_5Adapter.to_rpu(): the ready marker exists but text "
                    "runtime ownership is incomplete; reload the model."
                )
            if getattr(model, "_rpu_swizzle_started", False):
                raise RPUBackendError(
                    "Qwen3_5Adapter.to_rpu(): a prior install failed after "
                    "mutation; reload the model before retrying."
                )

            _claim_live_instance(model)
            model._rpu_swizzle_started = True

            # Some Qwen3.5 checkpoints keep nested weights in bf16 despite
            # from_pretrained(dtype=fp16). Cast once, but keep the lazy vision
            # tower on CPU; only the text stack moves now. The output weight is
            # copied into the swizzled keepalive below.
            model.half()
            inner = getattr(model.model, "language_model", model.model)
            _out_emb = model.get_output_embeddings()
            # Source planar weights must be packed from untouched CPU FP16
            # tensors before any module-wide device move or swizzle. The
            # installed fused handle owns the RPU weights; only the embedding
            # table remains Python-visible to the Wall prefill path.
            if not selected_planar_source:
                inner.to("rpu")

            # ── Step A: text backbone (swizzle + create + set_weights) ──
            handle = install_qwen3_5_text_for_rpu(
                inner,
                model.config,
                max_seq_len,
                execution_config=getattr(model, "_rpu_execution", None),
                _cpu_stage_weights=bool(selected_planar_source),
            )
            if selected_planar_source:
                inner.embed_tokens.to("rpu")
            self._handle = handle
            # Mirror the per-model GraphCache for adapter-level diagnostics.
            self._graph_cache = inner._rpu_qwen3_5.graph_cache

            # ── Step B: lm_head (ForConditionalGeneration concern) ──
            # The exact Wall flow runtime consumes only the populated physical
            # prefix cache; it neither samples nor compares language logits.
            # Its checkpoint-specific vocab width (256277) is not a legal RPU
            # col-swizzle N.  That private runtime therefore marks its model as
            # cache-only and deliberately owns the no-lm-head exception instead
            # of padding vocabulary semantics or pretending adjacent CausalLM
            # profiles are supported.
            embed = inner.embed_tokens

            # lm_head on RPU via rpu_linear (aten::linear), exactly like Qwen3 — NOT
            # a CPU fallback. tie_word_embeddings=True → lm_head weight is the tied
            # embedding matrix. embed_tokens is an nn.Embedding so it is NOT swizzled
            # by convert_linear_weights_inplace; the RPU GEMM kernel expects a
            # col-partition swizzled weight (get_linear_partition(hidden,vocab)=1).
            # Feeding the raw weight to rpu_linear would use the wrong layout.
            # Swizzle once here so both prefill and non-fused decode run on-device.
            # get_output_embeddings() returns the tied embedding when tie_word_embeddings
            # (0.8B/2B/4B) and the SEPARATE lm_head weight when NOT tied (9B). Using
            # embed.weight directly is wrong for untied models (garbage logits).
            if cache_only:
                # The readiness predicate owns this exact exception directly;
                # do not overload the tensor keepalive field with a sentinel.
                if hasattr(torch.ops.rpu, "qwen3_5_set_wall_cache_only"):
                    torch.ops.rpu.qwen3_5_set_wall_cache_only(handle, True)
            else:
                _lm_head_w = (
                    _out_emb.weight if _out_emb is not None else embed.weight
                )
                model._lm_head_w_rpu_keepalive = transform_linear_weight(
                    _lm_head_w.detach().to("cpu").to(torch.float16).contiguous(),
                    1,
                ).to("rpu")

            # ── Step C: vision tower — LAZY (installed on first image forward) ──
            # Not installed here on purpose: a Qwen3.5 checkpoint is used for BOTH
            # text-only chat and vision, so eagerly swizzling the 297-tensor vision
            # tower would burden every text-only run and require the vision C++ ops
            # in the .so even when no image is ever passed. `fuse_visual_embeds`
            # (vision.py) installs it idempotently the first time pixel_values arrive,
            # leaving the text-only installation path unchanged.

            # ── Step D: replace top-level forward ──
            model.forward = types.MethodType(_rpu_qwen3_5_forward, model)
            validate_postinstall(model)
            install_hw_attr_validator(model)
            self._rpu_is_ready = True
            model._rpu_swizzled = True
            return model
        except BaseException:
            _cleanup_failed_text_install(
                self, model, inner, had_instance_forward, original_forward)
            raise
        finally:
            _SWIZZLE_LOCK.release()


def _rpu_qwen3_5_forward(self, input_ids=None, inputs_embeds=None,
                         past_key_values=None, attention_mask=None,
                         position_ids=None, pixel_values=None,
                         pixel_values_videos=None, image_grid_thw=None,
                         video_grid_thw=None, mm_token_type_ids=None,
                         logits_to_keep=0, labels=None, use_cache=None,
                         output_attentions=None, output_hidden_states=None,
                         return_dict=None, cache_position=None, **kw):
    """Top forward for Qwen3_5ForConditionalGeneration (fusion-shaped).

    embed → optional vision fuse (direct merger DMA + 3D M-RoPE) → text
    decoder (RPU) → lm_head. Fragmented image-token layouts fall back to a
    host scatter; text-only skips the vision branch entirely.
    """
    from rpu_backend.runtime.hw_attrs import mark_first_forward_done
    mark_first_forward_done(self)

    if (input_ids is None) == (inputs_embeds is None):
        raise ValueError(
            "Qwen3.5 RPU forward requires exactly one of input_ids or "
            "inputs_embeds.")
    if not isinstance(past_key_values, Qwen3_5Cache):
        raise TypeError(
            "Qwen3.5 RPU forward requires Qwen3_5Cache.from_config(...); "
            "past_key_values=None and generic HF caches are not supported.")
    if labels is not None:
        raise NotImplementedError(
            "Qwen3.5 RPU inference does not support labels/loss computation.")
    if use_cache is False:
        raise NotImplementedError(
            "Qwen3.5 RPU inference requires use_cache=True.")
    if return_dict is False:
        raise NotImplementedError(
            "Qwen3.5 RPU inference requires return_dict=True.")
    if output_attentions:
        raise NotImplementedError(
            "Qwen3.5 RPU inference does not support output_attentions=True.")
    if output_hidden_states:
        raise NotImplementedError(
            "Qwen3.5 RPU inference does not support output_hidden_states=True; "
            "the fused output buffer is reused across forwards.")
    if pixel_values_videos is not None or video_grid_thw is not None:
        raise NotImplementedError(
            "Qwen3.5 RPU inference does not support video inputs.")
    if kw:
        raise TypeError(
            "Qwen3.5 RPU forward received unsupported keyword argument(s): "
            + ", ".join(sorted(kw)))
    if not isinstance(logits_to_keep, int) or logits_to_keep < 0:
        raise NotImplementedError(
            "Qwen3.5 RPU forward supports only a non-negative integer "
            "logits_to_keep.")
    cache_only = _is_admitted_wall_cache_only(self)
    if cache_only and logits_to_keep != 1:
        raise NotImplementedError(
            "Qwen3.5 cache-only forward requires logits_to_keep=1"
        )

    cache = past_key_values
    if pixel_values is not None:
        if input_ids is None:
            raise ValueError(
                "Qwen3.5 image inference requires input_ids to locate image tokens.")
        if image_grid_thw is None or mm_token_type_ids is None:
            raise ValueError(
                "Qwen3.5 image inference requires image_grid_thw and "
                "mm_token_type_ids.")
        if int(cache.position) != 0:
            raise NotImplementedError(
                "Qwen3.5 image inputs are supported only at prefill position 0.")

    # The fused text path implements causal, unpadded attention. Accepting a
    # padding mask and then dropping it would silently change model semantics.
    if attention_mask is not None:
        mask_cpu = attention_mask.detach().to("cpu")
        if not bool(mask_cpu.bool().all().item()):
            raise NotImplementedError(
                "Qwen3.5 RPU forward does not support padding/zero entries in "
                "attention_mask.")
        attention_mask = None

    inner = getattr(self.model, "language_model", self.model)  # Qwen3_5TextModel

    # 1. Stage IDs outside capture; source packed Vision owns the gather.
    caller_embeds = inputs_embeds is not None
    valid_input_len = None
    vision_embedding = None
    if caller_embeds:
        hidden = inputs_embeds.to(device="rpu", dtype=torch.float16).contiguous()
    else:
        if cache_only:
            # This scope covers ID admission/upload. Source packed Vision
            # defers its gather and output DMA until its own capture scope.
            with torch.profiler.record_function("wall_qwen35_embedding"):
                from rpu_backend import _cpp_ext
                defer_embedding = (pixel_values is not None and
                    getattr(getattr(self.model, "visual", None),
                            "_wall_qwen35_packed_vision", False) and
                    getattr(_cpp_ext, "_source_vision_enabled", lambda: False)())
                wall_embedding = (
                    _wall_qwen35_padded_embedding(inner, input_ids, defer_to_vision=True)
                    if defer_embedding else _wall_qwen35_padded_embedding(inner, input_ids))
                if wall_embedding is not None and defer_embedding:
                    st = inner._rpu_qwen3_5
                    vision_embedding = (st.wall_embedding_vocab,
                        st.wall_embedding_ids.narrow(0, 0, wall_embedding[0].shape[1]))
        else:
            wall_embedding = None
        if wall_embedding is None:
            ids_rpu = (input_ids if input_ids.device.type == "rpu"
                       else input_ids.to("rpu"))
            hidden = inner.embed_tokens(ids_rpu).to(dtype=torch.float16).contiguous()
        else:
            hidden, valid_input_len = wall_embedding

    if cache_position is not None:
        actual = cache_position.detach().to("cpu").reshape(-1).long()
        logical_input_len = (
            int(valid_input_len)
            if valid_input_len is not None
            else int(hidden.shape[1])
        )
        expected = torch.arange(
            int(cache.position), int(cache.position) + logical_input_len)
        if not torch.equal(actual, expected):
            raise ValueError(
                f"Qwen3.5 cache_position={actual.tolist()} does not match "
                f"cache position {int(cache.position)} and input length "
                f"{logical_input_len}.")

    # A new text-only conversation must not inherit the decode offset installed
    # by an earlier image prefill on the same C++ model. Decode-after-image keeps
    # it because its cache position is non-zero; reset()+refeed starts at zero.
    if pixel_values is None and cache is not None and int(cache.position) == 0:
        st = getattr(inner, "_rpu_qwen3_5", None)
        if st is not None:
            torch.ops.rpu.qwen3_5_set_mrope_position_delta(st.handle, 0)

    # 2. vision fusion; text-only skips it entirely.
    #    默认路径由 in-graph merger 直接 DMA 到 final hidden DDR；非连续
    #    image-token layout 才回退 host scatter。M-RoPE 位置计算也在本段。
    if pixel_values is not None:
        hidden, position_ids = fuse_visual_embeds(
            self, hidden, input_ids, pixel_values, image_grid_thw,
            attention_mask=attention_mask,
            position_ids=position_ids,
            mm_token_type_ids=mm_token_type_ids,
            past_key_values=cache, embedding=vision_embedding)

    # 3. text decoder (RPU): returns [B, real_len, hidden]. Cache-only reads
    # only its shape, so it skips the device snapshot of the stable buffer.
    out = run_qwen3_5_text(
        inner, hidden, cache, attention_mask=attention_mask,
        position_ids=position_ids, valid_input_len=valid_input_len,
        snapshot=not cache_only)

    # 4. lm_head runs on RPU with the swizzled weight. The exact Wall flow
    # cache-only exception returns an explicit empty-logit sentinel after the
    # cache side effect; callers cannot mistake it for language-model output.
    if cache_only:
        logits = torch.empty(
            (int(out.shape[0]), 1, 0), dtype=torch.float32, device="cpu"
        )
    else:
        if isinstance(logits_to_keep, int) and logits_to_keep > 0:
            head_in = out[:, -logits_to_keep:, :].contiguous()
        else:
            head_in = out
        logits = F.linear(
            head_in, self._lm_head_w_rpu_keepalive
        ).to("cpu").to(torch.float32)
    return Qwen3_5CausalLMOutputWithPast(
        loss=None,
        logits=logits,
        past_key_values=cache,
        hidden_states=None,
        attentions=None,
        rope_deltas=getattr(self.model, "rope_deltas", None),
    )


register_adapter("Qwen3_5ForConditionalGeneration", Qwen3_5Adapter)
