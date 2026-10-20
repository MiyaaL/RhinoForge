# API reference

[简体中文](api_reference.zh.md) | English

The distribution is named `rhinoforge`; its Python package remains
`rpu_backend`. Importing the package registers PyTorch's `PrivateUse1` device as
`rpu` and creates the `torch.rpu` namespace.

Support is profile-specific. An importable class, adapter, registry alias, or
native schema does not by itself make a model supported. Check
[Model support](model_support.md) before selecting an entry point.

## Top-level package

`rpu_backend.__all__` contains exactly four names:

| Name | Contract |
|---|---|
| `__version__` | Installed RhinoForge distribution version |
| `RPUCache` | FP16 KV cache for fused causal attention |
| `RPUModelForCausalLM` | Loader for registered decoder-only CausalLM profiles |
| `reset_graph_cache()` | Clear the process graph cache; a no-op without the native backend |

The API compatibility level is available as `rpu_backend.api.API_VERSION` and
currently reports `5.0.0`; it is independent of the distribution version.

## Causal language models

```python
import torch

from rpu_backend import RPUCache, RPUModelForCausalLM

model = RPUModelForCausalLM.from_pretrained(
    checkpoint,
    dtype=torch.float16,
    device="rpu",              # omit to load on CPU, then call model.to("rpu")
    rpu_execution={
        "prefill": {
            "chunk_size": "auto",
            "padding_rows": "auto",
            "padding_budget": 64,
        }
    },
)
cache = RPUCache.from_model(
    model,
    input_ids=input_ids,
    max_new_tokens=32,
)
```

### `RPUModelForCausalLM.from_pretrained`

```python
RPUModelForCausalLM.from_pretrained(
    hf_repo_or_path,
    *,
    dtype=torch.float16,
    device=None,
    rpu_execution=None,
    **hf_kwargs,
)
```

The loader reads the Hugging Face configuration before the full weight load,
selects an adapter by `config.architectures[0]`, and rejects unsupported
profiles early. It currently admits the built-in Qwen3 and Llama CausalLM
architectures. Only `torch.float16` is accepted by this entry point; a
quantized checkpoint carries its own checked metadata.

`rpu_execution` is a read-only per-handle mapping. The CausalLM entry accepts a
`prefill` stage with:

- `chunk_size`: `"auto"` or a positive multiple of 16;
- `padding_rows`: `"auto"` or a non-negative exact row count; and
- `padding_budget`: a non-negative integer, mutually exclusive with an exact
  `padding_rows` value.

The adapter may narrow these values to the exact profile envelope. Execution
settings are cold: create a new model to change them after RPU installation.

The generic CausalLM and image-text loaders, and `Pi05Policy.from_pretrained`,
support only built-in model code. `trust_remote_code` must be exactly `False`;
custom Hugging Face model code is rejected before configuration or weight
loading.

### `RPUCache`

Prefer `RPUCache.from_model` over the low-level constructor:

```python
RPUCache.from_model(
    model,
    *,
    input_ids=None,
    max_new_tokens=...,
    max_seq_len=None,
    batch_size=1,
    device="rpu",
)
```

Pass exactly one sizing form:

- `input_ids` plus `max_new_tokens`; or
- an explicit positive `max_seq_len`.

The cache exposes `reset()`, `reset_to_position(pos)`, `get_seq_length()`,
`get_max_length()`, `get_cache(layer_idx)`, and `to_dynamic_cache(device="cpu")`.
Batch sizes above one are limited to the explicitly admitted Qwen3 path and
require equal real-token lengths across rows.

`rpu_backend.api.Qwen3_5Cache.from_config(text_config, max_seq_len, ...)` adds
the recurrent and convolution state used by Qwen3.5 text. It may reset fully to
position zero but cannot reconstruct a non-zero recurrent state by rewinding.

## Image-text models

`rpu_backend.api.RPUModelForConditionalGeneration` is the Hugging Face-style
loader for the built-in Qwen3-VL conditional-generation path:

```python
from rpu_backend.api import RPUModelForConditionalGeneration

model = RPUModelForConditionalGeneration.from_pretrained(
    checkpoint,
    dtype=torch.float16,
    device="rpu",
    rpu_execution={
        "prefill": {"chunk_size": "auto"},
        "vision": {"chunk_size": "auto"},
    },
)
```

It has the same CPU-first loading and fail-fast profile behavior as the
CausalLM loader. The `vision` stage accepts `chunk_size`; the `prefill` stage
accepts the fields described above. Video and profiles outside
[Model support](model_support.md) are not implied by this class.

Qwen3.5 text/vision and Gemma4 use their documented model-specific adapters;
their source presence does not widen the public support envelope.

## Policy APIs

The following classes are exported from `rpu_backend.api`:

| Class | Primary construction and inference methods |
|---|---|
| `Pi05Policy` | `from_pretrained(...)` or `from_lerobot_policy(...)`; `to("rpu")`; `prepare_graphs(...)`; `predict_action_chunk(...)`; `select_action(...)` |
| `RhinoVLAPolicy` | `from_runtime(...)`, `from_factory(...)`, or `from_pretrained(..., runtime_factory=...)`; `prepare_graphs(...)`; `predict(...)`; `predict_action_chunk(...)` |
| `WallOssPolicy` | `from_checkpoint(...)` or `from_pretrained(...)`; `to("rpu")`; `prepare_graphs(...)`; `infer(...)`; `predict_action_chunk(...)` |
| `WallQwen35Policy` | `from_checkpoint(...)`; `to("rpu")`; `predict_action_chunk(...)` / `infer(...)`; `close()` |
| `Lingbot2Policy` | `from_checkpoint(...)`; `to("rpu")`; `prepare_graphs(...)`; `infer(...)`; `predict_action_chunk(...)`; `close()` |
| `HyEmbodiedPolicy` | `from_checkpoint(...)`; `to("rpu")`; `infer(...)`; `predict_action_chunk(...)`; `close()` |

`WallOssActionOutput`, `WallQwen35ActionOutput`, `Lingbot2ActionOutput`, and
`HyEmbodiedActionOutput` are the corresponding structured return types. A
physical-unit action field only means that the configured normalization was
applied; it is not a robot-safety or coordinate-frame certification.

`WallQwen35Policy` is a Source-only controlled-evaluation API. The two
historical exact checkpoint profiles retain their FP16 batch-1 envelope with
exactly the three canonical cameras, an initial multimodal prefix no longer
than 384 tokens, Dataset-V2 single-stage BICUBIC image preprocessing, robot ID
`10070`, normalizer `x2_normal`, state/action masks `[1]*20+[0]*6`, an action
shape of `[1,H,26]`, and 10 Euler steps. `policy.checkpoint_profile` reads the
effective checkpoint configuration; `policy.action_horizon` exposes `H`.
`qwen35_2B_0_200000` uses H32, 256 state bins and a shared `[26]` action
normalizer. `2606mid-v0929-all-direction/1_76693` uses H16, 512 state bins and
a `[16,26]` normalizer. Both select effective 224-pixel camera targets; actual
resized shapes retain aspect ratio. Configuration reading does not replace
exact weight and asset admission. H16 requires `WALL_QWEN35_OPT=1` and a
matching source SDK with `RPU_OPS_HAS_ACTION_ROWS` and
`RPU_OPS_HAS_ACTION_NORMALIZATION_SCALE`; native Action dispatch
executes 16 rows without padding computation to 32. Other horizons are rejected.
The separately admitted CES v1010 `1_30000` checkpoint has weight SHA-256
`db2997acfee5ac867c6b398c52b72dd5d68bf56fb8be3db022458d932f7f60b3`.
Its controlled diagnostic profile retains saved scheduler steps `10` while
defaulting the cold serving step count to `8`. CPU preprocessing runs
Dataset-V2 PIL BICUBIC followed by the checkpoint-owned HF processor resize;
the exact canonical grids are `[[1,14,22],[1,14,20],[1,14,20]]` (868 patches).
Every other grid set rejects before device execution. Its initial prefix is
bounded by 512 tokens, with physical buckets `64..512`; action horizon is 16.
An isolated native build against the matching source SDK ABI 11 is required
before full weight loading. Use `RPU_SOURCE_OPS=1`,
`RPU_QWEN35_LANG_FUSION=1` and an explicit `RPU_QWEN35_VISION_FUSION=0|1`
before import. The earlier fused-Vision 868-row parity failure came from the
SDK v3 `flash_attention_varlen` miscompile; with the fixed SDK both Vision arms
produce byte-identical actions on the recorded 170-request replay. Vision uses
a temporary residual stream with owned DDR handoffs between STEP0, the encoder
and merger to fit the co-resident SPM budget.
These source and CPU gates do not establish RPU numerical, Graph-lifecycle,
maximum-envelope or task-quality admission; those remain pending for CES.
H16 stores the FP16 Action residual at 1/256 of its logical magnitude; H32
retains 1/4. This internal layout choice prevents residual overflow with the
new checkpoint. Input projection, residual gates and normalization compensate
for the scale, including the RMSNorm epsilon; returned action units do not
change. This is a backend layout property, not a checkpoint configuration key.
The controlled runtime maps base-text
prefill into fixed 64-row execution buckets from 64 through 384. Native planning
requires a whole bucket for optimized Wall: 320 and 384 rows use the same
single-outer-chunk path in one Graph. A smaller plan is rejected before the
valid-length update or Graph capture when co-resident SPM is insufficient.
Bucket plans are revalidated against available SPM before Graph selection. A retained
Prefill signature also distinguishes the native final-chunk topology classes
(one row, 2--31 rows, or at least 32 rows); valid prefix length and M-RoPE
values remain per-call mutable state within a class. Native pad-zeroing emits a
stable fill-node envelope even for an exact bucket boundary. With optimization
enabled, Action also uses 64-row prefix buckets (`64..384`): KV insertion is at
the bucket boundary, an additive mask hides the gap after the real prefix,
and logical RoPE positions remain unchanged. Six retained entries share a fixed
SPM layout. Model-owned per-bucket mask DDR slots are refreshed outside capture;
in the source-linked optimized arm, physical prefix KV refresh is the retained
Action Graph's first node and re-emits mutable addresses on every replay. This
keeps same-bucket content changes and A/B/A address migration ordered with the
Action consumer. The reference fallback retains its existing external copies.
The fallback retains exact-prefix, per-step Action execution. Padding can change
FP16 attention rounding; this is not a bitwise-equivalence claim.
These optimizations are internal to the Wall
profile and do not broaden the generic Qwen3.5 execution API.
Image resize, normalization and patch packing remain on CPU in both source
and reference Wall runs. Packed source Vision owns bucketed embedding and
supports fast replay. Pixel contents, token IDs and output addresses are
refreshed per request; geometry and token-layout caches are content-sensitive.
The separate RPU preprocessing prototype is quarantined after numerical
corruption and a device hang; it is not enabled by source selection or by the
policy API.
See [the source integration boundary](vision_source_integration.md#wall-host-and-graph-boundary).
The single cold environment switch `WALL_QWEN35_OPT` is sampled by
`from_checkpoint()`: unset/`1` enables Vision1 + Prefill1 + Action1;
`0` restores per-image Vision and per-step Action for H32 (3+3+10 on the recorded
open-loop episode); H16 rejects this setting. There is no separate
`action_execution` argument.
The open-loop runner sets `RPU_SOURCE_OPS=1` before backend import by
default, selecting the bounded Vision, Language Prefill and Action source
paths. `RPU_SOURCE_OPS=0` selects reference paths for H32. A direct import with the
variable absent leaves source kernels off; caller selection remains authoritative.
Both modes use half I/O weights, half GEMM outputs with ACC32, and half positive
Euler updates. Time/Ada stays a one-time CPU FP32 precompute uploaded in FP16;
normalization and public outputs remain CPU FP32. The historical FP32 host
profile is no longer selectable. This is an intentional precision downgrade,
not a numerical/task-quality certification.
`from_checkpoint(..., num_flow_steps=N)` binds an N-step controlled
execution override for any integer N in 1..10; ten remains available explicitly.
The read-only `policy.num_flow_steps` reports the bound count, which cannot
change on an installed policy. Omitting it retains ten for the historical
profiles and selects eight for exact CES v1010. Saved checkpoint scheduler files
remain unchanged. FP32 linspace times and differences generate the schedule;
native Euler still stores each update in FP16. Ordinary and RTC modulation use
the same selected count, included in Graph identity. Any non-default step count
requires native `wall_action_steps_abi=1` before weight loading. Board
numerical and lifecycle gates remain pending for counts other than eight and
ten.
`from_checkpoint(..., action_precision="mxint8")` (default: environment
`RPU_WALL_QWEN35_ACTION_PRECISION`, else `"fp16"`) runs the CES v1010 H16
Action GEMMs as OCP MXINT8 W8A16 (INT8 elements, E8M0 scale per 32 K) inside
the fused Action programs: q/k/v/gate, o, gate/up and down read MXINT8 weights,
while norms, attention, the residual stream, the SPM-resident activations and
Action I/O stay FP16 — no activation quantization. `to('rpu')` loads the
FP16 weights to DDR as usual and then quantizes them on the device
(`qwen3_5_quantize_action_mxint8_weights`); no quantized weights are stored.
It requires the native `_source_action_mxint8_available()` programs with Action
fusion enabled, checked before weight transformation;
`RPU_WALL_QWEN35_ACTION_MXINT8_VERIFY=1` also checks the device bytes against
the CPU reference. Precision is cold for the installed policy and is reported
per request as `extra["action_precision"]`. MXINT8 is a candidate profile:
device numerics, Graph lifecycle and task quality are pending board validation.
The profile owns the six cold Graph/SDK budgets: enabled 32768/8/64 MiB with SDK
65536/16/128 MiB, disabled 8192/4/32 with SDK 65536/8/64. Individual overrides
are replaced; recreate the policy in a fresh process to switch. A matching
Python/native build is required. Optimized Vision/Prefill and both Action arms
require one physical segment per Graph invocation, failing rather than silently
splitting.

For the source-only WRC server, `from_checkpoint(..., rtc_enabled=True)`
additionally admits **training-time hard-prefix RTC** in the optimized arm.
`predict_action_chunk(..., rtc_prefix_actions=prefix, inference_delay=d)` takes
finite CPU physical relative actions `[N,26]` or `[1,N,26]`, with `d <= N <= H`
and integer `d` in `0..8`. A positive delay requires a prefix and cold RTC
admission. The API rejects larger delays; the x2robot server explicitly clamps
the requested delay and reports the effective value. Normalization is
unclamped. Native sampling pins the prefix at every step, uses exact clean
time `tau=1` for those tokens at all adaptive norm/gate sites, zeros their
velocity, and masks prefix queries from suffix action keys. Logical RoPE uses
the checkpoint gap (H32: zero; H16: ten) on every free action token: positive
delay leaves the pinned rows unchanged, while delay zero offsets the entire
action postfix. This checkpoint-owned gap also applies to ordinary requests
with RTC disabled. Public physical prefix rows preserve the supplied FP32 values;
`actions_norm` records the actual FP16 loop output before that boundary copy.
Delay zero selects the ordinary loop and signature with those checkpoint
positions. RTC admission retains up
to 54 lazy Action entries (six buckets times delays 0..8), includes positive
delay in the Graph signature, and refreshes prefix data through mutable DMA.
The cold control `RPU_QWEN35_WALL_PREREDUCE_RESIDUAL_GATE=0` is required.
H16 keeps the fused Action programs when the native extension reports
`_source_action_fusion_rtc_available()`: the M16 fused down program reads the
clean modulation for the first `delay` rows, and its outputs are bit-identical
to the unfused RTC chain. Other horizons require cold
`RPU_QWEN35_ACTION_FUSION=0`, which also selects the unfused implementation
for D0 requests in that process; compare numerical parity against the same
cold controls. A native extension
with `wall_action_rtc_abi=1` is mandatory and checked before weight loading.
The RTC launcher sets SDK budgets 131072 entries / 32 MiB KD / 256 MiB
instructions **before Python starts**. The single-segment path admits half
those capacities (65536 / 16 / 128), independently of the unchanged soft
Graph segmentation settings. These are conservative budgets, not measured
maximum-envelope admission results.
This source implementation has board-free tests; RTC numerical parity,
maximum-envelope SPM admission, Graph replay stability, and robot-task quality
remain pending board validation. The WRC wire adapter binds the admitted
checkpoint's horizon and advertises H16/17 response rows or H32/33 response
rows, including the observation anchor. See [WRC serving](wall_qwen35_server.md).

Wall packs its three single-frame images into one retained Vision Graph call;
each even patch grid is bounded by 14x14 (588 total patches maximum). Dense
operations share the packed rows, while each layer still calls the existing
attention kernel three times with isolated real-length image spans. Encoder
residual reductions retain per-image ring geometry inside that same Graph to
preserve the per-image reference's accumulation boundaries. Rebuild
the native extension when updating this adapter. This source implementation
does not change the numeric-blocked status or certify a speedup.
`predict_action_chunk(..., initial_noise=...)` accepts a finite CPU FP32-
convertible tensor with shape `[H,26]` or `[1,H,26]` for exact cross-device
flow-input parity. It is mutually exclusive with `noise_seed`; omitting both
preserves the deterministic seed-0 behavior.
`from_checkpoint(..., allow_numeric_blocked_vision=True)` is the required
explicit opt-in before `.to("rpu")`, because its Qwen3.5 vision path remains
numeric-blocked. `WallQwen35ActionOutput.actions` is a fresh contiguous CPU
FP32 tensor in physical units with shape `[1,H,26]`. The same
`run_wall_qwen35_openloop.sh --checkpoint PATH` entry point derives segment
length, noise shape and default Euler steps from that profile. Effective
checkpoint text settings also supply the system embodiment display and
frequency; the H16 display is `X2 EX001 Desktop`, while the H32 display remains
`X2 ex001_desktop`. The runtime owns the cold
multi-handle setting `RPU_FUSED_COEXIST_KEEP_PERSISTENT_GEN=1`; an explicitly
false value is rejected before weight loading and execution must start in a
fresh process. On-board numerical parity, independent Graph-lifecycle, and
thresholded task validation remain pending.

`RhinoVLAPolicy` deliberately delegates checkpoint composition and preprocessing
to an explicit model-repository runtime factory. The runtime must expose the
execution capabilities and effective `rpu_execution` configuration it
consumed; the facade rejects a silent mismatch.

A string `runtime_factory="module:callable"` imports and executes Python code
from that module. Treat it as a trusted extension point: use only an installed,
reviewed model integration and do not copy the value from an untrusted TOML or
request. Passing an already imported callable has the same trust requirement.

`HyEmbodiedPolicy.from_checkpoint` does not read `norm_stats.pkl` by default.
Physical-action decoding requires `norm_stats_path`, the explicit
`trust_norm_stats_pickle=True` opt-in, and `norm_stats_sha256` for the exact
file bytes. The hash is checked before those same bytes are deserialized.

Several policy profiles are Experimental, Component-only, or Source-only. Use
the exact constructor, input schema, and precision in the release profile; do
not infer neighboring configurations from method availability.

## Error hierarchy

All user-facing errors are available from `rpu_backend.api`:

```text
RPUBackendError
├── RPUConfigError
├── UnsupportedModelError
├── RPUUnsupportedDtypeError
├── RPUSingleHandleError
├── SPMExhaustionError
└── WeightShapeMismatchError
```

Catch `RPUBackendError` for backend-level failures, or a subclass when the
caller has a specific recovery action. Standard `TypeError` and `ValueError`
remain in use for malformed Python arguments.

## Graph API

The public graph namespace is `rpu_backend.graph`:

```python
from rpu_backend.graph import GraphCache, GraphSignature

cache = GraphCache(max_entries=4)
sig = GraphSignature(
    op_id="my_model_forward",
    shapes=(seq_len, hidden_size),
    dyn_dims=(num_layers,),
    dtypes=(torch.float16,),
)

with cache.capture(sig):
    output = torch.ops.rpu.my_model_forward(...)
```

`GraphCache` provides `capture`, `begin_warmup`, `freeze`, `is_frozen`,
`lookup`, `evict`, `clear`, `size`, `max_entries`, `snapshot`, and
`cache_invariant_ok`. A frozen cache is lookup-only and rejects an online
BUILD. Most applications should let the model adapter own its graph cache;
manual graph construction is primarily a porting interface.
`GraphCache(..., require_single_segment=True)` is an immutable opt-in requiring
one physical segment covering all recorded nodes. It uses half the SDK entry,
command and instruction capacities (capped at 65536 / 32 MiB / 256 MiB), instead
of global soft budgets, without affecting other caches. Empty captures, partial
sync/downgrades, nested execution, host-node boundaries and resource-driven
splits are rejected before submission. It does not remove SDK hard limits.

User-level diagnostics remain public. On a `GraphCache` instance,
`debug_bucket_counts()`, `debug_branch_counts()`, `dump_signature_tree()`, and
`explain_miss(signature)` report cache organization, signature state, and miss
reasons. `Graph.debug_stats()` returns an aggregate mapping of execution
counters for the most recent graph submission. These methods are useful for
lifecycle diagnosis, but their output is not numerical or support evidence.
`Graph.dump_replay_plan()` returns a pointer-free linear node/segment summary;
`Graph.dump_tree()` presents the same execution structure grouped by segment.
Neither includes launch argument words, device instructions, or raw addresses.
Each segment summary also reports `entries`, `command_bytes`, and
`instruction_bytes` from the public launch-footprint query. These are reserved
batch resources, not tensor traffic or device execution time.
The low-level native module exposes `graph_segment_budget_abi=1` so controlled
runners can reject older extensions that would ignore the budget controls.

`Graph` is the lower-level capture object and `get_default_graph_cache()`
returns a thread-local cache. New adapters should normally use a dedicated
per-model `GraphCache` so ownership and teardown are explicit.

`deferred_completion()` is a context manager (prototype, pending board
validation) under which an eligible retained-Graph REPLAY ended in the calling
thread returns after enqueue: one segment, no host data node after it, no
hardware trace. The launch SDK forbids concurrent submission, so every later
submission, RPU-to-CPU or RPU-to-RPU host copy, zero-copy view and teardown
waits for the in-flight batch, and device frees are deferred until it completes.
Host writes into RPU memory do not wait: inside the scope, write only buffers
the in-flight Graph does not access. `wait_inflight()` completes the batch and
`inflight_stats()` returns `deferred_batches`, `completed_waits`,
`deferred_frees` and `wait_ns` counters.

## Adapter registry and plugins

The registry lives in `rpu_backend.runtime.registry`:

```python
from rpu_backend.runtime.registry import (
    get_adapter,
    list_adapters,
    register_adapter,
)
```

Built-in architecture bindings are declared in
`rpu_backend.adapters._manifest.BUILTIN_ADAPTERS`. The current manifest binds:

- `Qwen3ForCausalLM`;
- `LlamaForCausalLM`;
- `DINOv3ViTModel`;
- `Gemma4ForConditionalGeneration`;
- `Qwen3_5ForConditionalGeneration`; and
- `Qwen3VLForConditionalGeneration`.

An external distribution may declare an entry point in the
`rpu_backend.plugins` group. The loaded callable receives a small namespace
whose `register_adapter(architecture, adapter_class)` method adds bindings:

```toml
[project.entry-points."rpu_backend.plugins"]
my_adapter = "my_package.rpu_plugin:register"
```

```python
def register(api):
    api.register_adapter("MyModelForCausalLM", MyModelAdapter)
```

Plugins are loaded lazily after an unknown-architecture lookup, or explicitly
with `discover_plugins()`. They cannot override a built-in architecture or a
previously registered plugin binding. Loading an entry point executes code from
the installed plugin distribution; install and enable only plugins you trust.

The registry is process-wide and has no public unregister operation. Once a
built-in or plugin architecture is bound, keep that binding for the process
lifetime; start a fresh process after changing the installed plugin set.

## Model-path registry

`rpu_backend.model_registry` provides local path resolution:

```python
from rpu_backend.model_registry import MODELS, cache_root, model_path

path = model_path("qwen3-0.6b")
```

`cache_root()` uses `RPU_MODEL_CACHE` when set and otherwise resolves to
`~/.cache/rhinoforge/models`. `model_path(name)` appends the checked-in relative
path and raises `KeyError` for an unknown alias. An alias is only a path mapping;
it is not a support or asset-availability claim.

## Weight-layout API for adapter authors

The canonical helpers are in `rpu_backend.runtime.weights`:

- `get_linear_partition(in_features, out_features, dwidth=2, num_cores=8)`;
- `swizzle_linear(weight, partition, num_cores=8)`; and
- `swizzle_model_inplace(model, ..., skip_names=...)`.

Swizzling changes parameter storage in place and must run exactly once. A
specialized linear owned by a fused subsystem belongs in `skip_names` and must
be transformed by that subsystem's one authoritative conversion path.

## `torch.rpu` device controls

The commonly useful device-level functions include:

- `is_available()`, `device_count()`, and `current_device()`;
- `set_caching_allocator(bool)`, `empty_cache()`, and `memory_stats()`;
- `set_ddr_flush(bool)` and `set_ddr_flush_force(bool)`;
- `set_debug_level(0..5)` and `get_debug_level()`;
- `set_cross_layer_batch_prefill(bool)` and
  `set_cross_layer_batch_size(int)`; and
- `shutdown()`.

Developer diagnostics are also available through `torch.rpu`:

- `set_debug`, `get_debug`, `set_profile`, `get_profile`, and
  `reset_profile_accumulators`;
- `set_debug_export`, `get_debug_export`, `list_debug_tensors`,
  `get_debug_tensor`, and `clear_debug_tensors`;
- `set_spm_debug`, `get_spm_debug`, and `spm_alloc_dump`.
- `set_hw_perf_trace(enabled, output_dir, max_dumps)`,
  `get_hw_perf_trace()`, and the
  `hw_perf_trace(output_dir, max_dumps=32)` context manager for r4 hardware
  kernel/DMA Chrome traces.

Debug tensor exports may contain model inputs or intermediate activations.
Store diagnostics as sensitive application artifacts and do not attach them to
public issue reports. These APIs do not expose raw Graph register, resource, or
plan payloads.

Hardware trace configuration is process-global and may change only between
forwards. Each change invalidates every registered Graph because Rhino Launch
bakes instrumentation into `build_batch()`. Enable it before the first forward,
preferably in a fresh process. `get_hw_perf_trace()` returns `enabled`,
`output_dir`, `max_dumps`, and `dump_count`. Files are timestamped
`rpu_hwperf_*_<graph>_{build,replay,oneshot}_segN.json`; analyze all segments for a
Graph, and use replay files for steady-state structure. r4 Release traces retain
kernel/DMA timing and scheduling metadata but intentionally omit readable
kernel names, operation types, and raw addresses. They are sensitive
application diagnostics, not full cache/stall/utilization PMU profiles.
The filename timestamp is the collection session start in the process's local
timezone (`TZ` or the system timezone), shared by all files in that session;
the dump index orders individual files. Earlier builds used UTC. This naming
change does not shift timestamps or durations inside the trace JSON. Rebuild
and reinstall the native extension for the change to take effect; existing
files are not renamed.

CPU/RPU boundary flushing is enabled by default and should not be disabled in
normal inference. Chunk size is a per-handle `rpu_execution` setting, not a
process-global `torch.rpu` setter. Internal `torch.ops.rpu.*` schemas are host
wrapper interfaces used by adapters; unless a function is documented here or
in a model example, treat it as an implementation detail.
