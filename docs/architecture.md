# Architecture

[简体中文](architecture.zh.md) | English

RhinoForge is a PyTorch `PrivateUse1` backend for inference on the Rhino
Processing Unit. Importing `rpu_backend` registers the device name `rpu`, loads
the native extension when the board device is accessible, installs the
`torch.rpu` namespace, and registers model adapters lazily.

```text
Hugging Face model or policy API
              |
        Python adapter
  profile guard, weight layout,
  cache and graph orchestration
              |
       torch.ops.rpu.*
              |
 C++ operators / FusedModelBase
 SPM plan, multi-core schedule,
 graph, batch and DMA nodes
              |
       Rhino Launch 1.0.0
              |
             RPU
```

The combined operator asset is loaded through the host launch interface. The
asset is opaque to RhinoForge: the backend selects named operators and supplies
the documented host ABI parameters, but does not parse the asset format or
interpret device instructions. Kernel availability comes from the adjacent
versioned `.kernels` release manifest, which contains the asset byte size and
kernel names only.

An optional `rpu_ops` SDK supplies source implementations through a host shared
library, alongside the complete reference asset. Builds locate it with
`rpu_ops_DIR`; an installed SDK is discovered through `rpu_ops.get_prefix()`.
`RPU_SOURCE_OPS=1` selects the bounded Wall Vision, Language Prefill and Action
source paths, including Action Prefix copy; `0` uses reference kernels. The Wall open-loop
shell runner defaults to `1` and accepts only `0/1`. Optimized packed source
Vision includes embedding in its Graph; the reference arm retains its immediate
gather. `WALL_QWEN35_OPT` controls execution planning independently. Generic
imports with no source setting keep source off; named selectors and the empty
reference selector remain available to direct component diagnostics. Shape,
aliasing, address and core-count guards run before selection. The separate
`rmsnorm` selector is a diagnostic eight-core candidate:
it requires a capable SDK and rejects unsupported calls, so a stability test
cannot silently mix implementations. Source Programs have distinct cache names
and use the normal named-kernel Graph capture/replay path. The process owns one
immutable selection, so changing it requires a fresh process. Local source
artifacts and receipts remain diagnostic and non-release-eligible. See
[runtime configuration](runtime_config.md).
LayerNorm currently excludes fused skip and requires the source library's
documented finite input range. This experimental operator selection does not
extend the model support profile.

`RPU_SOURCE_OPS=vision` selects the complete source operator path for the bounded
Wall Qwen3.5 FP16 tower. It requires a compatible ABI 6 or 10 SDK, eight cores, hidden 1024,
merger output 2048, and single-frame even image grids up to 14x14. Three images
may share one packed call, up to 588 rows. Unsupported source calls fail before
launch instead of mixing reference operators into the selected Vision graph.
The adapter validates the immutable native selection before transforming
weights. It retains aligned weights/caches and expanded RoPE tables, uses
separate merger LayerNorm output storage, and submits all source programs
through the usual named-kernel Graph path. The independent GELU/LayerNorm
selectors retain their existing single-core contracts. See
[Vision source validation](vision_source_integration.md) for reproduction and
the distinction between integration, numerical quality and release support.

The source-off private Wall prefill assembly path uses
`rpu::gather_embedding_padded(vocab, ids, valid_rows, output_rows)` outside
Graph capture. It accepts only the exact FP16 `[256277,2048]` vocabulary,
CPU-validated int32 IDs and at most 384 output rows. The default path gathers
the valid rows with the release `llama_gather_embedding` program and writes
bitwise positive-zero padding in SPM; `RPU_SOURCE_OPS=embedding` instead loads
the distinct ABI 6 `gather_embedding_f16` source program, which performs both
operations. Both paths reset temporary SPM before and after the synchronous
kernel/DMA sequence. The source program and local receipts are diagnostic and
do not replace a release-owner-admitted combined operator asset.

Optimized packed source Vision instead owns the embedding launch and its
temporary SPM inside the retained Graph. IDs occupy stable bucketed storage
with a `-1` padding suffix; every request refreshes the IDs and the mutable
destination address. The adapter checks the native embedding parameters before
weight transformation. Image preprocessing remains on CPU. The separate RPU
preprocessing prototype is disabled by default after numerical and device-hang
failures; its explicit standalone diagnostic flag never installs it in Wall.

The optimized Wall Action path uses ABI 6 `copy_physical_prefix_f16` to copy the
six physical K/V prefixes and clear the 64-row bucket gap. With the one-Graph
Wall preset, this source operation is the first node of the retained Action
Graph. Every REPLAY re-emits its mutable source/destination addresses and real
prefix length before the stable model suffix is skipped, so same-address content
updates and address migration remain ordered with their consumers. The fallback
Action path keeps its existing host-orchestrated copies. Source Action Prefix
does not modify the combined `.ref`/`.kernels` asset and is not release-eligible.

`RPU_SOURCE_OPS=action` includes that prefix operation and requires ABI 10. For
the exact 24-layer, horizon-32 Wall Action profile it selects source programs
for the four transformer projection shapes, adaptive RMSNorm plus shift,
residual gates, SwiGLU, Q/K RMSNorm plus partial M-RoPE, D256 K/V insertion,
masked SDPA, attention output gates, pure TP8 reduction, and Euler update. The
framework continues to own DMA, barriers, SPM allocation, and retained Graph
lifetime. Unsupported geometry fails at the source ABI instead of mixing a
reference compute kernel into the selected Action graph. The explicit
`action_prefix` selector remains available when only prefix copy is desired.

With `RPU_QWEN35_ACTION_FUSION` unset or `1`, the same Action graph uses three
fused programs from `rpu_ops/action_fusion_abi.hpp` instead of the matching
unfused source chains, with bit-identical results. The model owns their
inputs: one packed q|k|v|gate DDR weight per layer (the unfused projection
weights are views of it), a packed q/k-norm SPM weight, contiguous q/k/v/gate
SPM planes, an X scratch buffer, and a 256-byte aligned modulation copy whose
row addresses are fixed at BUILD and refreshed outside capture when the
caller's table changes. Each fused down/o launch owns one global counter id
(3..49, fixed per unrolled occurrence) and resets its counters every launch.
Layer 0's input norm, identity gate and post-norm stay unfused.

With `RPU_QWEN35_VISION_FUSION` unset or `1`, the Vision graph uses four
programs from `rpu_ops/vision_fusion_abi.hpp`, with bit-identical results:
q/k/v + Q/K RoPE (RoPE on the rounded rows in VLM before their only store);
varlen attention reading the live `k`/`v` SPM planes, which therefore stay
allocated through attention instead of being staged into the per-image DDR
caches; fc1 + GELU; and a sequence-parallel reduce + LayerNorm. The latter
leaves only each core's own shard of the residual stream valid (`input_norm`
after attention, `residual1` after the MLP) and writes the replicated
LayerNorm output in place over the consumed partials (`oproj`) or residual
(`input_norm`, as the next layer's LN1, which is then not launched again).
The last layer keeps the replicated reduce for the merger and output, and
probes of the reduced stream are skipped while it is sharded. Every
reduce + LayerNorm launch resets its counters and uses the Vision reduce's
global counter id 50.

In source mode the per-layer norm and bias slots are allocated with
`reverse_layer_alloc` and packed once in DDR in the same order, so the Vision
preload fills each of the eight slot kinds for all layers with one DMA (the
row-partition biases carry zeros for cores 1..7 instead of per-layer fills). A
layout that is not contiguous at the packed stride falls back to per-layer
DMAs.

When the SDK provides the optional merger and TP8 embedding interfaces, the
fused Vision graph also runs merger fc1 with its erf GELU as one program
(`merger_fc1_gelu`) and, when the prefix target has a multiple of 64 rows,
gathers the token embedding on eight cores (`gather_embedding_tp8_f16`, each
core a contiguous row slice in its own SPM) followed by one eight-channel
mutable SPM->DDR scatter into the text hidden tensor. In direct source fusion
(a fusion target is given, so only the merger output is consumed) the tower
output tensor is not materialized: the last layer skips its residual-stream
copy to DDR, and callers must not read the returned tensor in that mode.
Older SDKs with the four encoder fusion interfaces retain those fusions and
use the existing separate merger/GELU and embedding gather paths. Build-time
capability probes and named-program loading guard the optional interfaces
independently from the encoder fusions.


`RPU_SOURCE_OPS=1` (or the diagnostic `lang` selector) also establishes the
process-cold Wall Qwen3.5 language set. `RPU_QWEN35_LANG_SOURCE_OPS` is an
optional, strictly parsed diagnostic narrowing; unset selects the complete
admitted set, i.e. every operator except the separate compact-QKV layout.
Empty, unknown and duplicate tokens fail closed, as do simultaneous ordinary and
compact QKV layouts or resident attention without its cache producer. The
native module exposes the frozen selection as a bit mask and per-name query.
Every physical Prefill bucket M64..M384 runs only source programs: GEMMs,
norms, GDN layout/elementwise/broadcast/scan/triangular/BMM work, convolution,
all-reduce, partial RoPE, K/V insertion and the staged-V/resident-attention
chain. The language source mask is part of the allocation identity. Action
mode and Decode shapes without an exact source profile stay on their existing
paths.
## Runtime layers

### Python API and adapters

The public loaders and policy facades live under `rpu_backend.api`. A loader
first reads the model configuration, resolves its exact Hugging Face
architecture, and asks the adapter registry for an implementation. The adapter
then:

1. rejects unsupported profiles before loading or modifying weights;
2. transforms supported weights into the layout consumed by RPU operators;
3. moves tensors to `rpu`;
4. creates native model handles and caches;
5. installs the model-specific forward path; and
6. owns graph signatures and lifecycle.

Weight transformation is irreversible in place. Do not transform one model
instance twice or move a transformed instance back to CPU. The main fused
CausalLM path also permits only one live RPU-resident model or policy per
process.

Built-in Hugging Face adapters are registered from a static manifest and
imported only when selected. Third-party adapters use the same registry without
overriding built-in architecture names. See [API reference](api_reference.md).

### Operators and CPU fallback

Native operators register implementations for the PyTorch `PrivateUse1`
dispatch key and model-specific schemas under `torch.ops.rpu`. Supported tensor
operations launch an RPU operator directly or contribute nodes to an active
graph. An operation without an RPU implementation may use the checked CPU
fallback path; a model profile is not considered supported merely because all
of its calls return.

The public operator boundary is the host wrapper: tensor shapes, dtypes,
addresses, lengths, core selection, synchronization, and parameter packing may
be represented in source. Device-program implementation and restricted
runtime-asset internals are outside this repository.

## FusedModelBase contract

`v3::FusedModelBase` is the shared C++ framework for fused model subsystems. It
keeps repeated decoder or encoder intermediates in per-core SPM and centralizes
chunk planning, allocation, graph construction, DMA, and model-state
invalidation.

A new fused subclass implements four required methods:

- `declare_buffers(const LayoutContext&)` returns the SPM buffer manifest and
  lifetimes. It must be deterministic and free of launch side effects because
  the planner may call it for multiple candidate chunk sizes.
- `static_config()` declares model-wide layer and traversal configuration.
- `dynamic_config(const ChunkPlan&)` selects the execution order and
  inter-layer storage mode for the resolved plan.
- `build_layer_subgraph(layer_idx, chunk)` emits the operator sequence for one
  layer and chunk through existing launch wrappers.

After a subclass changes bound weights or any state that affects the layout or
graph, its setter must finish with `invalidate_model_state()`. Framework-owned
outputs that may outlive a forward use `allocate_tracked_output`; Python-visible
outputs accumulated by a caller must have independent storage.

Use `addr()` and `layer_addr()` for absolute SPM addresses consumed by ordinary
operators. Offset-oriented access is limited to operators whose host contract
explicitly requires an SPM offset, such as attention and KV-cache insertion.

### Planning and invalidation lifecycle

A fused handle keeps model-state invalidation, SPM allocation identity, and
Graph identity separate. Model setters bind weights or configuration and call
`invalidate_model_state()`. The next admitted forward resolves a chunk plan,
evaluates the deterministic buffer manifest, allocates the matching layout, and
contributes operations to the adapter-owned Graph BUILD. Later calls may REPLAY
only when the model state, allocation identity, Graph signature, and live DMA
inputs still satisfy the same contract.

`invalidate_model_state()` marks model-owned weights and preload work dirty; it
does not invent a new allocation identity. If `declare_buffers()` sizes storage
from subclass-owned state outside `LayoutContext` and the standard model
parameters—for example an image grid, action horizon, or expert count—the
subclass must include that state in `subclass_layout_hash()`. Otherwise a new
shape can incorrectly reuse an older SPM layout.

Use `subclass_chunk_size_cap()` to bound automatic chunk search and
`subclass_chunk_size_valid()` for constraints that every automatic or explicit
candidate must satisfy. Both hooks, like `declare_buffers()`, must be pure and
deterministic; rejecting a candidate is preferable to emitting a graph for an
unproven layout.

### Three-stage chunk execution

Packed or multi-component inputs may need different chunk boundaries while
loading input, producing Q/K/V, and running the remaining layer computation.
`FusedModelBase` represents these as one three-stage plan (`input`, `qkv`, and
`compute`) plus semantic spans that preserve the source-stream boundary of
every row. The shared executor supports one or many chunks at each stage; a
subclass supplies the plan and layer operations instead of copying the
execution loop.

The physical prepare step is bound to the exact plan fingerprint. Chunk
boundaries, semantic spans, traversal mode, layout, and resolved attention
storage therefore remain part of one Graph identity rather than ambient
mutable state.

Attention storage defaults to `AUTO`. It resolves to the model-certified
SPM-resident K/V path only when the exact profile is eligible and the joint SPM
layout fits; otherwise it uses the DDR-cache path. An explicit request for the
SPM path fails closed when either condition is false.

## SPM design

The current runtime targets eight cores with 8 MiB of SPM per core and plans to
a conservative usable budget of about 7.5 MiB per core. FP16 is the primary
execution dtype, and many operator dimensions require 16-element alignment.

`BufferDecl` expresses storage and lifetime:

- `Temp` and `TempPerLayer` can be reused after their declared phase ends;
- `Persistent` and `PersistentPerLayer` survive graph replay; and
- `alias_of` permits explicit reuse only when producer and consumer lifetimes
  do not overlap.

The chunk planner evaluates the same alias-aware first-fit plan used by the
allocator. SPM capacity is a hard admission constraint. Among feasible
16-aligned candidates, the generic planner first minimizes chunk count and then
minimizes the final-chunk deficit. Model-specific logical padding, when
allowed, remains in the adapter and is removed from outputs and cache position
before returning to the caller.

Persistent data needed after a replay must be declared in the manifest, with a
preload callback when necessary. Temporary SPM is reset at subsystem boundaries;
the corresponding model handle releases its compute ownership before the next
subsystem starts.

## Graph and batch execution

`GraphSignature` identifies one admitted execution shape and semantic mode.
`GraphCache.capture(signature)` records the first call as BUILD and reuses the
retained graph for later calls with the same signature as REPLAY. Each retained
cache entry owns its launch queue. Production adapters normally wrap their
top-level native forward in this scope.

A repeated signature is valid only when:

- the first call builds once;
- later calls replay without a second build;
- replay counters increase while cache size remains fixed; and
- `cache_invariant_ok()` remains true.

Some variable-shape paths may define a bounded one-shot graph instead. Such a
path must record a non-trivial graph, execute it once, return to passthrough
state, and leave retained-cache size unchanged. This is an explicit
model-contract exception, not the default porting pattern.

Batching groups kernel, DMA, and synchronization nodes into launch segments.
One-core and eight-core operators may coexist in a batch; each node retains its
own core-count contract. Immediate multi-core launches must enable broadcast
mode so every participating core receives the host parameters. Batch and graph
paths do this centrally.

Standard residual reduction uses the shared generated eight-core ring. The
wrapper selects its schedule from validated geometry, and a partial producer
clears inactive shards before the ring consumes them. FP16, W8A16, and packed
W4A16 Linear paths likewise use one generated tile planner. Neither mechanism
has a model-level route or tile selector. See
[automatic residual reduction](../knowledge/concepts/allreduce-routing.md) and
[generated Linear auto-tiling](../knowledge/concepts/linear-autotiling.md).

## DMA ownership

RhinoForge uses explicit DDR-to-SPM broadcast and SPM-to-DDR copy wrappers.
Their replay behavior is part of graph correctness:

- a fixed wrapper captures its DDR source or destination address at BUILD and
  is safe only for storage whose address stays stable across forwards;
- a mutable wrapper updates the live DDR address before REPLAY and is required
  for caller inputs or newly allocated outputs; and
- an immediate wrapper performs a one-shot transfer outside graph capture.

Mutable DMA changes the replay address; it does not remove the physical data
transfer. A direct SPM-to-final-DDR path removes host staging but is not
zero-copy.

Deferred execution must also retain the tensor that owns every recorded source
or destination address until execution completes. See
[deferred DMA tensor lifetime](../knowledge/concepts/deferred-dma-lifetime.md).

## Source layout

| Path | Responsibility |
|---|---|
| `python/rpu_backend/api/` | Public model, cache, and policy interfaces |
| `python/rpu_backend/adapters/` | Model-profile guards and orchestration |
| `python/rpu_backend/graph/` | Graph signatures, caches, and capture scopes |
| `python/rpu_backend/runtime/` | Shared device, registry, weight, and decoder helpers |
| `python/rpu_backend/quant/` | Offline quantization and checkpoint loading |
| `src/core/` | Backend state, memory, launch cache, and FusedModelBase |
| `src/graph/` | Capture, segmentation, replay, and fallback |
| `src/ops/` | Public host wrappers for tensor operations |
| `src/fused/` | Model-specific fused subsystems |

Supported behavior is defined by an exact model profile and release asset set,
not by source-file presence. See [Model support](model_support.md) and
[Model porting](model_porting.md).
