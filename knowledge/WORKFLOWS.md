# Knowledge workflows

## Query

1. Start at [INDEX.md](INDEX.md).
2. Read the smallest relevant concept or synthesis page.
3. Follow its public source links before changing code or making a support
   claim.
4. Use `rg` only after the indexed sources do not answer the question.

See [RETRIEVAL.md](RETRIEVAL.md) for the Markdown-first retrieval contract and
the boundary for optional semantic indexing.

For model assessment or implementation, use the
[`rhinoforge-port` skill](../.agents/skills/rhinoforge-port/SKILL.md) with
[model porting](../docs/model_porting.md).

For exact RPU operator or fusion performance work, use the
[`rhinoforge-kernel-opt` skill](../skills/rhinoforge-kernel-opt/SKILL.md) with
[performance measurement](../docs/performance.md). Its device campaign must
stop when board access, an authorized compiler/source interface, or the
release-matched operator asset is unavailable.

## Add or update knowledge

For CES v1010 `1_30000`, use the exact checkpoint digest and its independent
Source-only profile: saved scheduler 10, default serving 8, two-stage CPU
resize, exact grids `14x22/14x20/14x20`, 868 patches and prefix `<=512`.
The native ABI-11 capacity markers and cold source/Vision-fusion controls
must reject incompatible builds before weight loading. Do not inherit the
historical single-stage 588/384 envelope. Fused Vision at 868 needs the SDK
with the fixed `flash_attention_varlen`; compare it with the unfused arm on the
same recorded requests and noise. Keep the temporary Vision residual's STEP0
and merger DDR handoffs and the co-resident Language SPM plan explicit.
Numerical and Graph/task gates remain independent and pending for CES.

The RTC Action Graph keeps every modulation row of one Euler step resident in
`adaptive_mod_step` (one broadcast per step, `[rows, clean|step, 3h]`); per-site
row loads were thousands of mutable DMAs per replay. A device task the driver
kills on timeout (`rpu_task_timeout` in the kernel log, about 3 s) leaves the
Action output unwritten. `run_wall_qwen35_action_loop` writes a NaN sentinel
into every output and repeats a one-Graph replay once, so such a task never
returns an earlier request's chunk; `action_retry_count` counts the repeats.

For Wall checkpoint changes, read the effective pipeline configuration through
`WallQwen35Profile` and retain exact hash/manifest admission. The admitted H32
and H16 profiles differ in state bins, normalizer shape and RTC RoPE gap as well
as horizon. Keep request segmentation, noise, positions, output normalization,
native buffers and Graph signatures consistent with that horizon. H16 requires
the rows- and normalization-scale-capable source SDK and optimized execution; reject missing capability
before weight loading. Validate the public open-loop launcher with both
checkpoints, and report per-chunk latency separately from actions per second.
Apply the checkpoint RTC RoPE gap to every unpinned flow token even at D0:
H16 offsets all action positions by ten for a plain request; with positive
delay only its free suffix shifts. H32 gap zero preserves the original
positions. Keep this CPU adjustment before rotary refresh and Graph capture;
see the [API contract](../docs/api_reference.md) and
[`_wall_action_rope_positions`](../python/rpu_backend/adapters/wall_qwen35/action.py).
The new H16 checkpoint needs a 1/256 FP16 residual layout (legacy H32: 1/4).
Keep its input projection, residual gates, RMSNorm scale and epsilon algebra
consistent; preserve the legacy device programs when adding M16 dispatch.
Before every board test, hold the cooperative lease and wait until no other
process has `/dev/rpu` or `/dev/mem` open or mapped. Never terminate other
users' processes. Keep device-program implementation and tuning rules in the
separate operator source repository.
Use the [local H16/H32 integration receipt](../docs/validation/wall_qwen35_h16_20261009.json)
as bounded implementation evidence. Preserve its distinction between source
parity, Graph lifecycle, request timing, and still-pending task-quality gates.

For parcel-sorting open-loop, use the
[documented sorting launcher](../docs/model_testing.md) and preserve the raw
recording plus its download receipt. Read the episode's frozen metadata
sidecar, and append its reference bracket to the same Task text in host
preflight and live inference. Checkpoint-owned embodiment display/frequency
must travel through the production runtime's input preparation, not only the
preflight helper. The sorting raw future protocol compares model row `j` with
master frame `anchor+1+j`; clip the final GT window without changing model
horizon. Keep this separate from historical same-frame annotated-event and
RTC/K-sweep protocols. MP4 encoding FPS is not sensor timestamp frequency.
Report physical action errors by unit, and derive Graph-REPLAY timing subsets
from actual per-request cache signatures/counters rather than discarding only
the first request. A single episode supplies local diagnostic evidence, not
closed-loop success or a release-quality certification.
Use the [board-free HTML exporter](../examples/wall_openloop_html.py) to inspect
saved trajectories locally. Preserve segment/frame alignment and clip raw
26D chunks to their evaluated rows; compare stored GT only in the absolute
14D space. Label 6D rotations and masked channels, keep channel error units
separate, and embed chart assets so offline viewing needs no network. Do not
check generated trajectories or dashboards into source control.

For the [Wall SF sorting service](../docs/wall_qwen35_server.md), preserve the legacy
observation anchor and current-sensor relative geometry while keeping the
checkpoint-owned H32 or H16 horizon, x2_normal, and RTC delay
<=8. Bind the execution count at creation (default ten, explicit eight) and
advertise H+1 response rows and that count in metadata; request fields cannot
change it. Replay a reference server's raw wire bytes through the decoder: the
deployed client pickles its instruction (whitelist-decode only a one-string
array) and sends `s_model`, whose shifted tail rows must never be pinned.
Wire shape support does not admit a new checkpoint or supply
eight-step numerical evidence. RTC changes time conditions,
attention visibility, every-step pinning, and velocity together. Include delay
in Graph identity and refresh prefix contents through mutable DMA; D0 keeps
the original loop. Require matching native RTC ABI and cold pre-reduce control
(H16 Action fusion needs the M16 fused RTC program, otherwise cold fusion off)
before weight loading. Process readiness means installation, plus Graph warmup
only when `--warmup-buckets` is set; it never means task-quality approval.
Warmup must cover every reachable prefix bucket and RTC delay at the client's
camera geometry, with a Vision cache at least that wide. Validate numerical parity and BUILD/REPLAY on the
board before changing the checkpoint's model-support status.

For Wall language conv/GDR fusion, follow the
[two-program contract](../docs/qwen35_linear_fusion.md). Preserve the original
FP16 chain as a comparator and test state/carry as well as outputs. Distinguish
SPM traffic from DDR when deriving a roofline; verify the native program census
and changing logical lengths inside one Graph bucket before reporting a gain.

For source-operator migration, keep the complete reference asset and its
admission checks. Register source Programs under distinct names, use the
framework's named-kernel Graph path, and freeze selection for the process.
Validate parameter/address units and fallback geometry before board runs;
record standalone Launch-batch results separately from Graph BUILD/REPLAY and
model quality. [Source-library boundary](concepts/launch-runtime.md).
For the Wall open-loop shell runner, use only `RPU_SOURCE_OPS=0/1` (default
`1`): enable source kernels for Vision, Language Prefill and Action together,
including Action Prefix, or use reference kernels throughout. Packed source
Vision gathers embeddings in its Graph; Vision fusion uses eight cores for
64-row prefix buckets. Source Action runs the fused gate/up, q/k/v/gate and down/o
programs by default; compare against `RPU_QWEN35_ACTION_FUSION=0` in a fresh
process with the same inputs and noise, and require bit-identical actions plus
one BUILD followed by stable REPLAY. Source Vision likewise runs its fused
programs by default; compare against `RPU_QWEN35_VISION_FUSION=0` the same way
(and inspect the Vision replay trace for the kernel census).
MXINT8 Action (`RPU_WALL_QWEN35_ACTION_PRECISION=mxint8`, launcher `--prec
mxint8`) is a precision change, not a fusion: first run the rpu_ops board
checks (`mxint8_quant_bench`: every quantizer, the install-time weight
quantizers included, equals the CPU reference bit for bit;
`mxint8_fusion_bench`: every MXINT8 program equals its FP16 fused program on the
dequantized operands bit for bit), then install once with
`RPU_WALL_QWEN35_ACTION_MXINT8_VERIFY=1`, compare against the FP16 arm in
fresh processes with the same inputs and noise (action error budget, not bit
identity), check one BUILD followed by stable REPLAY, and leave the CPU FP32
anchor for final acceptance.
The prototype `RPU_WALL_QWEN35_DEFERRED_GRAPHS=1` overlaps Prefill and Action
host preparation with the previous Graph. Validate it in fresh processes against
`0` with the same inputs and noise: require byte-identical predictions, one BUILD
followed by stable REPLAY, and nonzero `deferred_batches` in
`rpu_backend.graph.inflight_stats()`.
Keep this selection independent of `WALL_QWEN35_OPT` and test both switches,
caller precedence across environment activation, sudo forwarding, native
process freezing, and receipt consistency. Generic imports default to reference;
legacy named selectors remain available only through direct diagnostic tools.
For Wall GDN language layout migration, audit retained Graph kernel counts by
physical prefix bucket: the `slice` source path replaces eight per-core
last-axis launches with one TP8 launch, and `transpose` covers only the
`[64,2,1/128]` and `[2,64,128]` local-SPM layouts. Keep Decode and other
release paths explicit until their own source profiles pass independent FP32
and Graph gates. For generic binary SPM calls, set a scoped language Graph
build flag; a process-wide `lang` selector alone would also affect Vision and
Action callers of the same launcher. Prove source nodes are present and the
release `binary_sameshape` name is absent in both Prefill and Decode.
For GDN scalar multiplications, bind the exact FP16 -1 and 1/sqrt(128)
constants through the source ABI and require the release `binary_scalar`
name to disappear in both stages.
For Decode RMSNorm, admit only the measured rows 1/2 and C128/C256/C2048
source profiles; require all 79 `llama_rms_norm` Decode nodes to disappear
and check independent FP32 accuracy and repeated Graph replay before promotion.
For GDN broadcast binaries, derive exact per-bucket counts from the chunked
delta-rule topology: rows of 2 or up to 256 columns run one row per thread,
while [HN,4096] masks and the [2,16384] state decay run 4096-element tiles.
Require every release `binary_Nx1_NxC`, `binary_1xC_NxC` and
`binary_Bx1xC_BxNxC` variant, and the release `l2norm`, to disappear in both
stages when `bcast` and `l2norm` are selected.
For the complete Wall Vision component diagnostic, select `RPU_SOURCE_OPS=vision`
before import and verify the installed ABI 6 or 10 identity before weight conversion. Use an empty selector for the
Reference Vision arm so the component comparison changes only Vision.
Check every retained Vision compute node against the source entry list; test
aligned cache/weight ownership, expanded RoPE refresh, independent merger LN
output, and fresh direct-fusion destinations. Keep independent FP32 gold
immutable and report checkpoint-to-FP16 rounding separately. Keep downstream
Prefill and Action stability outside the Vision component acceptance decision.
The runnable verifier and build instructions are
in [Vision source integration](../docs/vision_source_integration.md).
For source Vision DMA changes, compare the original and candidate FP16 outputs
exactly, then run the independent FP32 and retained-Graph gates at both 392 and
588 rows. Check that persistent hidden scratch survives STEP0/encoder/merger,
Q survives the KV/compute boundary, and sharded position addition preserves
column order. Keep the public encoder output and debug snapshots valid. Count
explicit DMA separately from compute-internal K/V and weight traffic; profile
with the actual bus-counter frequency and keep raw traces outside Git.
For the Wall pre-Vision embedding path, inherit the cold
`WALL_QWEN35_OPT` selection: optimized mode installs padded
gather and enables caching allocation until close (also restored on install
failure); disabled mode leaves embedding and allocator selection unchanged.
Validate the int32 ID range on CPU, refresh the persistent RPU staging tensor,
and invoke the private padded gather
outside every Graph scope. Compare fresh-process `RPU_SOURCE_OPS=` and
`RPU_SOURCE_OPS=embedding` arms with
`tests/embedding_source_integration_validation.py`; require uint16-exact real
rows, bitwise `0x0000` tails, retained-output independence, same-address changed
contents and different-address equal contents. Treat generated source binaries
and receipts as local diagnostics until the release owner admits and signs the
ABI 6 program.
Request receipts extracted from Torch profiles remain timing diagnostics even
with complete metadata and five fresh processes. The comparison tool keeps
performance admission pending and runtime selection on release until a reviewed
profiler-off request producer/schema is available. Never relabel trace timings
with a caller-supplied profiler flag to satisfy this gate.
For Wall Vision FP16 quality, the component v2 contract gates relative L2 at
`sqrt(2*(1-0.999))`, row-cosine mean at `0.999`, and minimum row cosine at
`0.90`; reference rows with norm at most `1e-8` use maximum absolute error at
most `1e-6`. Keep the legacy global elementwise maximum-relative metric as a
diagnostic because near-zero reference entries dominate it. A pinned CPU-FP16
comparison remains useful for localization, but it does not replace the frozen
component gates. Treat independently reproduced Prefill/Action reference-path
anomalies as downstream findings: they invalidate full-policy evidence and do
not decide the Vision component result.
For local framework/operator dependency closure, keep REF and Launch in the
approved `rpu_ops/runtime` tree. Install its matching Launch SDK through the
operator package and prefer this Python environment's SDK at build time.
Test caller/`ENV_SH` path precedence, missing sidecar/library rejection,
and sudo forwarding of source selection and a matching Python/native package.
Do not copy opaque payloads into RhinoForge or infer admission from path
selection alone. [Local runtime setup](../docs/runtime_assets.md#local-development-with-an-approved-rpu_ops-checkout).
For editable developer installs, discover the operator and Launch SDKs in the
build interpreter's site-packages even under pip build isolation. Keep explicit
SDK paths as overrides, and check the sibling runtime only for older operator
installations without a Launch package. Resolve the native extension through the current
package's paths, including its editable site-packages location, and keep the
ABI sidecar bound to that extension's directory. Do not fall back to arbitrary
build directories or unrelated installations on `sys.path`.
Runtime receipts must hash the extension path retained by the native loader;
an editable package's Python directory is not the native library directory.

When merging Graph segments, record the node, command and instruction census
before changing budgets. Preserve stream fences and SDK headroom, and verify
same-input parity plus stable replay in a fresh process. A single GraphCache
entry is not proof of a single device submission; use the segment counters and
the [capture concept](concepts/graphcache-capture.md).
For a multi-step Action merge, separately validate same-dtype split/unrolled
execution and any intentional FP32-to-FP16 downgrade. Use A/B/A with changed
noise, padding and prefix contents to detect stale mutable inputs; keep public
outputs independently owned. Wall uses only `WALL_QWEN35_OPT`: default `1`
selects Vision1 + Prefill1 + Action1; `0` restores 3+3+10 on the recorded episode.
Both arms use FP16 Action math. The switch owns all six cold Graph/SDK budgets;
verify both physical submission counts and the loaded package ABI. Historical
FP32 measurements remain precision anchors, not a selectable runtime profile.
The runner requires Wall execution ABI 2: ABI 1 installations can still use the
old Prefill preset. Verify the wrapper's actual Python/native installation,
not only the source checkout, after rebuilding.

For Wall startup diagnostics, retain the installed-Python/native guards while
keeping successful validation silent. Verify the default torchvision processor
backend without forwarding `backend` to Transformers 5.5's video processor;
filter only the unused HF CUDA-kernel installation hint during Wall
meta construction, not all Transformers warnings or its fallback functions.
OpenCV video decoding is declared through the headless package in the `vla`
extra. Reinstall Python changes before testing the installed-package wrapper.

For the Wall open-loop runner, profiling uses only `--torch-profile-dir DIR`
and `--hw-perf-dir DIR` (with the existing hardware dump bound). Torch records
one compressed trace per request with shapes/stacks enabled and memory events
disabled. Keep profile ownership handling in the shell wrapper: after a
sudo/root run returns, assign the selected Torch directory and its immediate
named trace files to `hx:hx`, including on inference failure. Preserve file
modes and the original exit status; do not recursively change unrelated files
or add ownership handling to Python. The first trace includes lazy setup/BUILD; do not infer frozen READY
or steady-state latency from it. Keep historical READY-probe commands bound to
their measured revision when updating the [testing guide](../docs/model_testing.md).
For Wall host-preparation changes, compare every prepared tensor against the
reference processor (including FP32 pixel values, consumed FP16 values, and M-RoPE), preserve PIL's
single-stage resampling, and wait for image workers on failures and teardown.
Retain full cache clearing for the first prefix and after prefix failures.
Cache restart without DDR clearing is restricted to subsequent complete position-zero
multi-token prefill; prove stale-state independence and stable Graph replay
against the clearing path. Keep general cache reset semantics intact and time
request entry through the model forward, not only the named image/text range.
For local asset migration, copy the exact checkpoint inference files and the
complete recorded episode, plus any explicit common-noise artifact. The local
wrapper defaults to `/mnt/nvme/miyaa/work/{ckpt,dataset,prof}`. Preserve hashed
checkpoint configs, check symlink and Python/library resolution, and run the
full host `--check` with the remote mount hidden in a private mount namespace.
Record copy hashes and any execution smoke check separately from model-quality
or release-lifecycle evidence.
Wall's three Graph labels use the common `rpu_wall_qwen35_` prefix with
`vision`, `prefill` and `action` suffixes in both OPT modes. Labels are assigned
before capture; generic Qwen3.5 naming and historical trace artifacts remain
unchanged. Keep precision/step mode in execution metadata, not stage labels.
Optimized Wall Prefill requires one outer chunk per 64..384-row prefix bucket.
Keep the cold 384-row envelope with native SPM admission and reject a smaller
resolved chunk before valid-length updates or Graph capture. Both 320 and 384
must use the complete-bucket fast path beside Vision/Action persistent storage.
Resolve bucket plans against the current SPM budget before selecting a Graph;
include resolved chunk size and tail topology in its identity. Preserve the
internal 64-row GDN recurrence. Validate maximum 384-row SPM
with Vision/Action co-resident, consumed KV/recurrent/conv state parity and
cross-bucket A/B/A before citing speedups. Generic and split-mode envelopes stay
at 128. Compare profiler-off warm Prefill and end-to-end timing separately from
BUILD/install, because one chunk also selects SPM-resident inter-layer I/O.
For wide fused GDN Prefill, declare the small conv carry before the large
short-lived matrices and retain its conservative setup-through-projection
lifetime. Check the production first-fit planner with all three persistent
manifests resident; do not remove split-path SDPA scratch or shorten live
intervals to make a bucket fit. Probe the four core Vision fusion interfaces
separately from the optional merger/TP8 embedding interfaces so older matching
SDKs retain their encoder fusions and use the existing small-operation paths.

For GDN padding fills, keep the grid equal to `ceil(actual_elements/2048)`;
extra blocks in the release fill asset can corrupt adjacent live Q/K rows.
Stable replay uses fixed writes into each target's contiguous trailing guard,
not an oversized launch grid. See [the padding safety receipt](../docs/qwen35_gdn_padding_safety.md).
Also allocate the cumsum workspace by its kernel ABI, not input tensor size.

Cold Wall Vision labels belong to policy metadata (`_wall_qwen35_*`), not the
reserved `_rpu_*` hardware-attribute namespace. Test the real recursive
pre/post-install validators at the Wall-to-Qwen adapter boundary in both OPT
modes; forward-only doubles do not catch installation-time name violations.
Hardware filename timestamps use the process-local session start (`TZ` or
system timezone), not the per-dump write time; older native builds used UTC.
Keep dump ordering and JSON event time bases unchanged. Cover UTC, positive,
fractional and negative offsets with the compiled native formatter test, and
rebuild/reinstall the extension before verifying new files on the board.

1. Confirm the statement in public source or documentation.
2. Update the existing page that owns the fact; create a page only for a new,
   reusable concept.
3. Follow [SCHEMA.md](SCHEMA.md), add direct source links, and update
   [INDEX.md](INDEX.md).
4. Check relative links and scan the changed files for private infrastructure,
   credentials, restricted implementation detail, opaque asset internals, and
   diagnostic payloads.

## Save a reusable answer

For Wall preprocessing and Vision boundary work, keep the known-failing RPU
preprocessing prototype quarantined behind its standalone diagnostic opt-in;
the policy and open-loop receipt must continue to identify CPU preprocessing.
The prototype owns a separate GraphCache. Verify
Pillow pixel/FP16 parity, geometry A/B/A, changed contents at stable input
addresses and retained fresh outputs before timing. Metadata reuse must compare
actual grids, token layouts and positions. Bucketed embedding inside Vision
must refresh input IDs and the output DMA address even under fast replay; test
different real prefix lengths within the same physical bucket.

When packing independent image streams, update the
[three-stage contract](concepts/three-stage-chunk-plan.md), Graph replay-count
expectations, and runtime capacity documentation together. Keep historical
multi-call timing/traffic ledgers explicitly separate from an unmeasured
single-call candidate.
For packed numerical parity, compare row-parallel partials and residuals before
and after reduction. Preserve semantic reduction spans when the reference
depends on ring geometry; matching GEMM outputs alone does not establish final
parity. Verify the installed Python/native package used by the public launcher,
not only a temporary validation package.
Also exercise changing real prefixes within a bucket and A/B/A bucket returns:
Wall optimized Action retains all six 64-row buckets, masks the gap before its
bucket-offset suffix, and refreshes real RoPE outside capture. Keep mask SPM
size fixed across buckets, retain per-bucket DDR slots, and clear partial KV
blocks using K axis 5 versus V axis 6. Require cumulative BUILD/REPLAY counts,
not merely a single successful warm repeat. A cold Action prime can leave a
temporary-SPM watermark: check the [component handoff](concepts/component-handoff.md)
boundaries before changing workspace sizes or clearing Graph caches. Compare
same-noise FP16 outputs and unprofiled full-wrapper timings separately; this
host Graph extension does not certify numerical or robot-task quality.

1. First update an existing concept or synthesis page when it owns the result.
2. Add a short page under [queries/](queries/README.md) only when the original
   question and decision context remain useful.
3. Keep direct public source links and mark unresolved points; do not store raw
   chat transcripts or diagnostic artifacts.

## Add an external source

Prefer a stable public URL. When an offline snapshot materially improves
provenance or availability, follow [raw/README.md](raw/README.md), confirm its
license or redistribution basis, and cite it from a maintained page.

## Resolve conflicts

Use public API documentation for user-visible behavior and source for actual
implementation. Treat model-support status as profile-specific and defer to
[model support](../docs/model_support.md) and
[model validation policy](../docs/validation_policy.md). Update stale knowledge
in the same change; do not preserve conflicting summaries.
