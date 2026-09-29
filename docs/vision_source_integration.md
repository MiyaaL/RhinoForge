# Wall Qwen3.5 Source Vision integration

The Source Vision profile replaces only the bounded Wall Qwen3.5 Vision tower.
Use an empty `RPU_SOURCE_OPS` value for the independent reference arm and exact
`RPU_SOURCE_OPS=vision` for the source arm before importing `rpu_backend`.
Prefill and Action do not execute in this component comparison. Known
downstream reference-path anomalies therefore do not decide Vision accuracy.

The component verifier accepts `rpu_ops` ABI 6 and ABI 10 SDKs. The packaged
RhinoForge extension records the exact SDK library SHA-256, ABI and SONAME.
At import, the loader verifies and preloads that inode before executing the
extension, then requires one unchanged mapped `librpu_ops` identity. A source
selector fails closed when the identity sidecar, hash, SONAME, ABI or mapping is
inconsistent.

The published v2 component observations predate this ABI migration and were
collected with ABI 4. They remain historical diagnostic evidence only: their
numerical conclusions and kernel identities are not automatically transferable
to a different SDK or host implementation. Re-run every numerical,
hard-semantic and retained-Graph gate against the exact installed library
before making a current support or performance claim.

The Wall shell runner now defaults to `RPU_SOURCE_OPS=1`, selecting Vision,
Language Prefill and Action together (Language and Action require ABI 10);
`0` uses reference kernels. Direct
component diagnostics retain the named selectors above. The combined switch
removes the former selector exclusion; it does not transfer the historical
component evidence to a full-policy numerical or lifecycle claim.

## Exact component profile

The admitted tower has:

- 24 layers, hidden size 1024 and intermediate size 4096
- 16 attention heads with head dimension 64
- patch dimension 1536, spatial merge size 2 and output size 2048
- FP16 inputs and outputs on eight RPU cores
- single-frame images with positive even H/W up to 14 patches
- three independent Wall camera images in one packed call, at most 588 rows
- RPU STEP0 and merger enabled

Temporal or compact input and other tower geometries fail before weight
conversion or launch. Source weights and caches have owned, stable,
256-byte-aligned storage. RoPE tables have stable owned DDR storage and are
refreshed before retained preload DMA. Merger LayerNorm uses distinct output
storage until FC1 has consumed it.

For this single-chunk source profile, STEP0 writes replicated hidden states to
one persistent SPM scratch allocation, sized for 588 rows. The encoder reuses
it for residuals and the merger reads it directly, including both merger
chunks at the maximum envelope. Every forward refreshes the scratch; no
activation contents are reused across requests. The duplicate phase-2 input
DMA is omitted. Q remains in a LayerWide SPM allocation through attention,
with `q_comp` as an alias, removing each layer's Q spill and reload.

The adapter packs position embeddings as `[8,N,128]`; each core loads and adds
its own columns before all-gather. The native source entry also accepts legacy
`[N,1024]` positions. Position layout participates in the native layout hash.
The final encoder DDR write remains for `last_hidden_state`, and debug mode
retains the STEP0 DDR snapshot. K/V insertion and attention's internal DDR
reads are unchanged. These changes apply only to the admitted source profile;
reference and temporal execution retain their existing staging.

For the 392-row, three-image direct-fusion call without debug exports, the
expected explicit DMA payload falls from 74.892578125 MiB to 13.642578125 MiB,
and DMA commands from 1678 to 1269. This accounting excludes memory transfers
inside compute programs and does not by itself establish a latency speedup.

The standalone tower Graph must use all 17 source programs and no reference
compute fallback:

| Stage | Source programs |
|---|---|
| Patch and positions | `patch_embedding`, `all_gather_f16`, `vision_add_f16` |
| Normalization and RoPE | `layernorm_f16`, `rope_f16` |
| Attention | `vision_qkv`, `kcache_insert_f16`, `vcache_insert_f16`, `flash_attention_varlen_f16`, `vision_o` |
| Encoder MLP | `vision_up`, `gelu_f16`, `vision_down` |
| Merger | `layernorm_f16`, `merger_fc1`, `gelu_f16`, `merger_fc2` |
| Initialization and reduction | `fill_f16`, `all_reduce_residual` |

## Wall host and Graph boundary

The spatial source path enables FusedModelBase fast replay: pointer updates,
input publication and synchronization still run on every call, while the
recorded layer/preload/post sequence is reused. Installation checks retain
owner/finalizer/poison guards. Grid and token-layout caches compare owned CPU
content snapshots, so in-place changes and equal-area grid changes invalidate
them. Source RoPE expansion and position uploads are skipped only when their
actual positions and owners are unchanged. Supplied Wall positions are
normalized once into the text bucket and reused read-only by text.

In optimized packed Wall inference, `gather_embedding_f16` is an additional
source program inside the Vision Graph. Its temporary SPM is declared through
FusedModelBase, and the Graph owns the copy to the fresh hidden-state output.
The stable IDs allocation contains a complete bucket with a `-1` padding suffix;
changing the real prefix within a source bucket does not change the Graph.
Each call refreshes IDs and destination addresses. The source-off Wall arm
retains its existing immediate reference gather/fill path.

Wall image resize, normalization and patch packing remain on CPU with both
source selections. The separate `rpu_wall_qwen35_preprocess` prototype is
quarantined: the current device sources have reproduced numerical corruption
and a device hang. It is not installed by `WallQwen35Runtime`, and no source
selector enables it. The diagnostic flag does not change that policy behavior.

The prototype has its own GraphCache, independent of Vision, with six source
launches for separable bicubic resize, integer clipping, FP16 normalization,
patch packing and temporal duplication. Its intended envelope is three RGB
images with sides in `[1,4096]` and resized sides that are multiples of 32 up
to 224. This is an input contract, not a validated numerical envelope.
Geometry participates in the signature, pixel contents are uploaded on every
request, and output storage is fresh. Native admission rejects overlapping
writable/input buffers. The sources live in
`rpu_ops/kernels/wall_qwen35/preprocess/`; a matching SDK/native build and exact
`RPU_WALL_QWEN35_PREPROCESS_DIAGNOSTIC=1` are required even to construct it.
Availability is false by default, and the native operation independently
checks the flag before launching.

`tests/wall_qwen35_preprocess_validation.py` is only for explicit standalone
diagnostics under the canonical board lease; read its required diagnostic
opt-in before running it. It checks independent Pillow parity, fresh-output
retention, changed pixels and geometry A/B/A before timing. A failing result
must not enable this path in Wall. Standalone tower validation below does not
exercise embedding or preprocessing; the public Wall launcher covers the
Vision/embedding lifecycle with CPU image preprocessing.

## Integration checks on 2026-09-29

The revised adapter rejects incompatible packed/source native schemas before
text weight conversion, including missing or reordered embedding parameters.
The native source path also rejects an SDK without source embedding support;
it cannot fall back to reference gather for the `-1` padding sentinel.

The rebuilt native extension passed canonical Vision validation at 392 and
588 patches against both frozen CPU FP32 references. A/B/A and fresh-address
replay, retained outputs, camera isolation, direct merger destinations and
one-entry Graph invariants passed. A separate process passed all 24 layer
comparisons, including the maximum-shape debug path.

[`wall_qwen35_vision_embedding_validation.py`](../tests/wall_qwen35_vision_embedding_validation.py)
adds a same-dtype check for the deferred embedding boundary. With a synthetic
exact-profile vocabulary, it composes independently known text embeddings with
the nonembedding Vision result. Logical lengths 318/319/318 share a 320-row
bucket while IDs, pixels, image offsets and destination addresses change.
All three outputs matched bitwise, padding was positive zero, and retained
outputs survived replay and teardown. The embedding sequence kept one BUILD,
one cache entry and one segment, with replay counts 0/1/2. To reproduce after
generating canonical gold, use a fresh process under the canonical board lease:

```bash
RPU_SOURCE_OPS=vision RPU_QWEN35_LANG_FUSION=0 \
  python tests/wall_qwen35_vision_embedding_validation.py \
  --gold /path/to/frozen-vision-gold --output /path/outside/repository/embedding.json
```

The public Wall runner completed two requests (prefixes 308/310, 64 action
steps) with common noise. Its three prediction arrays exactly matched the
previous passing fusion run. Vision, Prefill and Action each retained one Graph
with no recapture and valid invariants. CPU image preprocessing remained in use.

The final host checks passed 532 RhinoForge tests and 32 rpu_ops CTest checks.
The preprocessing admission check confirmed default rejection, exact opt-in
and revocation without executing either faulty preprocessing program. Those
programs remain quarantined; this work does not establish their numerical
correctness, change the model support status or certify task quality.

Private receipts are retained under
`/mnt/nvme/miyaa/work/prof/wall_remaining_20260929/`:
`vision-validate/receipt.json`, `vision-layers/receipt.json`,
`vision-embedding-final.json`, `preprocess-admission.json`, `wall-parity.json` and
`wall-accepted/`. Independent FP32 gold is under the adjacent
`wall_remaining_20260929_cpu/gold-final/` directory. Tensor data and binaries
are not checked in.

## Numerical contract

The v2 verifier compares each Source Vision output and all 24 layer outputs
with two independent CPU FP32 anchors:

1. original checkpoint FP32 weights and inputs;
2. FP32 execution of FP16-rounded weights and inputs.

Each comparison requires matching shape, finite values and:

- relative L2 `<= sqrt(2 * (1 - 0.999))`, approximately `0.0447214`;
- mean row cosine `>= 0.999`;
- minimum row cosine `>= 0.90`;
- maximum absolute error `<= 1e-6` for reference rows whose norm is `<= 1e-8`.

The legacy global elementwise maximum-relative metric remains in the receipt as
diagnostic data. Values such as `6720.48` and `2896.72` occur at FP32 reference
elements near zero; CPU FP16 controls can reproduce that old failure before
source operators execute. It is not a v2 acceptance gate.

The hard gates also require input immutability, retained-output independence,
fresh input and direct-fusion destination addresses, exact A/B/A replay and
camera isolation. Graph admission requires one BUILD followed by stable REPLAY,
one cache entry, one segment, zero recaptures and a true cache invariant.

The runnable implementation is
[`tests/vision_source_integration_validation.py`](../tests/vision_source_integration_validation.py),
with board-free contract tests in
[`tests/test_vision_source_integration_validation_contract.py`](../tests/test_vision_source_integration_validation_contract.py).

## Build

Install the matching `feat/wall-qwen35-prevision-rpu-20260921` rpu_ops tree and
point RhinoForge at its ABI 6 CMake package:

```bash
cmake -S /path/to/rpu_ops -B /tmp/rpu-ops-build -G Ninja \
  -DCMAKE_BUILD_TYPE=Release \
  -DCMAKE_INSTALL_PREFIX=/tmp/rpu-ops-install \
  -DRHINO_LAUNCH_DIR=/home/hx/miyaa/work/src/rpu_ops/runtime/launch \
  -DBUILD_TESTING=ON
cmake --build /tmp/rpu-ops-build -j16
cmake --install /tmp/rpu-ops-build

cmake -S . -B /tmp/rhinoforge-build -G Ninja \
  -DCMAKE_BUILD_TYPE=Release \
  -DPython3_EXECUTABLE="$CONDA_PREFIX/bin/python" \
  -DRHINO_LAUNCH_DIR=/home/hx/miyaa/work/src/rpu_ops/runtime/launch \
  -Drpu_ops_DIR=/tmp/rpu-ops-install/lib/cmake/rpu_ops
cmake --build /tmp/rhinoforge-build -j16
```

The built `librpu_ops.so` must advertise the SONAME selected by the installed
CMake package's `rpu_ops_ABI_VERSION`. RhinoForge feature-probes the required
Vision entries and uses that ABI value to generate its package identity sidecar.

With an ABI 10 SDK, the SONAME and exported version must instead be
`librpu_ops.so.10` and `10`; use that same library in the commands below.

## Reproduce component validation

Generate CPU gold in a fresh process with an explicitly empty selector:

```bash
RPU_SOURCE_OPS= python tests/vision_source_integration_validation.py gold \
  --threads 8 --output /private/path/vision-gold
```

Run source validation and layer capture in separate fresh processes with the
same feature-compatible SDK used to build RhinoForge and the exact selector.
Replace `<abi>` with the installed package's `rpu_ops_ABI_VERSION`:

```bash
RPU_SOURCE_OPS=vision \
RPU_OPS_LIBRARY=/tmp/rpu-ops-install/lib/librpu_ops.so.<abi> \
python tests/vision_source_integration_validation.py validate \
  --gold /private/path/vision-gold --threads 8 \
  --output /private/path/vision-validate

RPU_SOURCE_OPS=vision \
RPU_OPS_LIBRARY=/tmp/rpu-ops-install/lib/librpu_ops.so.<abi> \
python tests/vision_source_integration_validation.py layers \
  --gold /private/path/vision-gold --threads 8 \
  --output /private/path/vision-layers
```

Board execution must use the canonical lease and the approved matching Rhino
Launch runtime. Validation artifacts contain exported activations and remain
private outside Git with directory mode 0700 and file mode 0600.

## Root cause and scope

The Source LayerNorm previously stored centered variance in FP16 before
reciprocal square root. Trained merger inputs can exceed the FP16 finite range,
collapsing affected rows toward affine bias. `rpu_ops` commit `e73d12e` fixes
this with scaled variance recomputation and is an ancestor of `rpu_ops/main`.

The accepted component evidence covers Source Vision outputs, all layer
captures, hard semantic checks and retained Graph lifecycle for the exact Wall
profile. It does not establish Prefill accuracy, Action accuracy, full-policy
repeatability, end-to-end task quality, generic Qwen3.5 image/video support or
performance acceptance.
