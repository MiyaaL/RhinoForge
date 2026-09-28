# Wall Qwen3.5 Source Vision integration

The Source Vision profile replaces only the bounded Wall Qwen3.5 Vision tower.
Use an empty `RPU_SOURCE_OPS` value for the independent reference arm and exact
`RPU_SOURCE_OPS=vision` for the source arm before importing `rpu_backend`.
Prefill and Action do not execute in this component comparison. Known
downstream reference-path anomalies therefore do not decide Vision accuracy.

The current build uses the feature-branch `rpu_ops` ABI 6 SDK. The packaged
RhinoForge extension records the exact SDK library SHA-256, ABI and SONAME.
At import, the loader verifies and preloads that inode before executing the
extension, then requires one unchanged mapped `librpu_ops` identity. A source
selector fails closed when the identity sidecar, hash, SONAME, ABI or mapping is
inconsistent.

The published v2 component observations predate this ABI migration and were
collected with ABI 4. They remain historical diagnostic evidence only: their
numerical conclusions and kernel identities are not automatically transferable
to ABI 6. Re-run every numerical, hard-semantic and retained-Graph gate against
the exact ABI 6 library before making a current support or performance claim.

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

The retained Vision Graph must use all 17 source programs and no reference
compute fallback:

| Stage | Source programs |
|---|---|
| Patch and positions | `patch_embedding`, `all_gather_f16`, `vision_add_f16` |
| Normalization and RoPE | `layernorm_f16`, `rope_f16` |
| Attention | `vision_qkv`, `kcache_insert_f16`, `vcache_insert_f16`, `flash_attention_varlen_f16`, `vision_o` |
| Encoder MLP | `vision_up`, `gelu_f16`, `vision_down` |
| Merger | `layernorm_f16`, `merger_fc1`, `gelu_f16`, `merger_fc2` |
| Initialization and reduction | `fill_f16`, `all_reduce_residual` |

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
