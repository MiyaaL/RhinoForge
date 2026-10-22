# Model execution and profiling

[简体中文](model_testing.zh.md) | English

RhinoForge provides two manual execution layers:

- the scripts in `examples/` are the shortest readable model entry points;
- `examples/run_model.py` runs one of those same scripts while applying a
  documented runtime environment and optional Torch and RPU hardware profiles
  from TOML.

These are board smoke and diagnostic entry points. A successful run proves
that the selected local profile executes; it does not replace a CPU/golden
numerical comparison or expand the support status in
[Model support](model_support.md).

## Entry-point inventory

| Model/profile | Direct entry | Full-runner target | Availability |
|---|---|---|---|
| Qwen3 FP16, Llama-3.2-1B | `examples/causal_lm.py` | `causal_lm` | Runnable with a matching exact release checkpoint/profile |
| Qwen3 14B W8A16 | `examples/causal_lm.py` | `causal_lm` | Source-only local-conversion entry; v1.0.0 binds no public immutable derived checkpoint identity or hash |
| Qwen3.5 text | `examples/qwen3_5_text.py` | `qwen3_5_text` | Runnable text entry |
| Qwen3.5 Vision 2B/4B | `examples/qwen3_5_vision.py` | `qwen3_5_vision` | Experimental/numeric-blocked image entry; exact `QWEN3_5_VISION_ALLOW_NUMERIC_BLOCKED=1` is required for controlled evaluation and is not a support claim |
| Qwen3-VL 2B/4B | `examples/qwen3_vl.py` | `qwen3_vl` | Runnable image-and-text entry |
| Qwen3-VL 8B dense FP16 | `examples/qwen3_vl.py` | `qwen3_vl` | Limited exact padded-profile entry; 4/4 numeric/task/Graph legs pass, including dual-full, with base 5/5 and long-text 9/9 tokens exact; nearby lengths, video, and quantized paths do not inherit |
| Qwen3-VL 32B W8A16 | `examples/qwen3_vl.py` | `qwen3_vl` | Source-only diagnostic entry; the explicit graph-blocked opt-in only reproduces the known all-zero logits from the third decode step |
| DINOv3 ViT-B | `examples/dinov3.py` | `dinov3` | Runnable vision entry |
| SigLIP | `examples/siglip.py` | `siglip` | Runnable component entry using the vision tower from a matching Pi0.5 bundle |
| Pi0.5 Libero FP16 | `examples/pi05.py` | `pi05` | Supported exact profile; 9/9 numeric/task and 27/27 execution-plan records pass, plus an independent fresh-process Graph lifecycle cell |
| Pi0.5 Libero W8A16 | `examples/pi05.py` | `pi05` | Source-only local-conversion entry; no public immutable derived checkpoint identity or hash is bound |
| Pi0.5 Libero W4A16 | `examples/pi05.py` | `pi05` | Source-only local-conversion entry; no public immutable derived checkpoint identity or hash is bound |
| Pi0.5 reduced-step / closed-loop | Public policy API | None | Source-only and validation pending; no public smoke claim and no inheritance from the exact FP16 or quantized paths |
| Pi0.5 base | None | None | Source-only alias; no independent task profile or smoke claim |
| Wall-OSS FP16/W8A16/W4A16 | `examples/wall_oss.py` | `wall_oss` | Public `wall-x` source-only integration |
| Wall Qwen3.5 exact flow policy | `examples/wall_qwen35.py`; `run_wall_qwen35_openloop.sh` | None | Source-only controlled evaluation of the exact locally admitted H16/H32 checkpoints: FP16 batch 1, robot ID `10070`, `x2_normal`, fixed mask `[1]*20+[0]*6`, three canonical Dataset-V2 camera inputs, initial prefix `<=384`, action `[1,H,26]` with `H` in `{16,32}`, and 10 Euler steps; release-qualified numerical, lifecycle, and task-quality gates remain pending |
| Hy-Embodied-0.5-VLA FP16/W16 | `examples/hy_embodied.py` | `hy_embodied` | Runnable normalized-action entry for the exact public profile |
| Hy-Embodied-0.5-VLA W8/W4 | `examples/hy_embodied.py` | `hy_embodied` | Source-only runtime-conversion entry; no public immutable derived checkpoint identity or hash is bound |
| RhinoVLA | `examples/rhinovla.py` | `rhinovla` | Integration entry; the model repository supplies its runtime factory |
| Gemma4-E4B text | `examples/gemma4.py` | `gemma4` | Source-only text entry; requires a compatible local checkpoint and dependency set |
| GR00T-N1.7-3B | `examples/gr00t.py` | `gr00t` | Source-only builder entry with caller-preprocessed tensor inputs |
| LingBot-VLA-V2 | `examples/lingbot2.py` | `lingbot2` | Public source-only integration with caller-supplied images |
| Galaxea G0.5 | `examples/g05.py` | `g05` | Configuration and integration-boundary check; execution fails closed until the model repository supplies the official CPU policy object |
| InternVLA-N1 + NavDP | `examples/internvla_navdp.py` | `internvla_navdp` | Controlled NavDP component with caller-pinned manifest and embeddings; not composite E2E |
| Qwen3 0.6B/1.7B/4B/8B W8A16, Qwen3 32B | Public API named in `model_support.md` | None | Source-only; no released runnable profile or smoke configuration |
| Unsupported profiles | None | None | Not runnable |

The table reports actual public entry points; source presence alone is not
listed as a test path.

## Checked-in profile templates

Every stem below has one `.toml` under
[`examples/configs`](../examples/configs). That file contains the direct model
request, runner environment, Torch/hardware profiling, and every accepted
execution stage. Configuration contents do not change the profile's support
status.

| Family | Configuration stems |
|---|---|
| Qwen3 | `qwen3_0_6b`, `qwen3_1_7b`, `qwen3_4b`, `qwen3_8b`, `qwen3_14b_w8a16` |
| Llama | `llama_3_2_1b` |
| Qwen3.5 text | `qwen3_5_0_8b`, `qwen3_5_2b`, `qwen3_5_4b`, `qwen3_5_9b` |
| Qwen3.5 Vision | `qwen3_5_vision_2b`, `qwen3_5_vision_4b` |
| Qwen3-VL | `qwen3_vl_2b`, `qwen3_vl_4b`, `qwen3_vl_8b`, `qwen3_vl_32b_w8a16` |
| DINOv3 / SigLIP | `dinov3_vit_b`, `siglip` |
| Pi0.5 Libero | `pi05_libero`, `pi05_libero_w8a16`, `pi05_libero_w4` |
| Wall-OSS | `wall_oss`, `wall_oss_w8a16`, `wall_oss_w4a16` |
| Hy-Embodied / RhinoVLA | `hy_embodied`, `rhinovla` |
| Gemma4 / GR00T | `gemma4`, `gr00t` |
| LingBot2 / G0.5 | `lingbot2`, `g05` |
| InternVLA-N1 + NavDP | `internvla_navdp` |

Quantized templates exercise local converter/runtime paths only. Their presence
does not bind a derived checkpoint identity or change a Source-only status.

## Direct examples

Every runner-backed direct example accepts a TOML file and can validate it
without loading a checkpoint:

```bash
python examples/qwen3_vl.py --config examples/configs/qwen3_vl_2b.toml --check-config
python examples/qwen3_vl.py --config qwen3_vl.local.toml
```

Copy the closest file under `examples/configs/`, then set local checkpoint and
input paths. See [Model assets](model_assets.md) for checkpoint acquisition and
hashing.

The generic vision and VLM templates use `assets/example.ppm`, a tiny synthetic
image included only so the public entry points run without a private input.
Replace it with representative images before numerical or task validation.
VLA camera inputs remain caller supplied because their names and preprocessing
belong to the exact model profile.

The Wall Qwen3.5 entry is a standalone exact-checkpoint CLI rather than a TOML
runner target. Supply exactly the three canonical cameras and a 26-value state:

```bash
python examples/wall_qwen35.py \
  --checkpoint /path/to/exact/checkpoint \
  --image face_view=/path/to/face.png \
  --image left_wrist_view=/path/to/left.png \
  --image right_wrist_view=/path/to/right.png \
  --instruction "perform the requested action" \
  --state-json /path/to/state-26.json \
  --allow-numeric-blocked-vision
```

The flag is an explicit controlled-evaluation opt-in for the numeric-blocked
Qwen3.5 vision path; it does not promote this Source-only profile. State and
degree-of-freedom masks, when supplied, must both equal the exact 26-value
`[1]*20+[0]*6` profile. Adding
`--check-config` validates supplied command-line paths and input shapes; with
no request arguments it performs the repository's dependency-free CLI probe.
Neither mode performs checkpoint admission, RPU execution, numerical parity,
Graph lifecycle, or task-quality validation.

For the pinned put-spoon-to-bowl episode, the repository-root wrapper mirrors
the Harrix data, prompt, segmentation, and action-decoding contract and never
sends a robot command:

Its video decoder uses OpenCV; the `vla` extra declares
`opencv-python-headless>=4.11,<5` (no GUI dependency). Wall does not require
the CUDA FLA or causal-conv1d packages. Its HF metadata construction suppresses
only their unused installation hint. Both processor loaders use and verify
Transformers 5.5's default torchvision backend, equivalent to the former
`use_fast=True`. They do not forward `backend` through `AutoProcessor`, because
that version also forwards it to a read-only video-processor property.

```bash
bash run_wall_qwen35_openloop.sh --check --no-sudo
bash run_wall_qwen35_openloop.sh --max-events 1
bash run_wall_qwen35_openloop.sh --max-events 1 \
  --torch-profile-dir /tmp/qwen35-openloop-profile
bash run_wall_qwen35_openloop.sh --max-events 1 \
  --hw-perf-dir /tmp/qwen35-openloop-hwperf --hw-perf-max-dumps 32
bash run_wall_qwen35_openloop.sh
bash run_wall_qwen35_openloop.sh \
  --flow-noise /path/to/common_flow_noise.npy
```

The local wrapper defaults to the inference checkpoint at
`/mnt/nvme/miyaa/work/ckpt/0_200000`, the recorded episode under
`/mnt/nvme/miyaa/work/dataset`, and a fresh output directory under
`/mnt/nvme/miyaa/work/prof`. These defaults do not require the `/mnt/miyaa`
remote mount. Copy the checkpoint weights, configs, tokenizer/preprocessor,
normalizers, and complete episode (trajectory, captions, and three videos).
Training optimizer and resume state are not inference dependencies. Keep
checkpoint configs byte-identical: admission checks their hashes; training
paths recorded inside `config.yml` are not loaded by this runner. The existing
local Python environment and installed RPU runtime assets are still used.
Explicit CLI arguments and environment overrides retain precedence.

The wrapper defaults to **one Vision Graph for the three images**; no opt-in
switch beyond the wrapper's existing controlled-evaluation mode is needed.
It uses the installed `rpu_backend`, not the source-tree Python package. After
changing the adapter or native code, use the same Python environment to rebuild:

```bash
source /mnt/nvme/miyaa/work/src/runtime/env.sh
CMAKE_PREFIX_PATH=/home/hx/.local/opt/rhino-launch-kernel-v1.0.0-linux-aarch64 \
  python -m pip install . --no-build-isolation -Cbuild.tool-args=-j2
bash run_wall_qwen35_openloop.sh --max-requests 1
```

Real execution rejects an old packed-Vision Python/native ABI before checkpoint
loading; successful validation is silent. `Vision Graph: entries=1` confirms
the retained cache for the usual image triple. A fresh `--max-requests 1
--torch-profile-dir DIR` run records that request including setup/BUILD; it
does not insert a warmup/repeat or certify whole-policy READY/parity.
Graph details are in `segments.json`, and
`meta.json` records the package/native identities and `vision_execution` mode.

The unified cold switch is `WALL_QWEN35_OPT` (default `1`). No per-stage CLI
flags are needed:

```bash
# Vision 1 + Language/Prefill 1 + Action 1
bash run_wall_qwen35_openloop.sh --max-requests 1 \
  --torch-profile-dir /tmp/qwen35-opt-profile

# Vision 3 + Language/Prefill 3 + Action 10 on this recorded episode
WALL_QWEN35_OPT=0 bash run_wall_qwen35_openloop.sh --max-requests 1 \
  --torch-profile-dir /tmp/qwen35-split-profile
```

Optimized Action maps real prefixes to fixed 64-row buckets (`64..384`),
retains up to six one-segment graphs, and refreshes padding visibility and
real RoPE outside capture. The runner checks cumulative replay counts and
records `action_prefix_bucket` per request. For performance tests, omit both
profiling-directory flags and reuse the same `--flow-noise` artifact. Validate
same-bucket length changes and A/B/A returns separately from cold startup;
more cached buckets do not mean more graph submissions per request.
See the [Action bucket validation receipt](wall_qwen35_action_bucket_validation.md)
for the bounded local lifecycle, numerical-difference and unprofiled timings;
it does not promote the model's Source-only status.

Optimized Prefill also uses the whole prefix bucket as one outer compute chunk:
the recorded episode uses 320 rows instead of `128 + 128 + 64`. This is distinct
from Graph segmentation. Gated DeltaNet keeps its internal 64-row recurrence.
For chunks above128, mutually exclusive Full Attention/GDN scratch lifetimes
are separated; persistent buffers and the hard co-resident SPM limit are unchanged.
One outer chunk lets the existing planner keep inter-layer hidden states in SPM.
The Wall-only cold override fails on insufficient memory rather than silently
splitting; generic Qwen3.5 and `WALL_QWEN35_OPT=0` keep their128-row ceiling.
Check the Prefill signature's chunk dimension against the bucket, finite consumed
KV/state outputs, and cross-bucket A/B/A replay when validating this path. Different
FP16 GEMM/SDPA/reduction geometry is not a bitwise-equivalence guarantee.

Both modes use FP16 Action projections/Euler with ACC32 GEMMs and one-time CPU
FP32 time/Ada precomputation. Disabling optimization changes Graph organization,
not precision; it does not restore the historical FP32 host path. The former
`--language-one-graph` and `--action-execution` options are removed.

Both modes include the [GDN padding safety fix](qwen35_gdn_padding_safety.md).
Old fixed-grid fill traces/predictions can contain overwritten live Q/K data;
regenerate a repaired 128-chunk reference before comparing chunk-merge numerics.

The switch overrides all six Graph/SDK budget environment values: enabled uses
32768 entries / 8 MiB command / 64 MiB instruction with SDK capacities
65536 / 16 MiB / 128 MiB; disabled uses 8192 / 4 / 32 with SDK 65536 / 8 / 64.
Generic non-Wall defaults are unchanged. Use a fresh process to change modes.

Count physical segments, not cache entries. Optimized Vision, Prefill and Action
require one physical segment per Graph; the split Action reuses one single-step
Graph ten times, and split Vision retains separate camera shapes. The historical
READY probe checked 3 versus 16 physical submissions, stable replay and
same-input output parity, excluding cold priming/BUILD. The current per-request
profiler includes cold work and does not perform that probe. Other input envelopes can produce
different conservative Prefill segment counts; the `3+3+10` check is for this
runner's recorded episode. Metadata records the switch, plan and effective budgets.
Stale Python/native packages fail before loading. Compare outputs with the same
`--flow-noise`; these controlled paths are not release-quality certifications.

The encoder retains per-image AllReduce boundaries inside the single Graph:
GEMMs are packed, each layer has three isolated attention calls, and its two
residual reductions each use three image spans. Changing ring geometry by
reducing all packed rows together can change FP16 rounding even with identical
partials. Generic single-image and temporal execution remain unchanged.
The Wall runtime also resets temporary SPM outside capture before Vision/Text
and after Text, preserving persistent state while preventing a previous Action
priming call's workspace from accumulating under the next packed Vision call.

The live commands use `sudo` by default for board access and source
`/mnt/nvme/miyaa/work/src/runtime/env.sh`. Their output includes reference-compatible NumPy
filenames, physical-unit metrics, exact-profile provenance, and retained-Graph
diagnostics. Before Python starts, the wrapper fixes the cold multi-handle
setting `RPU_FUSED_COEXIST_KEEP_PERSISTENT_GEN=1`. Every run exports the exact
`flow_noise.npy` it consumed. The default deterministic CPU seed schedule is
not bit-identical to the reference CUDA RNG stream, so device precision claims
must use `--flow-noise` with the same `[requests,32,26]` artifact on every
backend.

The checked-in 2026-09-01 accuracy report is reproduced by a fresh, unprofiled
full run with the captured Harrix BF16 CUDA noise:

```bash
bash run_wall_qwen35_openloop.sh \
  --flow-noise /mnt/nvme/miyaa/work/prof/harrix_qwen35_bf16_flow_noise_20260901.npy \
  --output-dir /mnt/nvme/miyaa/work/prof/wall_qwen35_accuracy_report_repro
sha256sum /mnt/nvme/miyaa/work/prof/wall_qwen35_accuracy_report_repro/{flow_noise,pred_concat}.npy
```

The expected hashes are `6b01140934037843ef2364a5da5dd864bf0ee7f27df3820ed1ff370bf866f5d3`
for `flow_noise.npy` and
`5fb358fbe7ea148b0e7374137fb4ad6cd44f77c9a228c8ab71d3dc706a4b6e3b`
for `pred_concat.npy`. The output directory must not already exist. The full
same-noise BF16/MXFP8/RPU evidence and FP64 aggregate metrics are in
`reports/wall_qwen35_accuracy_comparison_20260901.html` and its sibling JSON.

Torch profiling has one entry point: `--torch-profile-dir DIR`. It requests
CPU and `PrivateUse1` activities and exports each post-install inference request
as a separate `qwen35_generate_flow_action_batch_*.trace.json.gz`. Filenames
include the timestamp, PID, request index and nanosecond timestamp. Profile
directories retain mode 0700 and trace files mode 0600. After a sudo/root run
finishes (including a failed run), the shell wrapper assigns the selected Torch
profile directory and its immediate `qwen35_generate_flow_action_batch_*.trace.json.gz`
files to `hx:hx`. It preserves permissions and the inference exit status, without
recursively changing subdirectories or unrelated files. Direct Python execution
does not change ownership.
Shapes and source stacks are always enabled; memory events are disabled. A fresh profiler
is used for each request with `acc_events=True`, without accumulating previous
requests' events. The reference `generate_flow_action_batch` range and the
`wall_qwen35_preprocess`, `wall_qwen35_vision_text_prefill`,
`wall_qwen35_action_denoise_loop`, and `wall_qwen35_action_decoder` stage ranges
remain visible.

Image resize, normalization and patch packing remain on CPU for both Wall
source selections; receipts record `preprocess_implementation="cpu"` and no
preprocessing Graph cache. The separate RPU prototype has known numerical and
device-hang failures and is restricted to explicit standalone diagnostics.
Packed source embedding executes inside `rpu_wall_qwen35_vision`, while
`wall_qwen35_embedding` measures ID admission/upload and output allocation.
READY probes validate the live Vision, Prefill and Action caches; optional
preprocessing-cache accounting is diagnostic infrastructure only.

Wall host preparation should be measured from request entry until the base
model forward, including image preparation, cache restart, and the CPU FP16
pixel handoff. The runtime owns a bounded six-worker pool. Single-stage PIL BICUBIC
resizing overlaps text/M-RoPE preparation; eligible large RGB images use two
output bands with full-source filter halos and exact binary vertical sample
coordinates; integer-scale wrist images use two merge-aligned bands. Other dimensions retain the whole-image resize. The admitted
batch-one image M-RoPE path also avoids generic per-group Torch dispatch while
preserving HF rope_deltas; custom position methods retain their reference path.
Cold admission of the atomic action suffix permits one tokenizer call, with
all 32 suffix IDs checked on every request; other tokenizer configurations
retain both reference calls. Batch-one IDs are materialized directly as int64.
Runtime pixel packing emits the same FP16 values previously obtained by the
FP32-to-FP16 handoff, using a fixed per-byte conversion table; standalone input
preparation still defaults to FP32. Resizing and packing run in the same worker job; eligible bands end on complete
32-pixel merge rows and write disjoint slices of one fresh Torch-owned output
in the reference order, without intermediate patch buffers or concatenation.
Only immutable byte conversions, grid-position templates and the fixed
system/camera token scaffold are precomputed. Atomic special-token, NFC and
identity-postprocessor guards admit the scaffold split; dynamic instructions
and state are always encoded live with the original Rust batch encoder.
No observation, dynamic instruction/state or output is cached. The exact admitted Torchvision
configuration uses equivalent FP32 normalization and patch packing. Every
request waits for its image work; images, tokens and outputs are not cached.
Other processor configurations retain their reference image implementation.

The first Wall prefix retains full in-place cache clearing, including after
a failed prefix. Subsequent complete-prefix calls restart metadata without clearing
DDR: native position-zero multi-token prefill initializes GDN/conv state in
SPM and inserts current KV before attention. General Qwen3_5Cache.reset()
still clears all cache tensors in place. Validate this optimization against
the clearing path with changed inputs, long/short prefixes, poisoned stale
cache contents, and retained Graph replay. Profiler traces remain diagnostic;
report the full host boundary and end-to-end timing with profiling disabled.

There is no automatic unprofiled warmup or identical-repeat READY probe.
Explicit `policy.to("rpu")` installation is outside the Torch trace, but lazy
first-request setup and Graph BUILD are included. Later requests may BUILD
when their signature changes. A trace is diagnostic evidence, not a frozen
READY or numerical-parity claim; `meta.json` keeps the per-request artifact
manifest and does not report READY admission. Historical exact-repeat
measurements remain in the
[Wall Qwen3.5 READY-profile assessment](wall_qwen35_ready_profile_assessment.md).
The old `--torch-profile`, `--torch-profile-output`,
`--torch-profile-record-shapes`, `--torch-profile-memory`, and
`--torch-profile-with-stack` flags are removed from this Wall runner.

`--hw-perf-dir DIR` is the sole hardware-trace enable/destination option and
enables r4 device tracing before policy installation. The former `--hw-perf`
and `--hw-perf-output` options are removed. The wrapper passes
`LKN_RPU_FREQ_MHZ` through sudo (default 800 MHz) and bounds the number of
segment JSON files with `--hw-perf-max-dumps` (default 32). Filenames include a
timestamp, PID, BUILD/REPLAY/oneshot phase, and segment index. Use the
`*_replay_segN.json` files in Perfetto and inspect every segment belonging to
the inference region. r4 Release traces are intentionally redacted.
The timestamp is the session start in the process's local timezone, shared by
all dumps; it is not each file's write time. Earlier native builds used UTC
(eight hours behind Asia/Shanghai). Rebuild/reinstall the native extension to
use local names. Existing filenames and JSON event timing remain unchanged.

Wall's Graph labels are consistently `rpu_wall_qwen35_vision`,
`rpu_wall_qwen35_prefill` and `rpu_wall_qwen35_action` in both OPT modes. They
appear in hardware filenames and Graph capture ranges/BUILD/REPLAY logs;
`fp16_one_graph` versus `fp16_steps` remains in execution metadata, not the
stage name. Generic Qwen3.5 keeps its `qwen3_5_vision` label. This is a Python
adapter naming change: install the matching Python sources and start a fresh
process; the native ABI, compute and Graph topology are unchanged. Existing
trace files and their recorded provenance are not renamed.

Both directory options can be used together, or independently. Omitting a
directory leaves that profiler disabled; the wrapper also accepts
`TORCH_PROFILE_DIR` and `HW_PERF_DIR` environment equivalents. No other
profiling enable/output/shapes/memory/stack environment overrides are read.
Destinations are validated before checkpoint loading or RPU initialization,
and existing directories can be reused without overwriting trace files.
Neither profiler can be combined with `--check`. Keep these sensitive traces
outside the repository: they can contain application shapes, source paths and
operation metadata. Both profilers perturb latency; rerun without profiling
for final latency measurements.

For the downloaded parcel-sorting episode, use the dedicated launcher:

```bash
bash run_wall_qwen35_shunfeng_openloop.sh --check
bash run_wall_qwen35_shunfeng_openloop.sh
bash run_wall_qwen35_shunfeng_openloop.sh --max-requests 4 \
  --torch-profile-dir /mnt/nvme/miyaa/work/prof/shunfeng_torch_profile \
  --hw-perf-dir /mnt/nvme/miyaa/work/prof/shunfeng_hwperf
```

Profiling is off by default; `--torch-profile-dir` and `--hw-perf-dir` each
enable only their own profiler. Both directories are handed back to the caller
after the run.

This launcher reuses `run_wall_qwen35_openloop.sh` with
`--evaluation-protocol sorting_raw_future`. It shares
`scripts/shunfeng_profile.sh` with `start_server_shunfeng.sh`: the CES v1010
`qwen35_2B_v1010_midtrain_30k` checkpoint, eight flow steps, the same RPU
switches, and the same installed rpu_ops library, Launch library and operator
asset. It differs from the service only where the protocol requires: no RTC,
the episode's own task text, the runtime's non-RTC Graph/SDK budgets, and
Graphs built on first use. Its local default is the 2026-09-24 Fuzhou episode
ending `22_42_56` under `/mnt/nvme/miyaa/work/dataset`. The original ten
recording files are unchanged; `download_manifest.json` records their remote
checksums. `openloop_meta.json` contains frozen per-frame metadata brackets
and source/configuration checksums. The selected recording has collector
`silver`, direction `r2l`, quality `good` (the reference v5 mapping of an
unrated sample), action mode `latest`, and control mode `model-base`; speed is
omitted because the original scenario attributes are absent. The fixed task
comes from `sources_heldout.yml`; no detailed event caption is fabricated.

The sorting protocol evaluates the full raw episode with one request per
checkpoint horizon. Observation/video/state use anchor `t`; prediction row
`j` is compared with recorded master frame `t+1+j`, following the frozen
Dataset-V2 future-action window. The final chunk is clipped to available GT,
so a 1,783-frame H16 recording gives 112 requests and 1,782 evaluated frames.
This is raw-frame plain open-loop: it does not apply the training static-frame
filter, RTC ground-truth prefix conditioning, or the multi-noise K sweep.
The annotated-event protocol retains its historical same-frame GT alignment.
H16's system embodiment text is read from the effective checkpoint mapping
(`X2 EX001 Desktop`); H32 retains its original text. Prompt frequency is the
frozen `x2_normal=32HZ`, independently of MP4's 20 FPS encoding rate. Media
duration must not be presented as sensor timestamp duration.

Real sorting runs hold the canonical cooperative board lease and wait for
other processes' `/dev/rpu` or `/dev/mem` FDs and mappings to disappear, both
before native backend import and before policy installation. They do not
terminate other board owners. `--check` does not acquire the device lease or
run inference; use the documented non-sudo host check above.

The output directory contains `run.log`, `report.json`, `meta.json`,
`segments.json`, predictions, GT, frame indices, common flow noise and a plot.
The prediction/GT/time arrays and `segments.json` are written when the run
ends, including a run that fails partway (it writes the requests it completed),
so the per-request stdout line is the only progress signal while it runs.
The Chinese report prints position and gripper MAE in original recording
units, rotation geodesic error in degrees, installation and first-request
times, and mean/P50/P95 plus requests/s and generated action rows/s. It reports
all requests and a separately identified Graph-REPLAY subset, excluding every
request that introduces a new signature or capture. Request timing includes
host preprocessing and synchronous public-policy output materialization;
video decoding, GT comparison, logging and artifact writes are outside it.
There is no separate declared performance warmup; the REPLAY subset is local
diagnostic evidence. Profiling-enabled timings are explicitly marked.
Offline action error is not closed-loop sorting success or a backend parity
certificate. The checkpoint remains Source-only controlled evaluation.

Generate a standalone, local HTML dashboard from an existing completed run:

```bash
python examples/wall_openloop_html.py \
  --run-dir /path/to/completed/openloop-run \
  --output /path/to/local/openloop_report.html
```

This board-free exporter reads saved arrays and reports; it does not load the
checkpoint or run inference. The HTML includes 14 absolute action channels
with recorded-master GT, errors and per-channel statistics, all 26 physical
relative action output channels, request latency and error charts, and Graph
lifecycle summaries. Relative 6D rotation channels are not Euler angles;
the relative output has no stored 26D GT, and masked channels are identified.
Charts use recorded frame indices, clip the last chunk to available GT, and
retain gaps between annotated events. The self-contained page works offline
with action selection, zoom, hover values and range controls; it also embeds
the existing Matplotlib plot when available. Existing HTML outputs require
`--force` to overwrite. Keep generated dashboards outside the repository:
they contain application trajectories and local run metadata.

The Pi0.5 `batch_file` is not bundled. Produce it with the checkpoint-compatible
LeRobot policy preprocessing pipeline, then save the tensor dictionary with
`torch.save`. At minimum it contains one batched image tensor for every key in
the checkpoint's `image_features` configuration, plus
`observation.language.tokens` and `observation.language.attention_mask`; the
preprocessing pipeline may retain other profile-owned fields. Camera names,
resolution, and token length are profile-owned; take them from the
checkpoint/configuration rather than copying another profile's shapes.

The GR00T entry similarly expects a caller-produced tensor mapping. Its
`input_ids`, `attention_mask`, `pixel_values`, `image_grid_thw`, and `state`
must come from the checkpoint-compatible preprocessing pipeline. The NavDP
component entry requires a caller-pinned path-to-SHA256 JSON manifest plus a
tensor mapping containing `goal_embed [1,1,384]` and
`rgbd_embed [1,32,384]`. These files are inputs, not model assets distributed
by RhinoForge.

Qwen3.5 Vision rejects execution by default before loading model weights in the
public example and before creating its Vision handle or transforming Vision
weights in the shared adapter. For controlled evaluation only, explicitly set
the gate before starting a fresh process:

```bash
QWEN3_5_VISION_ALLOW_NUMERIC_BLOCKED=1 \
  python examples/run_model.py --config examples/configs/qwen3_5_vision_2b.toml
```

This does not waive the failed official real-image numerical gate or enable
video. The Wall Qwen3.5 CLI has the same fail-closed controlled-evaluation
principle through its dedicated flag; it does not use the full runner or claim
that its pending board gates pass. The Qwen3-VL 32B template retains an explicit
opt-in only to reproduce its known hard Graph failure; it is not a passing
hard-gate or runnable-support claim. LingBot2 and InternVLA/NavDP templates
contain explicit source-only or controlled-evaluation acknowledgements.
Removing a gate must fail
rather than fall back to an ordinary profile. G0.5
has no stable standalone public policy constructor: its example validates the
configuration and then stops with the exact integration step for the official
model repository. A successful `--check-config` for any of these entries
validates configuration structure only; it does not promote the support state.

## Complete TOML runner

Every runnable target has one TOML under `examples/configs/`. The same file
contains model/request fields, common runtime settings, Torch profile, hardware
profile, and every applicable `rpu_execution` stage. The complete field and
ownership map is in
[Runtime configuration](runtime_config.md#toml-parameter-catalog).

For example, start from `examples/configs/qwen3_0_6b.toml`:

```bash
python examples/run_model.py --list-targets
python examples/run_model.py \
  --config examples/configs/qwen3_0_6b.toml \
  --check-config
python examples/run_model.py \
  --config examples/configs/qwen3_0_6b.toml
```

The configuration combines runtime environment, per-handle execution planning,
model input, and Torch profiling:

```toml
[runner]
target = "causal_lm"

[runner.env]
RPU_LOG_LEVEL = 3
RPU_WARMUP = 1

[runner.torch_profile]
enabled = false
output = "profiles/torch.json"
record_shapes = false
profile_memory = false
with_stack = false

[runner.hw_perf]
enabled = false
output_dir = "profiles/rpu_hwperf"
max_dumps = 32
```

The remaining `[model]`, `[generation]`, or `[request]` tables are consumed by
the selected direct example. Only variables documented in
[Runtime configuration](runtime_config.md) are accepted under `[runner.env]`.
Boolean TOML values become portable `1`/`0` environment values. The runner
applies them before importing `torch` or `rpu_backend`; run one model/profile
per process. Credential variables, unrelated process-loader variables, and
`RPU_KERNEL_LIB_PATH` are rejected from TOML; set the approved Rhino Launch
library and combined operator asset in the deployment environment.
Variables under the Runtime configuration page's **Diagnostic-only inventory**
are also rejected; a developer must opt into one explicitly in the shell and
review any resulting local artifacts before sharing them.

Per-handle execution planning belongs in the top-level table:

```toml
[rpu_execution.prefill]
chunk_size = "auto"
padding_budget = 64
```

The comprehensive runner validates and forwards this table to the existing
model entry point. The accepted stages are:

| Target | Accepted `rpu_execution` stages |
|---|---|
| `causal_lm`, `qwen3_5_text`, `qwen3_5_vision` | `prefill` |
| `gemma4` | `prefill` (`chunk_size` only) |
| `qwen3_vl` | `prefill`, `vision` |
| `dinov3`, `siglip` | `vision` |
| `pi05`, `wall_oss`, `gr00t` | `prefill`, `vision`, `action` |
| `rhinovla` | Declared by the trusted runtime factory and checked by its capability handshake |
| `hy_embodied`, `lingbot2`, `g05`, `internvla_navdp` | None; a non-empty table is rejected |

Except for Gemma4's narrower row, `prefill` accepts `chunk_size`,
`padding_rows`, and `padding_budget`; `vision` and `action` accept
`chunk_size`. The public loader remains the authoritative profile-envelope
check and rejects unsupported values before RPU installation.

## Torch profile

Set `[runner.torch_profile].enabled = true` to export one Chrome trace for the
whole command. CPU and `PrivateUse1` activities are requested when the
installed PyTorch exposes both. The trace includes model initialization as well
as inference; filter for `rpu::` and named graph ranges when investigating the
device path.

`record_shapes`, `profile_memory`, and `with_stack` all default to `false`.
Enable them individually only when needed: shapes, allocation events, stack
frames, and source paths add application detail to the trace.

Open the JSON in Perfetto or another Chrome-trace viewer. Profiling adds
overhead, so use a profiler-disabled run for latency measurement.

## RPU hardware profile

Set `[runner.hw_perf].enabled = true` only with an r4 Rhino Launch build that
provides the hardware trace API. The output directory may already exist; each
session writes non-overwriting `rpu_hwperf_*.json` filenames. Configuration
validation accepts this table without initializing the device. At execution,
the runner fails clearly if the installed RhinoForge extension predates the
integration. The context is entered before the model target and resets live
Graph batches both when enabling and disabling collection.

## Debugging an incorrect or unstable run

Debug correctness before collecting performance traces. Keep one immutable
run record containing the checkpoint/configuration hashes, TOML, input tensors,
execution settings, and dependency versions. For a stochastic policy, sample
the initial noise or other random state once and clone that exact tensor into
the CPU and RPU paths; two successive RNG calls are different inputs.

Use the smallest public checks that distinguish the failure:

1. Compare the first call with a repeated call of the same signature. A
   repeat-only change points first to Graph lifecycle, persistent SPM, or DMA
   address ownership.
2. Retain the first output, run a different input of the same shape, and verify
   that the retained bytes and storage remain independent.
3. Inspect `GraphCache.snapshot()`, `cache_invariant_ok()`,
   `debug_bucket_counts()`, and `explain_miss(signature)` before changing the
   capture path. A clean log alone does not prove BUILD followed by REPLAY.
4. Isolate the first divergent public component or operator and compare its
   shapes, dtypes, layouts, and value against the same CPU input before
   debugging the full model.
5. Increase `torch.rpu.set_debug_level(...)` only as needed. Use
   `torch.rpu.spm_alloc_dump("label")` for allocator summaries and
   debug-tensor export only for a controlled local comparison.

Debug exports can contain weights, user-derived inputs, and activations. Keep
them outside the repository, clear them after the investigation, and share a
sanitized summary rather than the raw tensors. Once correctness and replay are
stable, rerun in a fresh process with only the profiler needed for the measured
question.

The exact Wall Qwen3.5 language source campaign has an independent CPU FP32
anchor, prefix/decode A/B/A checks, per-layer localization, retained-Graph
proof, and replay-plan source coverage. See
[Wall Qwen3.5 language source integration validation](language_source_integration.md).

## What a release-quality model check still needs

For a support claim, bind all results to the same source commit, Rhino Launch
package, combined operator asset, checkpoint revision, input envelope, TOML,
and output hashes. Compare against a CPU or approved golden result, exercise
prefill and decode or the complete policy call, repeat after warmup, and verify
the applicable graph lifecycle. Record any unrun gate as pending rather than
inferring it from a smoke run. Use the independent hard semantic, same-dtype
parity, FP32-anchor, and representative task gates in
[Model validation policy](validation_policy.md); a single worst-row cosine is
diagnostic evidence, not a repository-wide product verdict.
