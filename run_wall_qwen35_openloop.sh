#!/usr/bin/env bash
set -Eeuo pipefail
umask 077

SCRIPT_DIR="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd -P)"
ENV_SH="${ENV_SH:-/mnt/nvme/miyaa/work/src/runtime/env.sh}"
DATASET_DIR="${DATASET_DIR:-/mnt/nvme/miyaa/work/dataset/20260122-day-put_spoon_to_bowl@MASTER_SLAVE_MODE@2026_01_22_18_19_18}"
CHECKPOINT_PATH="${CHECKPOINT_PATH:-/mnt/nvme/miyaa/work/ckpt/qwen35_2B_2606mid-v0929-all-direction/1_76693/}"
# Preserve explicit caller choices even if ENV_SH supplies different defaults.
# Resolve the repository runtime only after sourcing the environment below.
WALL_INPUT_RPU_OPS_ROOT="${RPU_OPS_ROOT:-}"
WALL_INPUT_KERNEL_LIB_PATH="${RPU_KERNEL_LIB_PATH:-}"
WALL_INPUT_LAUNCH_LIB_DIR="${RHINO_LAUNCH_LIB_DIR:-}"
WALL_INPUT_LD_LIBRARY_PATH="${LD_LIBRARY_PATH:-}"
WALL_INPUT_RPU_OPS_LIBRARY="${RPU_OPS_LIBRARY:-}"
RPU_SOURCE_OPS="${RPU_SOURCE_OPS-1}"
WALL_INPUT_PYTHONPATH="${PYTHONPATH:-}"
INSTRUCTION_SOURCE="${INSTRUCTION_SOURCE:-distribute}"
EVALUATION_PROTOCOL="${EVALUATION_PROTOCOL:-annotated_events}"
ROBOT_ID="${ROBOT_ID:-10070}"
NORM_KEY="${NORM_KEY:-x2_normal}"
NUM_INFERENCE_STEPS="${NUM_INFERENCE_STEPS:-auto}"
MAX_REQUESTS="${MAX_REQUESTS:-${MAX_EVENTS:-0}}"
NOISE_SEED="${NOISE_SEED:-${SEED:-3407}}"
FLOW_NOISE="${FLOW_NOISE:-}"
WALL_QWEN35_OPT="${WALL_QWEN35_OPT-1}"
RUN_WITH_SUDO="${RUN_WITH_SUDO:-1}"
TORCH_PROFILE_DIR="${TORCH_PROFILE_DIR:-}"
HW_PERF_DIR="${HW_PERF_DIR:-}"
HW_PERF_MAX_DUMPS="${HW_PERF_MAX_DUMPS:-32}"
LKN_RPU_FREQ_MHZ="${LKN_RPU_FREQ_MHZ:-800}"
WALL_FUSED_SILU_MUL="${RPU_QWEN35_WALL_FUSED_SILU_MUL:-0}"
WALL_PREREDUCE_RESIDUAL_GATE="${RPU_QWEN35_WALL_PREREDUCE_RESIDUAL_GATE:-0}"
WALL_LANG_FUSION="${RPU_QWEN35_LANG_FUSION:-$RPU_SOURCE_OPS}"
WALL_ACTION_FUSION="${RPU_QWEN35_ACTION_FUSION:-$RPU_SOURCE_OPS}"
WALL_VISION_FUSION="${RPU_QWEN35_VISION_FUSION:-$RPU_SOURCE_OPS}"
WALL_DEFERRED_GRAPHS="${RPU_WALL_QWEN35_DEFERRED_GRAPHS:-0}"
WALL_ACTION_PRECISION="${RPU_WALL_QWEN35_ACTION_PRECISION:-fp16}"
WALL_ACTION_MXINT8_VERIFY="${RPU_WALL_QWEN35_ACTION_MXINT8_VERIFY:-0}"
# Empty defaults to fp16 (decoupled from Action precision).
WALL_VISION_PRECISION="${RPU_WALL_QWEN35_VISION_PRECISION:-}"
WALL_VISION_MXINT8_VERIFY="${RPU_WALL_QWEN35_VISION_MXINT8_VERIFY:-0}"
WALL_VISION_FP8_VERIFY="${RPU_WALL_QWEN35_VISION_FP8_VERIFY:-0}"
WALL_LANG_PRECISION="${RPU_WALL_QWEN35_LANG_PRECISION:-fp16}"
WALL_LANG_FP8_VERIFY="${RPU_WALL_QWEN35_LANG_FP8_VERIFY:-0}"
WALL_ACTION_SPM_W="${RPU_WALL_QWEN35_ACTION_SPM_W:-0}"
WALL_MXINT8_STRICT="${RPU_WALL_QWEN35_MXINT8_STRICT:-0}"
# Empty keeps the runtime's own budget (one packed signature). A profile whose
# Vision Graph carries the packed embedding needs one entry per prefix bucket.
VISION_GRAPH_MAX_ENTRIES="${QWEN3_5_VISION_GRAPH_MAX_ENTRIES:-}"
RUN_ID="${RUN_ID:-$(date +%Y%m%d_%H%M%S)_$$}"
OUTPUT_DIR="${OUTPUT_DIR:-/mnt/nvme/miyaa/work/prof/wall_qwen35_openloop_${RUN_ID}}"

usage() {
    cat <<'EOF'
Usage:
  bash run_wall_qwen35_openloop.sh [OPTIONS]

Run the exact Wall Qwen3.5 checkpoint on the recorded open-loop episode. The
script mirrors the checkpoint-matched Harrix reference: it splits annotated
events using the checkpoint action horizon, never crosses an event boundary, samples the three
camera frames at each chunk start, and compares decoded RPU predictions with
the recorded master-arm absolute trajectory. It never commands a robot.

WALL_QWEN35_OPT=1 (default): Vision 1 + Language/Prefill 1 + Action 1 Graph.
It also enables padded on-device embedding and caching allocation for the
live Wall policy. Source packed embedding runs inside the Vision Graph.
H16 requires optimized execution and a matching rows/range-capable source SDK.
WALL_QWEN35_OPT=0 (H32 only): Vision 3 + Language/Prefill 3 + Action 10 Graphs on this episode.
It retains the legacy embedding path and leaves allocator selection unchanged.
RPU_SOURCE_OPS=1 (default): source kernels for Vision, Language Prefill and
Action, including Action Prefix copy. RPU_SOURCE_OPS=0 (H32 only): reference
kernels throughout. Source selection is independent of WALL_QWEN35_OPT for H32.
Image resize, normalization and patch packing remain on CPU in both arms.
Source Language Prefill uses the conv/GDR fusion by default. Set
RPU_QWEN35_LANG_FUSION=0 for the unfused comparison arm. Source Action uses
the fused gate/up, q/k/v/gate and down/o programs by default; set
RPU_QWEN35_ACTION_FUSION=0 for the unfused (bit-identical) comparison arm.
Source Vision uses fused q/k/v+RoPE, in-place SPM attention, fc1+GELU and
eligible reduce+LayerNorm programs by default; set RPU_QWEN35_VISION_FUSION=0 for the unfused
(bit-identical) comparison arm.
Both arms use FP16 Action I/O/Euler with FP32 GEMM accumulation; time/Ada
conditioning remains a one-time CPU FP32 precompute. Optimized Prefill requires
one outer chunk per 64..384-row prefix bucket; native SPM admission rejects a
smaller plan before Graph capture. Buckets 320 and 384 use the same whole-bucket
path, retaining one Graph and the internal 64-row Gated DeltaNet recurrence.
Packed Vision retains three isolated
attentions per layer. Changing chunk/GEMM/reduction geometry can change FP16 rounding.
The switch owns all six Graph/SDK budget settings, overriding individual values:
  enabled: 32768 / 8 / 64 MiB, SDK 65536 / 16 / 128 MiB;
  disabled: 8192 / 4 / 32 MiB, SDK 65536 / 8 / 64 MiB.
Start a fresh process to switch. Rebuild/reinstall the matching Python/native
package after source changes: python -m pip install . --no-build-isolation
The runner rejects stale packages before weight loading. This remains a
controlled evaluation, not a numerical/task-quality support certification.

Options:
      --dataset-dir PATH       Recorded flat episode directory.
      --checkpoint PATH        Exact Wall Qwen3.5 checkpoint directory.
      --output-dir PATH        Fresh output directory (default:
                               /mnt/nvme/miyaa/work/prof/wall_qwen35_openloop_RUN_ID).
      --instruction-source KEY Event captions in instruction.json
                               (default: distribute).
      --evaluation-protocol P  annotated_events (default) or sorting_raw_future;
                               sorting reads openloop_meta.json and future GT.
      --robot-id ID            Dataset-V2 embodiment ID (default: 10070).
      --norm-key KEY           Checkpoint normalizer key (fixed: x2_normal).
      --inference-steps N      Cold Euler count: 1..10 (default: runtime profile).
      --max-requests N         Run at most N chunks; 0 runs all (default: 0).
      --max-events N           Reference-compatible alias for --max-requests.
      --noise-seed N           Base for the deterministic per-request seed
                               schedule (base + request index; default: 3407).
      --flow-noise PATH        Common FP32 .npy noise [requests,horizon,26]; bypasses
                               --noise-seed and is copied into the run output.
      --torch-profile-dir DIR  Enable CPU + PrivateUse1 profiling: one separate
                               *.trace.json.gz per inference request, including
                               first-request setup/BUILD (no extra warmup).
                               Shapes and stacks on; memory events off.
                               After the run, root-written profiles go to hx:hx.
      --hw-perf-dir DIR        Enable r4 hardware kernel/DMA Chrome traces.
                               Filenames carry
                               timestamp, PID, phase, and segment index.
      --hw-perf-max-dumps N    Maximum segment trace files (default: 32).
      --check                  Validate checkpoint, data, videos, mappings, and
                               every real prompt prefix without RPU execution.
      --dry-run                Alias for --check.
      --sudo                   Run through sudo (default).
      --no-sudo                Run as the current user.
  -h, --help                   Show this help.

Environment overrides:
  ENV_SH, DATASET_DIR, CHECKPOINT_PATH, OUTPUT_DIR, INSTRUCTION_SOURCE, ROBOT_ID,
  NORM_KEY, NUM_INFERENCE_STEPS, MAX_REQUESTS/MAX_EVENTS, NOISE_SEED/SEED,
  FLOW_NOISE, WALL_QWEN35_OPT (default 1; set 0 for 3+3+10),
  RUN_WITH_SUDO, TORCH_PROFILE_DIR, HW_PERF_DIR, HW_PERF_MAX_DUMPS,
  LKN_RPU_FREQ_MHZ,
  RPU_QWEN35_WALL_FUSED_SILU_MUL, RPU_QWEN35_WALL_PREREDUCE_RESIDUAL_GATE,
  RPU_QWEN35_LANG_FUSION (default follows RPU_SOURCE_OPS; 0=unfused,
                        1=conv/GDR diagnostic fusion),
  RPU_QWEN35_ACTION_FUSION (default follows RPU_SOURCE_OPS; 0=unfused,
                        1=fused Action programs),
  RPU_QWEN35_VISION_FUSION (default follows RPU_SOURCE_OPS; 0=unfused,
                        1=fused Vision programs),
  RPU_WALL_QWEN35_DEFERRED_GRAPHS (default 0; 1 overlaps the next stage's host
                        preparation with the running Graph),
  RPU_WALL_QWEN35_ACTION_PRECISION (fp16 default; mxint8 = MXINT8 W8A16 Action
                        GEMMs quantized on the device at startup, needs Action
                        fusion), RPU_WALL_QWEN35_ACTION_MXINT8_VERIFY (0 default;
                        1 checks the device-quantized weights against the CPU),
  RPU_WALL_QWEN35_VISION_PRECISION (fp16 default, or empty to follow the
                        Action precision; mxint8 = MXINT8 W8A16 vision tower
                        GEMMs, needs Vision fusion), plus
                        RPU_WALL_QWEN35_VISION_MXINT8_VERIFY (0 default);
                        the language prefill GEMMs always run FP16,
  QWEN3_5_VISION_GRAPH_MAX_ENTRIES (default: the runtime's own budget; raise it
                        when one Vision signature per prefix bucket is retained),
  RPU_OPS_ROOT (default: ../rpu_ops beside this script),
  RPU_KERNEL_LIB_PATH (default: RPU_OPS_ROOT/runtime/rhinoOpLib_rhinoforge_v1.0.0.ref),
  RHINO_LAUNCH_LIB_DIR (default: RPU_OPS_ROOT/runtime/launch/lib),
  RPU_SOURCE_OPS (0=reference, 1=Vision+Language+Action source; default 1),
  RPU_OPS_LIBRARY, PYTHONPATH, RUN_ID.
Runtime path precedence: explicit caller override, ENV_SH, repository default.
The REF sidecar and Launch shared library must exist; no legacy path fallback.

Examples:
  RPU_SOURCE_OPS=0 bash run_wall_qwen35_openloop.sh --max-requests 1
  WALL_QWEN35_OPT=0 bash run_wall_qwen35_openloop.sh --max-requests 1
  bash run_wall_qwen35_openloop.sh --check
  bash run_wall_qwen35_openloop.sh --max-requests 1
  bash run_wall_qwen35_openloop.sh --max-requests 1 \
    --torch-profile-dir /mnt/nvme/miyaa/work/prof/wall_qwen35_torch_profile
  bash run_wall_qwen35_openloop.sh --max-requests 1 \
    --hw-perf-dir /mnt/nvme/miyaa/work/prof/wall_qwen35_hwperf
  bash run_wall_qwen35_openloop.sh --max-events 1 \
    --torch-profile-dir /mnt/nvme/miyaa/work/prof/wall_qwen35-openloop-profile
  bash run_wall_qwen35_openloop.sh \
    --flow-noise /mnt/nvme/miyaa/work/prof/harrix_qwen35_bf16_flow_noise_20260901.npy \
    --output-dir /mnt/nvme/miyaa/work/prof/wall_qwen35_accuracy_report_repro
  bash run_wall_qwen35_openloop.sh
EOF
}

fatal() {
    printf '[wall-qwen35-openloop] FATAL: %s\n' "$*" >&2
    exit 2
}

require_value() {
    [[ -n "${2:-}" ]] || fatal "$1 requires a value"
}

normalize_bool() {
    local output_name="$1"
    local setting_name="$2"
    local value="$3"
    case "${value,,}" in
        1|true|yes|on) printf -v "$output_name" '%s' 1 ;;
        0|false|no|off) printf -v "$output_name" '%s' 0 ;;
        *) fatal "$setting_name must be boolean: $value" ;;
    esac
}

check_only=0
while (($#)); do
    case "$1" in
        -h|--help)
            usage
            exit 0
            ;;
        --dataset-dir)
            require_value "$1" "${2:-}"
            DATASET_DIR="$2"
            shift 2
            ;;
        --dataset-dir=*)
            DATASET_DIR="${1#*=}"
            shift
            ;;
        --checkpoint)
            require_value "$1" "${2:-}"
            CHECKPOINT_PATH="$2"
            shift 2
            ;;
        --checkpoint=*)
            CHECKPOINT_PATH="${1#*=}"
            shift
            ;;
        --output-dir)
            require_value "$1" "${2:-}"
            OUTPUT_DIR="$2"
            shift 2
            ;;
        --output-dir=*)
            OUTPUT_DIR="${1#*=}"
            shift
            ;;
        --instruction-source)
            require_value "$1" "${2:-}"
            INSTRUCTION_SOURCE="$2"
            shift 2
            ;;
        --instruction-source=*)
            INSTRUCTION_SOURCE="${1#*=}"
            shift
            ;;
        --evaluation-protocol)
            require_value "$1" "${2:-}"
            EVALUATION_PROTOCOL="$2"
            shift 2
            ;;
        --evaluation-protocol=*)
            EVALUATION_PROTOCOL="${1#*=}"
            shift
            ;;
        --robot-id)
            require_value "$1" "${2:-}"
            ROBOT_ID="$2"
            shift 2
            ;;
        --robot-id=*)
            ROBOT_ID="${1#*=}"
            shift
            ;;
        --norm-key)
            require_value "$1" "${2:-}"
            NORM_KEY="$2"
            shift 2
            ;;
        --norm-key=*)
            NORM_KEY="${1#*=}"
            shift
            ;;
        --inference-steps)
            require_value "$1" "${2:-}"
            NUM_INFERENCE_STEPS="$2"
            shift 2
            ;;
        --inference-steps=*)
            NUM_INFERENCE_STEPS="${1#*=}"
            shift
            ;;
        --max-requests|--max-events)
            require_value "$1" "${2:-}"
            MAX_REQUESTS="$2"
            shift 2
            ;;
        --max-requests=*|--max-events=*)
            MAX_REQUESTS="${1#*=}"
            shift
            ;;
        --noise-seed)
            require_value "$1" "${2:-}"
            NOISE_SEED="$2"
            shift 2
            ;;
        --noise-seed=*)
            NOISE_SEED="${1#*=}"
            shift
            ;;
        --flow-noise)
            require_value "$1" "${2:-}"
            FLOW_NOISE="$2"
            shift 2
            ;;
        --flow-noise=*)
            FLOW_NOISE="${1#*=}"
            [[ -n "$FLOW_NOISE" ]] || fatal "--flow-noise requires a value"
            shift
            ;;
        --torch-profile-dir)
            require_value "$1" "${2:-}"
            [[ "$2" != --* ]] || fatal "$1 requires a directory value"
            TORCH_PROFILE_DIR="$2"
            shift 2
            ;;
        --torch-profile-dir=*)
            TORCH_PROFILE_DIR="${1#*=}"
            [[ -n "$TORCH_PROFILE_DIR" ]] \
                || fatal "--torch-profile-dir requires a value"
            shift
            ;;
        --hw-perf-dir)
            require_value "$1" "${2:-}"
            [[ "$2" != --* ]] || fatal "$1 requires a directory value"
            HW_PERF_DIR="$2"
            shift 2
            ;;
        --hw-perf-dir=*)
            HW_PERF_DIR="${1#*=}"
            [[ -n "$HW_PERF_DIR" ]] \
                || fatal "--hw-perf-dir requires a value"
            shift
            ;;
        --hw-perf-max-dumps)
            require_value "$1" "${2:-}"
            HW_PERF_MAX_DUMPS="$2"
            shift 2
            ;;
        --hw-perf-max-dumps=*)
            HW_PERF_MAX_DUMPS="${1#*=}"
            shift
            ;;
        --check|--dry-run)
            check_only=1
            shift
            ;;
        --sudo)
            RUN_WITH_SUDO=1
            shift
            ;;
        --no-sudo)
            RUN_WITH_SUDO=0
            shift
            ;;
        --*) fatal "unknown option: $1" ;;
        *) fatal "unexpected positional argument: $1" ;;
    esac
done

normalize_bool WALL_QWEN35_OPT WALL_QWEN35_OPT "$WALL_QWEN35_OPT"
[[ "$RPU_SOURCE_OPS" == 0 || "$RPU_SOURCE_OPS" == 1 ]] \
    || fatal "RPU_SOURCE_OPS must be 0 or 1: $RPU_SOURCE_OPS"
# One cold preset owns every Graph/SDK budget. Do not inherit stale per-stage
# overrides from a previous experiment. Keep in sync with wall_qwen35/execution.py.
SDK_MAX_BATCH_ENTRIES=65536
if ((WALL_QWEN35_OPT)); then
    GRAPH_MAX_SEGMENT_ENTRIES=32768
    GRAPH_MAX_SEGMENT_COMMAND_MB=8
    GRAPH_MAX_SEGMENT_INSTRUCTION_MB=64
    SDK_KD_BUF_MB=16
    SDK_INSTR_BUF_MB=128
    GRAPH_PLAN='1+1+1 (Vision+Prefill+Action)'
else
    GRAPH_MAX_SEGMENT_ENTRIES=8192
    GRAPH_MAX_SEGMENT_COMMAND_MB=4
    GRAPH_MAX_SEGMENT_INSTRUCTION_MB=32
    SDK_KD_BUF_MB=8
    SDK_INSTR_BUF_MB=64
    GRAPH_PLAN='3+3+10 (Vision+Prefill+Action)'
fi
[[ "$MAX_REQUESTS" =~ ^[0-9]+$ ]] \
    || fatal "--max-requests must be a non-negative integer: $MAX_REQUESTS"
[[ "$NOISE_SEED" =~ ^[0-9]+$ ]] \
    || fatal "--noise-seed must be a non-negative integer: $NOISE_SEED"
[[ "$ROBOT_ID" =~ ^[0-9]+$ ]] \
    || fatal "--robot-id must contain only digits: $ROBOT_ID"
[[ "$HW_PERF_MAX_DUMPS" =~ ^[1-9][0-9]*$ ]] \
    || fatal "--hw-perf-max-dumps must be a positive integer: $HW_PERF_MAX_DUMPS"
[[ "$LKN_RPU_FREQ_MHZ" =~ ^[1-9][0-9]*([.][0-9]+)?$ ]] \
    || fatal "LKN_RPU_FREQ_MHZ must be a positive MHz value: $LKN_RPU_FREQ_MHZ"
[[ "$NORM_KEY" == x2_normal ]] \
    || fatal "--norm-key is fixed to x2_normal for this open-loop profile: $NORM_KEY"
[[ "$NUM_INFERENCE_STEPS" == auto || "$NUM_INFERENCE_STEPS" =~ ^[1-9][0-9]*$ ]] \
    || fatal "--inference-steps must be a positive integer or auto: $NUM_INFERENCE_STEPS"
normalize_bool use_sudo RUN_WITH_SUDO "$RUN_WITH_SUDO"
profile_enabled=0
hw_perf_enabled=0
[[ -z "$HW_PERF_DIR" ]] || hw_perf_enabled=1
if [[ -n "$TORCH_PROFILE_DIR" ]]; then
    profile_mode=per-request
    profile_enabled=1
else
    profile_mode=disabled
fi
if ((check_only && profile_enabled)); then
    fatal "Torch profiling requires real execution; remove --check/--dry-run"
fi
if ((check_only && hw_perf_enabled)); then
    fatal "hardware profiling requires real execution; remove --check/--dry-run"
fi

[[ -f "$ENV_SH" ]] || fatal "environment script is missing: $ENV_SH"
case "$EVALUATION_PROTOCOL" in
    annotated_events|sorting_raw_future) ;;
    *) fatal "unknown evaluation protocol: $EVALUATION_PROTOCOL" ;;
esac
# Keep the caller's single switch (or default 1) across environment activation.
# Legacy selectors in ENV_SH are confined to this function's local variable.
source_wall_environment() {
    local RPU_SOURCE_OPS
    # shellcheck disable=SC1090
    source "$ENV_SH"
}
source_wall_environment
[[ -n "${CONDA_PREFIX:-}" ]] || fatal "ENV_SH did not set CONDA_PREFIX"
RPU_OPS_ROOT="${WALL_INPUT_RPU_OPS_ROOT:-${RPU_OPS_ROOT:-$SCRIPT_DIR/../rpu_ops}}"
RPU_KERNEL_LIB_PATH="${WALL_INPUT_KERNEL_LIB_PATH:-${RPU_KERNEL_LIB_PATH:-$RPU_OPS_ROOT/runtime/rhinoOpLib_rhinoforge_v1.0.0.ref}}"
RHINO_LAUNCH_LIB_DIR="${WALL_INPUT_LAUNCH_LIB_DIR:-${RHINO_LAUNCH_LIB_DIR:-$RPU_OPS_ROOT/runtime/launch/lib}}"
SELECTED_RPU_OPS_LIBRARY="${WALL_INPUT_RPU_OPS_LIBRARY:-${RPU_OPS_LIBRARY:-}}"
# ENV_SH is allowed to provide the local evaluation defaults.  Resolve the
# cold candidate selectors after sourcing it, then normalize before preflight
# so the explicit /usr/bin/env below (including sudo) cannot drop the arm.
WALL_FUSED_SILU_MUL="${RPU_QWEN35_WALL_FUSED_SILU_MUL:-$WALL_FUSED_SILU_MUL}"
WALL_PREREDUCE_RESIDUAL_GATE="${RPU_QWEN35_WALL_PREREDUCE_RESIDUAL_GATE:-$WALL_PREREDUCE_RESIDUAL_GATE}"
normalize_bool WALL_FUSED_SILU_MUL RPU_QWEN35_WALL_FUSED_SILU_MUL \
    "$WALL_FUSED_SILU_MUL"
normalize_bool WALL_PREREDUCE_RESIDUAL_GATE RPU_QWEN35_WALL_PREREDUCE_RESIDUAL_GATE \
    "$WALL_PREREDUCE_RESIDUAL_GATE"
case "$WALL_LANG_FUSION" in
    0|1) ;;
    *) fatal "RPU_QWEN35_LANG_FUSION accepts only 0 or 1" ;;
esac
if [[ "$WALL_LANG_FUSION" == 1 && "$RPU_SOURCE_OPS" != 1 ]]; then
    fatal "RPU_QWEN35_LANG_FUSION=1 requires RPU_SOURCE_OPS=1"
fi
case "$WALL_ACTION_FUSION" in
    0|1) ;;
    *) fatal "RPU_QWEN35_ACTION_FUSION accepts only 0 or 1" ;;
esac
if [[ "$WALL_ACTION_FUSION" == 1 && "$RPU_SOURCE_OPS" != 1 ]]; then
    fatal "RPU_QWEN35_ACTION_FUSION=1 requires RPU_SOURCE_OPS=1"
fi
case "$WALL_VISION_FUSION" in
    0|1) ;;
    *) fatal "RPU_QWEN35_VISION_FUSION accepts only 0 or 1" ;;
esac
if [[ -n "$VISION_GRAPH_MAX_ENTRIES" ]]; then
    [[ "$VISION_GRAPH_MAX_ENTRIES" =~ ^[1-9][0-9]*$ ]] \
        || fatal "QWEN3_5_VISION_GRAPH_MAX_ENTRIES must be a positive integer: $VISION_GRAPH_MAX_ENTRIES"
fi
case "$WALL_DEFERRED_GRAPHS" in
    0|1) ;;
    *) fatal "RPU_WALL_QWEN35_DEFERRED_GRAPHS accepts only 0 or 1" ;;
esac
case "$WALL_ACTION_PRECISION" in
    fp16) ;;
    mxint8)
        [[ "$WALL_ACTION_FUSION" == 1 ]] \
            || fatal "RPU_WALL_QWEN35_ACTION_PRECISION=mxint8 requires RPU_QWEN35_ACTION_FUSION=1" ;;
    *) fatal "RPU_WALL_QWEN35_ACTION_PRECISION accepts only fp16 or mxint8" ;;
esac
case "$WALL_ACTION_MXINT8_VERIFY" in
    0|1) ;;
    *) fatal "RPU_WALL_QWEN35_ACTION_MXINT8_VERIFY accepts only 0 or 1" ;;
esac
case "$WALL_VISION_PRECISION" in
    ""|fp16|mxint8|fp8_w8a8) ;;
    *) fatal "RPU_WALL_QWEN35_VISION_PRECISION accepts only fp16, mxint8, or fp8_w8a8" ;;
esac
case "$WALL_VISION_MXINT8_VERIFY" in
    0|1) ;;
    *) fatal "RPU_WALL_QWEN35_VISION_MXINT8_VERIFY accepts only 0 or 1" ;;
esac
case "$WALL_VISION_FP8_VERIFY" in
    0|1) ;;
    *) fatal "RPU_WALL_QWEN35_VISION_FP8_VERIFY accepts only 0 or 1" ;;
esac
case "$WALL_LANG_PRECISION" in
    fp16|fp8_w8a8) ;;
    *) fatal "RPU_WALL_QWEN35_LANG_PRECISION accepts only fp16 or fp8_w8a8" ;;
esac
case "$WALL_LANG_FP8_VERIFY" in
    0|1) ;;
    *) fatal "RPU_WALL_QWEN35_LANG_FP8_VERIFY accepts only 0 or 1" ;;
esac
case "$WALL_MXINT8_STRICT" in
    0|1) ;;
    *) fatal "RPU_WALL_QWEN35_MXINT8_STRICT accepts only 0 or 1" ;;
esac
if [[ ("$WALL_VISION_PRECISION" == "mxint8" || "$WALL_VISION_PRECISION" == "fp8_w8a8") && "$WALL_VISION_FUSION" != 1 ]]; then
    fatal "RPU_WALL_QWEN35_VISION_PRECISION=$WALL_VISION_PRECISION requires RPU_QWEN35_VISION_FUSION=1"
fi
if [[ "$WALL_LANG_PRECISION" == "fp8_w8a8" && "$WALL_LANG_FUSION" != 1 ]]; then
    fatal "RPU_WALL_QWEN35_LANG_PRECISION=fp8_w8a8 requires RPU_QWEN35_LANG_FUSION=1"
fi
if [[ "$WALL_DEFERRED_GRAPHS" == 1 && "$WALL_QWEN35_OPT" != 1 ]]; then
    fatal "RPU_WALL_QWEN35_DEFERRED_GRAPHS=1 requires WALL_QWEN35_OPT=1"
fi
if [[ "$WALL_VISION_FUSION" == 1 && "$RPU_SOURCE_OPS" != 1 ]]; then
    fatal "RPU_QWEN35_VISION_FUSION=1 requires RPU_SOURCE_OPS=1"
fi
PYTHON_BIN="${PYTHON_BIN:-$CONDA_PREFIX/bin/python}"
[[ -x "$PYTHON_BIN" ]] || fatal "python is not executable: $PYTHON_BIN"
[[ -d "$DATASET_DIR" ]] || fatal "dataset directory is missing: $DATASET_DIR"
[[ -d "$CHECKPOINT_PATH" ]] || fatal "checkpoint directory is missing: $CHECKPOINT_PATH"
[[ -f "$RPU_KERNEL_LIB_PATH" && -r "$RPU_KERNEL_LIB_PATH" ]] \
    || fatal "operator reference is missing: $RPU_KERNEL_LIB_PATH"
[[ -f "$RPU_KERNEL_LIB_PATH.kernels" && -r "$RPU_KERNEL_LIB_PATH.kernels" ]] \
    || fatal "operator reference manifest is missing: $RPU_KERNEL_LIB_PATH.kernels"
[[ -f "$RHINO_LAUNCH_LIB_DIR/librhino_launch.so" && -r "$RHINO_LAUNCH_LIB_DIR/librhino_launch.so" ]] \
    || fatal "Rhino Launch shared library is missing: $RHINO_LAUNCH_LIB_DIR/librhino_launch.so"
if [[ -d "$RPU_OPS_ROOT" ]]; then
    RPU_OPS_ROOT="$(cd -- "$RPU_OPS_ROOT" && pwd -P)"
fi
RPU_KERNEL_LIB_PATH="$(cd -- "$(dirname -- "$RPU_KERNEL_LIB_PATH")" && pwd -P)/$(basename -- "$RPU_KERNEL_LIB_PATH")"
RHINO_LAUNCH_LIB_DIR="$(cd -- "$RHINO_LAUNCH_LIB_DIR" && pwd -P)"

DATASET_DIR="$(cd -- "$DATASET_DIR" && pwd -P)"
CHECKPOINT_PATH="$(cd -- "$CHECKPOINT_PATH" && pwd -P)"
if [[ -n "$FLOW_NOISE" ]]; then
    [[ -f "$FLOW_NOISE" ]] || fatal "flow noise file is missing: $FLOW_NOISE"
    FLOW_NOISE="$(cd -- "$(dirname -- "$FLOW_NOISE")" && pwd -P)/$(basename -- "$FLOW_NOISE")"
fi
if [[ "$OUTPUT_DIR" != /* ]]; then
    OUTPUT_DIR="$(pwd -P)/$OUTPUT_DIR"
fi
if ((profile_enabled)); then
    if [[ "$TORCH_PROFILE_DIR" != /* ]]; then
        TORCH_PROFILE_DIR="$(pwd -P)/$TORCH_PROFILE_DIR"
    fi
    [[ ! -e "$TORCH_PROFILE_DIR" || -d "$TORCH_PROFILE_DIR" ]] \
        || fatal "torch profile path is not a directory: $TORCH_PROFILE_DIR"
fi
if ((hw_perf_enabled)); then
    if [[ "$HW_PERF_DIR" != /* ]]; then
        HW_PERF_DIR="$(pwd -P)/$HW_PERF_DIR"
    fi
    [[ ! -e "$HW_PERF_DIR" || -d "$HW_PERF_DIR" ]] \
        || fatal "hardware profile output is not a directory: $HW_PERF_DIR"
fi

TORCH_LIB_DIR="$($PYTHON_BIN -c 'from pathlib import Path; import torch; print(Path(torch.__file__).resolve().parent / "lib")')"
RUNTIME_LD_PATHS=()
append_runtime_ld_paths() {
    local path_list="$1"
    local path existing duplicate
    local -a paths=()
    [[ -n "$path_list" ]] || return 0
    IFS=: read -r -a paths <<< "$path_list"
    for path in "${paths[@]}"; do
        [[ -n "$path" ]] || continue
        duplicate=0
        for existing in "${RUNTIME_LD_PATHS[@]}"; do
            if [[ "$existing" == "$path" ]]; then
                duplicate=1
                break
            fi
        done
        ((duplicate)) || RUNTIME_LD_PATHS+=("$path")
    done
}
# Keep the selected Launch runtime first.  The caller may be selecting a
# private rpu_ops build whose librpu_ops must win over the copy in the active
# Conda environment, so restore its incoming search path before paths added by
# ENV_SH.  Retain those environment additions and the Torch runtime as fallbacks.
append_runtime_ld_paths "$RHINO_LAUNCH_LIB_DIR"
append_runtime_ld_paths "$WALL_INPUT_LD_LIBRARY_PATH"
append_runtime_ld_paths "${LD_LIBRARY_PATH:-}"
append_runtime_ld_paths "$CONDA_PREFIX/lib"
append_runtime_ld_paths "$TORCH_LIB_DIR"
RUNTIME_LD_LIBRARY_PATH="$(IFS=:; printf '%s' "${RUNTIME_LD_PATHS[*]}")"
RUNTIME_PYTHON_PATHS=()
append_runtime_python_paths() {
    local path_list="$1"
    local path existing duplicate
    local -a paths=()
    [[ -n "$path_list" ]] || return 0
    IFS=: read -r -a paths <<< "$path_list"
    for path in "${paths[@]}"; do
        [[ -n "$path" ]] || continue
        duplicate=0
        for existing in "${RUNTIME_PYTHON_PATHS[@]}"; do
            if [[ "$existing" == "$path" ]]; then
                duplicate=1
                break
            fi
        done
        ((duplicate)) || RUNTIME_PYTHON_PATHS+=("$path")
    done
}
# ENV_SH may prepend a globally installed backend to the caller's artifact.
# Restore caller entries first, then retain distinct environment additions.
append_runtime_python_paths "$WALL_INPUT_PYTHONPATH"
append_runtime_python_paths "${PYTHONPATH:-}"
RUNTIME_PYTHONPATH="$(IFS=:; printf '%s' "${RUNTIME_PYTHON_PATHS[*]}")"
PYTHON_ARGS=(
    "$SCRIPT_DIR/examples/wall_qwen35_openloop.py"
    --dataset-dir "$DATASET_DIR"
    --checkpoint "$CHECKPOINT_PATH"
    --instruction-source "$INSTRUCTION_SOURCE"
    --evaluation-protocol "$EVALUATION_PROTOCOL"
    --robot-id "$ROBOT_ID"
    --dataset-key "$NORM_KEY"
    --max-requests "$MAX_REQUESTS"
    --noise-seed "$NOISE_SEED"
)
if [[ "$NUM_INFERENCE_STEPS" != auto ]]; then
    PYTHON_ARGS+=(--inference-steps "$NUM_INFERENCE_STEPS")
fi
if [[ -n "$FLOW_NOISE" ]]; then
    PYTHON_ARGS+=(--flow-noise "$FLOW_NOISE")
fi
if [[ $check_only == 1 ]]; then
    PYTHON_ARGS+=(--check-config)
else
    PYTHON_ARGS+=(
        --output-dir "$OUTPUT_DIR"
        --allow-numeric-blocked-vision
    )
fi
if ((profile_enabled)); then
    PYTHON_ARGS+=(--torch-profile-dir "$TORCH_PROFILE_DIR")
fi
if ((hw_perf_enabled)); then
    PYTHON_ARGS+=(
        --hw-perf-dir "$HW_PERF_DIR"
        --hw-perf-max-dumps "$HW_PERF_MAX_DUMPS"
    )
fi

printf '%s\n' '[wall-qwen35-openloop] configuration'
printf '  %-22s %s\n' 'WALL_QWEN35_OPT:' "$WALL_QWEN35_OPT"
printf '  %-22s %s\n' 'Graph plan:' "$GRAPH_PLAN"
printf '  %-22s %s\n' 'Action precision:' 'FP16 I/O/Euler, ACC32 GEMM'
printf '  %-22s %s\n' 'environment:' "$ENV_SH"
printf '  %-22s %s\n' 'Python:' "$PYTHON_BIN"
printf '  %-22s %s\n' 'rpu_ops root:' "$RPU_OPS_ROOT"
printf '  %-22s %s\n' 'operator reference:' "$RPU_KERNEL_LIB_PATH"
printf '  %-22s %s\n' 'Rhino Launch:' "$RHINO_LAUNCH_LIB_DIR/librhino_launch.so"
printf '  %-22s %s\n' 'RPU_SOURCE_OPS:' "$RPU_SOURCE_OPS"
printf '  %-22s %s\n' 'checkpoint:' "$CHECKPOINT_PATH"
printf '  %-22s %s\n' 'dataset:' "$DATASET_DIR"
printf '  %-22s %s\n' 'instruction source:' "$INSTRUCTION_SOURCE"
printf '  %-22s %s\n' 'evaluation protocol:' "$EVALUATION_PROTOCOL"
printf '  %-22s %s\n' 'robot id:' "$ROBOT_ID"
printf '  %-22s %s\n' 'normalizer:' "$NORM_KEY"
printf '  %-22s %s\n' 'inference steps:' "$NUM_INFERENCE_STEPS"
printf '  %-22s %s\n' 'Graph segment entries:' "$GRAPH_MAX_SEGMENT_ENTRIES"
printf '  %-22s %s / %s MiB\n' 'Graph command/instr:' "$GRAPH_MAX_SEGMENT_COMMAND_MB" "$GRAPH_MAX_SEGMENT_INSTRUCTION_MB"
printf '  %-22s %s / %s MiB\n' 'SDK command/instr:' "$SDK_KD_BUF_MB" "$SDK_INSTR_BUF_MB"
printf '  %-22s %s\n' 'SDK max entries:' "$SDK_MAX_BATCH_ENTRIES"
if ((10#$GRAPH_MAX_SEGMENT_ENTRIES > 8192 \
    || 10#$GRAPH_MAX_SEGMENT_COMMAND_MB > 4 \
    || 10#$GRAPH_MAX_SEGMENT_INSTRUCTION_MB > 32)); then
    printf '%s\n' '[wall-qwen35-openloop] WARNING: experimental Graph budget; numerical parity pending'
fi
printf '  %-22s %s\n' 'max requests:' "$([[ $MAX_REQUESTS == 0 ]] && printf all || printf '%s' "$MAX_REQUESTS")"
if [[ -n "$FLOW_NOISE" ]]; then
    printf '  %-22s %s\n' 'noise seed base:' 'ignored (explicit flow noise)'
else
    printf '  %-22s %s\n' 'noise seed base:' "$NOISE_SEED"
fi
printf '  %-22s %s\n' 'flow noise:' "${FLOW_NOISE:-generated and exported}"
printf '  %-22s %s\n' 'sudo:' "$([[ $use_sudo == 1 ]] && printf enabled || printf disabled)"
printf '  %-22s %s\n' 'torch profile:' "$profile_mode"
if ((profile_enabled)); then
    printf '  %-22s %s\n' 'profile scope:' 'one trace per inference request (including first BUILD)'
    printf '  %-22s %s\n' 'profile directory:' "$TORCH_PROFILE_DIR"
    printf '  %-22s %s\n' 'profile shapes:' '1'
    printf '  %-22s %s\n' 'profile memory:' '0'
    printf '  %-22s %s\n' 'profile stacks:' '1'
fi
printf '  %-22s %s\n' 'RPU hardware trace:' "$([[ $hw_perf_enabled == 1 ]] && printf enabled || printf disabled)"
if ((hw_perf_enabled)); then
    printf '  %-22s %s\n' 'hwperf directory:' "$HW_PERF_DIR"
    printf '  %-22s %s\n' 'hwperf max dumps:' "$HW_PERF_MAX_DUMPS"
    printf '  %-22s %s MHz\n' 'RPU trace frequency:' "$LKN_RPU_FREQ_MHZ"
fi
printf '  %-22s %s\n' 'fused silu_mul arm:' "$WALL_FUSED_SILU_MUL"
printf '  %-22s %s\n' 'pre-reduce gate arm:' "$WALL_PREREDUCE_RESIDUAL_GATE"
printf '  %-22s %s\n' 'prefill conv/GDR:' "$WALL_LANG_FUSION"
printf '  %-22s %s\n' 'Action fusion:' "$WALL_ACTION_FUSION"
printf '  %-22s %s\n' 'Vision fusion:' "$WALL_VISION_FUSION"
printf '  %-22s %s\n' 'Deferred Graphs:' "$WALL_DEFERRED_GRAPHS"
printf '  %-22s %s\n' 'Action precision:' "$WALL_ACTION_PRECISION"
printf '  %-22s %s\n' 'Action SPM weights:' "$WALL_ACTION_SPM_W"
printf '  %-22s %s\n' 'Language precision:' "$WALL_LANG_PRECISION"
printf '  %-22s %s\n' 'Vision precision:' "${WALL_VISION_PRECISION:-fp16}"
printf '  %-22s %s\n' 'Vision cache entries:' "${VISION_GRAPH_MAX_ENTRIES:-runtime default}"
printf '  %-22s %s\n' 'mode:' "$([[ $check_only == 1 ]] && printf check || printf controlled-RPU-evaluation)"
printf '  %-22s %s\n' 'output:' "$([[ $check_only == 1 ]] && printf none || printf '%s' "$OUTPUT_DIR")"

ENV_ARGS=(
    "WALL_QWEN35_OPT=$WALL_QWEN35_OPT"
    "RPU_SOURCE_OPS=$RPU_SOURCE_OPS"
    "RPU_OPS_ROOT=$RPU_OPS_ROOT"
    "PATH=$CONDA_PREFIX/bin:$PATH"
    "LD_LIBRARY_PATH=$RUNTIME_LD_LIBRARY_PATH"
    "RPU_KERNEL_LIB_PATH=$RPU_KERNEL_LIB_PATH"
    "RPU_QWEN35_LANG_FUSION=$WALL_LANG_FUSION"
    "RPU_QWEN35_ACTION_FUSION=$WALL_ACTION_FUSION"
    "RPU_QWEN35_VISION_FUSION=$WALL_VISION_FUSION"
    "RPU_WALL_QWEN35_DEFERRED_GRAPHS=$WALL_DEFERRED_GRAPHS"
    "RPU_WALL_QWEN35_ACTION_PRECISION=$WALL_ACTION_PRECISION"
    "RPU_WALL_QWEN35_ACTION_MXINT8_VERIFY=$WALL_ACTION_MXINT8_VERIFY"
    "RPU_WALL_QWEN35_ACTION_SPM_W=$WALL_ACTION_SPM_W"
    "RPU_WALL_QWEN35_MXINT8_STRICT=$WALL_MXINT8_STRICT"
    "RPU_WALL_QWEN35_VISION_PRECISION=$WALL_VISION_PRECISION"
    "RPU_WALL_QWEN35_VISION_MXINT8_VERIFY=$WALL_VISION_MXINT8_VERIFY"
    "RPU_WALL_QWEN35_VISION_FP8_VERIFY=$WALL_VISION_FP8_VERIFY"
    "RPU_WALL_QWEN35_LANG_PRECISION=$WALL_LANG_PRECISION"
    "RPU_WALL_QWEN35_LANG_FP8_VERIFY=$WALL_LANG_FP8_VERIFY"
    "RHINO_LAUNCH_LIB_DIR=$RHINO_LAUNCH_LIB_DIR"
    "LKN_RPU_FREQ_MHZ=$LKN_RPU_FREQ_MHZ"
    "RPU_FUSED_COEXIST_KEEP_PERSISTENT_GEN=1"
    "RPU_QWEN35_WALL_FUSED_SILU_MUL=$WALL_FUSED_SILU_MUL"
    "RPU_QWEN35_WALL_PREREDUCE_RESIDUAL_GATE=$WALL_PREREDUCE_RESIDUAL_GATE"
    "RPU_GRAPH_MAX_SEGMENT_ENTRIES=$GRAPH_MAX_SEGMENT_ENTRIES"
    "RPU_GRAPH_MAX_SEGMENT_COMMAND_MB=$GRAPH_MAX_SEGMENT_COMMAND_MB"
    "RPU_GRAPH_MAX_SEGMENT_INSTRUCTION_MB=$GRAPH_MAX_SEGMENT_INSTRUCTION_MB"
    "LKN_MAX_BATCH_ENTRIES=$SDK_MAX_BATCH_ENTRIES"
    "LKN_KD_BUF_MB=$SDK_KD_BUF_MB"
    "LKN_INSTR_BUF_MB=$SDK_INSTR_BUF_MB"
    "PYTHONUNBUFFERED=1"
    "TOKENIZERS_PARALLELISM=false"
    "TRANSFORMERS_OFFLINE=1"
    "MPLBACKEND=Agg"
    "MPLCONFIGDIR=/tmp/rhinoforge-matplotlib"
)
if [[ -n "$VISION_GRAPH_MAX_ENTRIES" ]]; then
    ENV_ARGS+=("QWEN3_5_VISION_GRAPH_MAX_ENTRIES=$VISION_GRAPH_MAX_ENTRIES")
fi
if [[ -n "$SELECTED_RPU_OPS_LIBRARY" ]]; then
    ENV_ARGS+=("RPU_OPS_LIBRARY=$SELECTED_RPU_OPS_LIBRARY")
fi
if [[ -n "$RUNTIME_PYTHONPATH" ]]; then
    ENV_ARGS+=("PYTHONPATH=$RUNTIME_PYTHONPATH")
fi

if [[ $use_sudo == 1 ]]; then
    COMMAND=(sudo /usr/bin/env "${ENV_ARGS[@]}" "$PYTHON_BIN" "${PYTHON_ARGS[@]}")
else
    COMMAND=(/usr/bin/env "${ENV_ARGS[@]}" "$PYTHON_BIN" "${PYTHON_ARGS[@]}")
fi

if [[ $check_only == 1 ]]; then
    "${COMMAND[@]}"
    printf '%s\n' '[wall-qwen35-openloop] preflight OK'
    exit 0
fi

LOG_FILE="${OUTPUT_DIR}.run.log"
[[ ! -e "$OUTPUT_DIR" ]] \
    || fatal "OUTPUT_DIR already exists; choose a fresh path: $OUTPUT_DIR"
[[ ! -e "$LOG_FILE" ]] \
    || fatal "log file already exists; choose a fresh OUTPUT_DIR: $LOG_FILE"
mkdir -p "$(dirname -- "$OUTPUT_DIR")"

set +e
"${COMMAND[@]}" 2>&1 | tee "$LOG_FILE"
pipeline_status=("${PIPESTATUS[@]}")
set -e
status=${pipeline_status[0]}
((status == 0 && pipeline_status[1] != 0)) && status=${pipeline_status[1]}
# Post-process even a failed run, without changing its exit status or file modes.
if (((profile_enabled || hw_perf_enabled) && (use_sudo || EUID == 0))); then
    PROFILE_OWNER_COMMAND=()
    ((EUID == 0)) || PROFILE_OWNER_COMMAND=(sudo)
    if ((profile_enabled)) && "${PROFILE_OWNER_COMMAND[@]}" test -d "$TORCH_PROFILE_DIR"; then
        if ! "${PROFILE_OWNER_COMMAND[@]}" find -P "$TORCH_PROFILE_DIR" -maxdepth 1 \
            -type f -name 'qwen35_generate_flow_action_batch_*.trace.json.gz' \
            -exec chown --no-dereference hx:hx -- {} + \
            || ! "${PROFILE_OWNER_COMMAND[@]}" chown --no-dereference hx:hx -- "$TORCH_PROFILE_DIR"; then
            printf '[wall-qwen35-openloop] warning: could not restore Torch profile ownership to hx:hx\n' >&2
        fi
    fi
    if ((hw_perf_enabled)) && "${PROFILE_OWNER_COMMAND[@]}" test -d "$HW_PERF_DIR"; then
        if ! "${PROFILE_OWNER_COMMAND[@]}" find -P "$HW_PERF_DIR" -maxdepth 1 \
            -type f -name 'rpu_hwperf_*.json' \
            -exec chown --no-dereference hx:hx -- {} + \
            || ! "${PROFILE_OWNER_COMMAND[@]}" chown --no-dereference hx:hx -- "$HW_PERF_DIR"; then
            printf '[wall-qwen35-openloop] warning: could not restore hardware trace ownership to hx:hx\n' >&2
        fi
    fi
fi

relocate_log() {
    local destination="$OUTPUT_DIR/run.log"
    [[ -d "$OUTPUT_DIR" && -f "$LOG_FILE" && ! -e "$destination" ]] || return 0
    if [[ $use_sudo == 1 ]]; then
        if sudo mv -- "$LOG_FILE" "$destination"; then
            LOG_FILE="$destination"
        else
            printf '[wall-qwen35-openloop] warning: could not move log into output directory\n' >&2
        fi
    elif mv -- "$LOG_FILE" "$destination"; then
        LOG_FILE="$destination"
    else
        printf '[wall-qwen35-openloop] warning: could not move log into output directory\n' >&2
    fi
}

restore_sorting_output_owner() {
    [[ "$EVALUATION_PROTOCOL" == sorting_raw_future && $use_sudo == 1 \
        && -d "$OUTPUT_DIR" ]] || return 0
    local output_uid output_gid
    output_uid="${SUDO_UID:-$(id -u)}"
    output_gid="${SUDO_GID:-$(id -g)}"
    # The fresh result directory is created privately by the sudo Python
    # process. Restore the invoking user's access without loosening modes or
    # following symlinks outside the result tree.
    sudo find -P "$OUTPUT_DIR" -xdev -depth \( -type f -o -type d \) \
        -exec /usr/bin/chown --no-dereference "$output_uid:$output_gid" -- {} +
}

if ((status != 0)); then
    relocate_log
    restore_sorting_output_owner || true
    printf '[wall-qwen35-openloop] failed (status=%d); log: %s\n' \
        "$status" "$LOG_FILE" >&2
    exit "$status"
fi
relocate_log
restore_sorting_output_owner || fatal "could not restore access to sorting outputs"
printf '[wall-qwen35-openloop] completed; output: %s; log: %s\n' \
    "$OUTPUT_DIR" "$LOG_FILE"
