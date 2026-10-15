#!/usr/bin/env bash
set -Eeuo pipefail
umask 077

SCRIPT_DIR="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd -P)"
ENV_SH="${ENV_SH:-/mnt/nvme/miyaa/work/env.sh}"
CHECKPOINT_PATH="${CHECKPOINT_PATH:-/mnt/nvme/miyaa/work/ckpt/qwen35_2B_0_200000}"
HOST="${HOST:-0.0.0.0}"
PORT="${PORT:-43009}"
NUM_FLOW_STEPS="${NUM_FLOW_STEPS:-10}"
INSTRUCTION="${INSTRUCTION:-Pick a package, flip it to show the barcode, then pass it.}"
SERVER_STATE_DIR="${SERVER_STATE_DIR:-$SCRIPT_DIR/logs/wrc_qwen35_2B}"
SERVER_PYTHON_ROOT="${WALL_QWEN35_SERVER_PYTHON_ROOT:-$SCRIPT_DIR/.local/wall-qwen35-server/python}"
START_TIMEOUT="${START_TIMEOUT:-600}"
RUN_WITH_SUDO="${RUN_WITH_SUDO:-1}"
WALL_QWEN35_OPT="${WALL_QWEN35_OPT-1}"
RPU_SOURCE_OPS="${RPU_SOURCE_OPS-1}"
rtc=0
foreground=0
check_only=0

usage() {
    cat <<'EOF'
Usage: bash start_server_wrc_qwen35_2B.sh [OPTIONS]
Start the local WRC Qwen3.5 2B WebSocket inference service; wait for readiness.

  --rtc                  Enable training-time RTC (default: disabled).
  --checkpoint PATH      Local checkpoint (default: qwen35_2B_0_200000).
  --host HOST            Listen address (default: 0.0.0.0).
  --port PORT            Listen port (default: 43009).
  --num-flow-steps N      Cold execution count: 8 or 10 (default: 10).
  --instruction TEXT     Default package-sorting instruction.
  --check                Board-free configuration check; does not start a service.
  --foreground           Keep this command attached after startup; Ctrl-C stops it.
  --no-sudo              Run as the current user (default: sudo).
  --sudo                 Run through sudo.
  --state-dir PATH       PID identity and unique log directory.
  --start-timeout SEC    Readiness deadline (default: 600 seconds).
  -h, --help             Show this help.

Runtime paths and ENV_SH follow run_wall_qwen35_openloop.sh. Explicit caller
RPU_OPS_ROOT/RPU_KERNEL_LIB_PATH/RHINO_LAUNCH_LIB_DIR/RPU_OPS_LIBRARY and
PYTHONPATH take precedence over ENV_SH. WALL_QWEN35_OPT and RPU_SOURCE_OPS
default to 1. --rtc forces Action fusion and pre-reduce residual gating to 0:
per-token RTC time conditioning cannot use whole-chunk fused Ada conditioning.
The server checks installed Python/native compatibility before
loading weights. Logs contain startup/errors, not recordings of observations.
The server uses .local/wall-qwen35-server/python by default; override with
WALL_QWEN35_SERVER_PYTHON_ROOT. This staged package takes precedence over
installed/editable RhinoForge without replacing the open-loop environment.
EOF
}
fatal() { printf '[wrc-qwen35-server] %s\n' "$*" >&2; exit 2; }
while (($#)); do
    case "$1" in
        -h|--help) usage; exit 0 ;;
        --rtc) rtc=1; shift ;;
        --foreground) foreground=1; shift ;;
        --check|--check-config) check_only=1; shift ;;
        --no-sudo) RUN_WITH_SUDO=0; shift ;;
        --sudo) RUN_WITH_SUDO=1; shift ;;
        --checkpoint|--host|--port|--num-flow-steps|--instruction|--state-dir|--start-timeout)
            [[ $# -ge 2 && -n "$2" ]] || fatal "$1 requires a value"
            case "$1" in
                --checkpoint) CHECKPOINT_PATH="$2" ;;
                --host) HOST="$2" ;;
                --port) PORT="$2" ;;
                --num-flow-steps) NUM_FLOW_STEPS="$2" ;;
                --instruction) INSTRUCTION="$2" ;;
                --state-dir) SERVER_STATE_DIR="$2" ;;
                --start-timeout) START_TIMEOUT="$2" ;;
            esac
            shift 2 ;;
        *) fatal "unknown option: $1" ;;
    esac
done
for setting in WALL_QWEN35_OPT RPU_SOURCE_OPS RUN_WITH_SUDO; do
    [[ ${!setting} == 0 || ${!setting} == 1 ]] || fatal "$setting must be 0 or 1"
done
((rtc == 0 || WALL_QWEN35_OPT == 1)) || fatal '--rtc requires WALL_QWEN35_OPT=1'
[[ "$PORT" =~ ^[0-9]+$ ]] && ((10#$PORT >= 1 && 10#$PORT <= 65535)) \
    || fatal 'port must be between 1 and 65535'
[[ "$START_TIMEOUT" =~ ^[1-9][0-9]*$ ]] || fatal 'start timeout must be positive seconds'
[[ "$NUM_FLOW_STEPS" == 8 || "$NUM_FLOW_STEPS" == 10 ]] || fatal 'num flow steps must be 8 or 10'
[[ -f "$ENV_SH" ]] || fatal "environment script is missing: $ENV_SH"

# Preserve artifact selection across activation without changing the open-loop runner.
input_ops_root="${RPU_OPS_ROOT:-}"
input_ref="${RPU_KERNEL_LIB_PATH:-}"
input_launch="${RHINO_LAUNCH_LIB_DIR:-}"
input_ops_library="${RPU_OPS_LIBRARY:-}"
input_ld="${LD_LIBRARY_PATH:-}"
input_pythonpath="${PYTHONPATH:-}"
lang_fusion="${RPU_QWEN35_LANG_FUSION:-$RPU_SOURCE_OPS}"
action_fusion="${RPU_QWEN35_ACTION_FUSION:-$RPU_SOURCE_OPS}"
vision_fusion="${RPU_QWEN35_VISION_FUSION:-$RPU_SOURCE_OPS}"
source_wall_environment() {
    local RPU_SOURCE_OPS WALL_QWEN35_OPT NUM_FLOW_STEPS
    # shellcheck disable=SC1090
    source "$ENV_SH"
}
source_wall_environment
[[ -n "${CONDA_PREFIX:-}" ]] || fatal 'ENV_SH did not set CONDA_PREFIX'
PYTHON_BIN="${PYTHON_BIN:-$CONDA_PREFIX/bin/python}"
[[ -x "$PYTHON_BIN" ]] || fatal "python is not executable: $PYTHON_BIN"
[[ -d "$CHECKPOINT_PATH" ]] || fatal "checkpoint directory is missing: $CHECKPOINT_PATH"
CHECKPOINT_PATH="$(cd -- "$CHECKPOINT_PATH" && pwd -P)"
for required in "$SERVER_PYTHON_ROOT/rpu_backend/__init__.py" \
    "$SERVER_PYTHON_ROOT/rpu_backend/rpu_backend.so" \
    "$SERVER_PYTHON_ROOT/rpu_backend/rpu_ops_identity.json"; do
    [[ -f "$required" && -r "$required" ]] || fatal "staged server package is missing: $required"
done
SERVER_PYTHON_ROOT="$(cd -- "$SERVER_PYTHON_ROOT" && pwd -P)"
RPU_OPS_ROOT="${input_ops_root:-${RPU_OPS_ROOT:-$SCRIPT_DIR/../rpu_ops}}"
RPU_KERNEL_LIB_PATH="${input_ref:-${RPU_KERNEL_LIB_PATH:-$RPU_OPS_ROOT/runtime/rhinoOpLib_rhinoforge_v1.0.0.ref}}"
RHINO_LAUNCH_LIB_DIR="${input_launch:-${RHINO_LAUNCH_LIB_DIR:-$RPU_OPS_ROOT/runtime/launch/lib}}"
RPU_OPS_LIBRARY="${input_ops_library:-${RPU_OPS_LIBRARY:-}}"
prereduce_gate="${RPU_QWEN35_WALL_PREREDUCE_RESIDUAL_GATE:-0}"
if ((rtc)); then
    action_fusion=0
    prereduce_gate=0
    printf '%s\n' '[wrc-qwen35-server] RTC per-token conditioning: Action fusion=0, pre-reduce residual gate=0'
fi
for required in "$RPU_KERNEL_LIB_PATH" "$RPU_KERNEL_LIB_PATH.kernels" "$RHINO_LAUNCH_LIB_DIR/librhino_launch.so"; do
    [[ -f "$required" && -r "$required" ]] || fatal "runtime asset is missing: $required"
done
for fusion in "$lang_fusion" "$action_fusion" "$vision_fusion"; do
    [[ "$fusion" == 0 || "$fusion" == 1 ]] || fatal 'fusion selectors must be 0 or 1'
    [[ "$fusion" != 1 || "$RPU_SOURCE_OPS" == 1 ]] || fatal 'source fusion requires RPU_SOURCE_OPS=1'
done
TORCH_LIB_DIR="$("$PYTHON_BIN" -c 'from pathlib import Path; import torch; print(Path(torch.__file__).resolve().parent / "lib")')"
runtime_ld="$RHINO_LAUNCH_LIB_DIR${input_ld:+:$input_ld}${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}:$CONDA_PREFIX/lib:$TORCH_LIB_DIR"
runtime_pythonpath="$SERVER_PYTHON_ROOT${input_pythonpath:+:$input_pythonpath}${PYTHONPATH:+:$PYTHONPATH}"
# Rhino Launch snapshots its BufferPool while loading the native extension.
# The policy sets these too, but that is too late for the cold SDK allocation.
sdk_entries=65536
if ((rtc)); then
    # Keep the explicit Graph controls inside their supported parser bounds.
    # Single-segment admission also derives its larger limits from SDK capacity.
    graph_entries=32768; graph_command_mb=8; graph_instruction_mb=64
    sdk_entries=131072; sdk_command_mb=32; sdk_instruction_mb=256
    printf '%s\n' '[wrc-qwen35-server] RTC budgets: Graph env 32768/8/64 MiB; SDK 131072/32/256 MiB; single-segment capacity 65536/16/128 MiB (device validation pending)'
elif ((WALL_QWEN35_OPT)); then
    graph_entries=32768; graph_command_mb=8; graph_instruction_mb=64
    sdk_command_mb=16; sdk_instruction_mb=128
else
    graph_entries=8192; graph_command_mb=4; graph_instruction_mb=32
    sdk_command_mb=8; sdk_instruction_mb=64
fi
env_args=(
    "PATH=$CONDA_PREFIX/bin:$PATH" "CONDA_PREFIX=$CONDA_PREFIX"
    "LD_LIBRARY_PATH=$runtime_ld" "PYTHONPATH=$runtime_pythonpath"
    "RPU_OPS_ROOT=$RPU_OPS_ROOT" "RPU_KERNEL_LIB_PATH=$RPU_KERNEL_LIB_PATH"
    "RHINO_LAUNCH_LIB_DIR=$RHINO_LAUNCH_LIB_DIR" "RPU_SOURCE_OPS=$RPU_SOURCE_OPS"
    "WALL_QWEN35_OPT=$WALL_QWEN35_OPT" "RPU_FUSED_COEXIST_KEEP_PERSISTENT_GEN=1"
    "WALL_QWEN35_SERVER_PYTHON_ROOT=$SERVER_PYTHON_ROOT"
    "WALL_QWEN35_WAIT_BOARD_IDLE=${WALL_QWEN35_WAIT_BOARD_IDLE:-0}"
    "RPU_GRAPH_MAX_SEGMENT_ENTRIES=$graph_entries"
    "RPU_GRAPH_MAX_SEGMENT_COMMAND_MB=$graph_command_mb"
    "RPU_GRAPH_MAX_SEGMENT_INSTRUCTION_MB=$graph_instruction_mb"
    "LKN_MAX_BATCH_ENTRIES=$sdk_entries" "LKN_KD_BUF_MB=$sdk_command_mb"
    "LKN_INSTR_BUF_MB=$sdk_instruction_mb"
    "RPU_QWEN35_LANG_FUSION=$lang_fusion" "RPU_QWEN35_ACTION_FUSION=$action_fusion"
    "RPU_QWEN35_VISION_FUSION=$vision_fusion"
    "RPU_QWEN35_WALL_FUSED_SILU_MUL=${RPU_QWEN35_WALL_FUSED_SILU_MUL:-0}"
    "RPU_QWEN35_WALL_PREREDUCE_RESIDUAL_GATE=$prereduce_gate"
    "PYTHONUNBUFFERED=1" "TOKENIZERS_PARALLELISM=false"
    "HF_HUB_OFFLINE=1" "TRANSFORMERS_OFFLINE=1" "HF_DATASETS_OFFLINE=1"
)
[[ -z "$RPU_OPS_LIBRARY" ]] || env_args+=("RPU_OPS_LIBRARY=$RPU_OPS_LIBRARY")
printf '[wrc-qwen35-server] staged Python/native package: %s/rpu_backend\n' "$SERVER_PYTHON_ROOT"
server_args=("$PYTHON_BIN" "$SCRIPT_DIR/examples/wall_qwen35_server.py"
    --checkpoint "$CHECKPOINT_PATH" --host "$HOST" --port "$PORT" --instruction "$INSTRUCTION"
    --num-flow-steps "$NUM_FLOW_STEPS")
((rtc == 0)) || server_args+=(--rtc)
if ((check_only)); then
    exec /usr/bin/env "${env_args[@]}" "${server_args[@]}" --check-config
fi
# The distribution Python exposes Linux pidfds; the older Conda build does not.
# The child still uses the selected model environment's Python.
manager_args=(/usr/bin/python3 "$SCRIPT_DIR/scripts/wall_qwen35_server_process.py" start
    --state-dir "$SERVER_STATE_DIR" --host "$HOST" --port "$PORT" --timeout "$START_TIMEOUT")
((foreground == 0)) || manager_args+=(--foreground)
manager_args+=(-- "${server_args[@]}")
if ((RUN_WITH_SUDO && EUID != 0)); then
    exec sudo /usr/bin/env "${env_args[@]}" "${manager_args[@]}"
fi
exec /usr/bin/env "${env_args[@]}" "${manager_args[@]}"
