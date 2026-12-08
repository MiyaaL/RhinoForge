#!/usr/bin/env bash
# Yicheng (16685) package-sorting service on RPU.
# Checkpoint: gzw_yc_v1116_meta_v1_c_qspeed_resume10k20k_1203/10_20000
# Client contract: action_horizon=16, training_time_rtc, execute_horizon=4,
# delay_queue_size=6, initial_delay_estimate=3, first_inference_step=4,
# max_inference_delay=4 (checkpoint rtc_max_delay=6, rtc_cap_enable=false),
# desktop H+1 wire (s_model shift), port 43001, optional alignment dump.
# Note: wall_qwen35_protocol enforces request.num_flow_steps == server --nfe;
# match the client async_params.num_flow_steps to --nfe when switching 4 vs 8.
set -Eeuo pipefail
umask 077

SCRIPT_DIR="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd -P)"
# The deployment (checkpoint, steps, RPU switches, code and runtime sources) is
# shared with run_wall_qwen35_yicheng_openloop.sh.
# shellcheck source=scripts/yicheng_profile.sh
source "$SCRIPT_DIR/scripts/yicheng_profile.sh"
APP_DIR="$YICHENG_RUNTIME_DIR/yicheng"
# RUN_ROOT only receives logs, process state and dumps.
RUN_ROOT="${RUN_ROOT:-/mnt/nvme/miyaa/work/openloop/yc_v1116_rpu}"
SERVER_PORT="${PORT:-43001}"
SERVER_HOST="${BIND_HOST:-0.0.0.0}"
CHECKPOINT="$YICHENG_CHECKPOINT"
ENV_SH="$YICHENG_ENV_SH"
START_TIMEOUT="${START_TIMEOUT:-600}"
INSTRUCTION="${INSTRUCTION:-Pick a package, flip it to show the barcode, then pass it. [dir: l2r; speed: fast; quality: good; action_mode: latest; control_mode: rl-base]}"
STATE_DIR="$RUN_ROOT/server_$SERVER_PORT"
SERVER_DUMP_ENABLED=0
SERVER_DUMP_DIR="$RUN_ROOT/dumps/server_$SERVER_PORT"
PRECISION="${PREC:-fp16}"
NFE="${NFE:-}"
ACTION=start

usage() {
    cat <<EOF
Usage: start_server_yicheng.sh [--prec fp16|action_mxint8|mxint8|w8] [--nfe N] [--dump] [--dump-dir DIRECTORY] [--stop] [--check]

Start the RPU Yicheng (16685) package-sorting service
(ws://0.0.0.0:43001, health http://127.0.0.1:43001/healthz).
Checkpoint: gzw_yc_v1116_meta_v1_c_qspeed_resume10k20k_1203/10_20000 (H16, rtc_max_delay=6).
Default: dump disabled; --dump-dir also enables dump.
Dump directory must be under /mnt/nvme/miyaa/work/openloop.
An already-running server must be stopped before changing dump, precision or NFE.

--prec fp16 (default), action_mxint8 (Action-only MXINT8 W8A16), mxint8 (Action+Vision MXINT8), or w8 (Vision+Lang FP8 W8A8 + Action MXINT8 + SPM).
--nfe N: cold Euler step count 1..10 (default: the profile's ${YICHENG_FLOW_STEPS}). The frozen
checkpoint serves any count; client async_params.num_flow_steps must match --nfe.

Local additions (the server needs root for /dev/rpu):
  --stop    Stop the owned server, then hand its logs and dumps back to you.
  --check   Board-free configuration check; loads no weights.
Environment: PORT, BIND_HOST, INSTRUCTION, DUMP_QUEUE_SIZE (8), DUMP_MIN_FREE_GIB (1),
START_TIMEOUT (600 s, includes waiting for another board owner and Graph warmup),
WARMUP_BUCKETS (auto = every reachable prefix bucket x D0..D6; none; or e.g. 448,512).
EOF
}

while (( $# )); do
    case "$1" in
        --dump) SERVER_DUMP_ENABLED=1; shift ;;
        --dump-dir)
            [[ $# -ge 2 && -n "$2" ]] || { echo '--dump-dir requires a directory' >&2; exit 2; }
            SERVER_DUMP_ENABLED=1; SERVER_DUMP_DIR="$2"; shift 2 ;;
        --prec)
            [[ $# -ge 2 && -n "$2" ]] || { echo '--prec requires fp16, action_mxint8, mxint8 or w8' >&2; exit 2; }
            PRECISION="$2"; shift 2 ;;
        --prec=*) PRECISION="${1#--prec=}"; shift ;;
        --nfe)
            [[ $# -ge 2 && -n "$2" ]] || { echo '--nfe requires an integer in 1..10' >&2; exit 2; }
            NFE="$2"; shift 2 ;;
        --nfe=*) NFE="${1#--nfe=}"; shift ;;
        --stop) ACTION=stop; shift ;;
        --check) ACTION=check; shift ;;
        -h|--help) usage; exit 0 ;;
        *) echo "Unknown option: $1" >&2; exit 2 ;;
    esac
done

if [[ -n "$NFE" ]]; then
    [[ "$NFE" =~ ^[1-9][0-9]*$ && "$NFE" -le 10 ]]         || { echo "--nfe must be an integer in 1..10, got: $NFE" >&2; exit 2; }
else
    NFE="$YICHENG_FLOW_STEPS"
fi

yicheng_precision "$PRECISION" || exit 2
MANAGER=(/usr/bin/python3 "$SCRIPT_DIR/scripts/wall_qwen35_server_process.py")
STATE_FILE="$STATE_DIR/server_$SERVER_PORT.json"
OWNER="$(id -u):$(id -g)"

if [[ "$ACTION" == stop ]]; then
    sudo "${MANAGER[@]}" stop --state-dir "$STATE_DIR" --port "$SERVER_PORT"
    for owned in "$STATE_DIR" "$SERVER_DUMP_DIR"; do
        [[ -e "$owned" ]] && sudo chown -R "$OWNER" -- "$owned"
    done
    exit 0
fi

SERVER_DUMP_DIR="$(realpath -m -- "$SERVER_DUMP_DIR")"
if (( SERVER_DUMP_ENABLED )) && [[ "$SERVER_DUMP_DIR" != /mnt/nvme/miyaa/work/openloop/* ]]; then
    echo 'Dump directory must be under /mnt/nvme/miyaa/work/openloop' >&2
    exit 2
fi
set +u
# shellcheck disable=SC1090
source "$ENV_SH" >/dev/null
set -u
PYTHON_BIN="$CONDA_PREFIX/bin/python"
TORCH_LIB_DIR="$("$PYTHON_BIN" -c 'from pathlib import Path; import torch; print(Path(torch.__file__).resolve().parent / "lib")')"
RPU_OPS_PREFIX="$(yicheng_rpu_ops_prefix "$PYTHON_BIN")" || exit 1
REQUIRED_FILES=(
    "$APP_DIR/server_yicheng.py"
    "$YICHENG_RUNTIME_DIR/shunfeng/alignment_dump_storage.py"
    "$RPU_OPS_PREFIX/lib/librpu_ops.so"
    "$RPU_OPS_PREFIX/lib/rhinoOpLib_rhinoforge_v1.0.0.ref"
)
if [[ "$ACTION" != check ]]; then
    REQUIRED_FILES+=("$CHECKPOINT/model.safetensors")
fi
for required in "${REQUIRED_FILES[@]}"; do
    [[ -r "$required" ]] || { echo "missing: $required" >&2; exit 1; }
done
DUMP_ARGS=()
if (( SERVER_DUMP_ENABLED )); then
    DUMP_ARGS=(--dump --dump-dir "$SERVER_DUMP_DIR"
               --dump-queue-size "${DUMP_QUEUE_SIZE:-8}"
               --dump-min-free-gib "${DUMP_MIN_FREE_GIB:-1}")
fi
# The shared RPU switches plus the RTC Graph/SDK budgets, which Rhino Launch
# fixes when the native extension loads.
ENV_ARGS=(
    "PATH=$CONDA_PREFIX/bin:$PATH" "CONDA_PREFIX=$CONDA_PREFIX" "TZ=Asia/Shanghai"
    "LD_LIBRARY_PATH=$RPU_OPS_PREFIX/lib:$CONDA_PREFIX/lib:$TORCH_LIB_DIR"
    "RHINOFORGE_ROOT=$SCRIPT_DIR"
    "RPU_OPS_LIBRARY=$RPU_OPS_PREFIX/lib/librpu_ops.so"
    "RPU_KERNEL_LIB_PATH=$RPU_OPS_PREFIX/lib/rhinoOpLib_rhinoforge_v1.0.0.ref"
    "RHINO_LAUNCH_LIB_DIR=$RPU_OPS_PREFIX/lib"
    "${YICHENG_RPU_ENV[@]}" "${YICHENG_PRECISION_ENV[@]}"
    "RPU_WALL_QWEN35_ACTION_MXINT8_VERIFY=${RPU_WALL_QWEN35_ACTION_MXINT8_VERIFY:-0}"
    "RPU_WALL_QWEN35_ACTION_SPM_W=${RPU_WALL_QWEN35_ACTION_SPM_W:-0}"
    "RPU_WALL_QWEN35_VISION_FP8_VERIFY=${RPU_WALL_QWEN35_VISION_FP8_VERIFY:-0}"
    "RPU_WALL_QWEN35_LANG_FP8_VERIFY=${RPU_WALL_QWEN35_LANG_FP8_VERIFY:-0}"
    "RPU_WALL_QWEN35_MXINT8_STRICT=${RPU_WALL_QWEN35_MXINT8_STRICT:-0}"
    "RPU_GRAPH_MAX_SEGMENT_ENTRIES=32768" "RPU_GRAPH_MAX_SEGMENT_COMMAND_MB=8"
    "RPU_GRAPH_MAX_SEGMENT_INSTRUCTION_MB=64"
    # Launch 1.2.0 reserves one arena per live Graph up front. The auto warmup
    # keeps every bucket's Vision, Prefill and seven Action Graphs (D0..D6):
    # 3 buckets x 9 = 27 today (space for the 384/448/512 request envelope).
    "RPU_GRAPH_ARENA_COUNT=${RPU_GRAPH_ARENA_COUNT:-48}"
    "LKN_MAX_BATCH_ENTRIES=131072" "LKN_KD_BUF_MB=32" "LKN_INSTR_BUF_MB=256"
    "WALL_QWEN35_WAIT_BOARD_IDLE=1"
    "PYTHONDONTWRITEBYTECODE=1" "PYTHONUNBUFFERED=1" "TOKENIZERS_PARALLELISM=false"
    "HF_HUB_OFFLINE=1" "TRANSFORMERS_OFFLINE=1" "HF_DATASETS_OFFLINE=1"
)
SERVER_ARGS=("$PYTHON_BIN" -u "$APP_DIR/server_yicheng.py"
    --checkpoint "$CHECKPOINT" --host "$SERVER_HOST" --port "$SERVER_PORT"
    --instruction "$INSTRUCTION" --num-flow-steps "$NFE" --rtc "${DUMP_ARGS[@]}"
    "${YICHENG_PRECISION_ARGS[@]}"
    # Build every reachable prefix bucket x RTC delay (D0..D6) before listening;
    # the client may send a longer instruction than the default and cross 448.
    --warmup-buckets "${WARMUP_BUCKETS:-auto}")

if [[ "$ACTION" == check ]]; then
    exec /usr/bin/env "${ENV_ARGS[@]}" "${SERVER_ARGS[@]}" --check-config
fi

mkdir -p "$STATE_DIR"
# Like the 5090 script: an owned live server is reported, not restarted.
if sudo test -f "$STATE_FILE"; then
    if sudo /usr/bin/python3 - "$STATE_FILE" "$SERVER_DUMP_ENABLED" "$SERVER_DUMP_DIR" "$SCRIPT_DIR/scripts" "$PRECISION" "$NFE" <<'PY'
from pathlib import Path
import sys
state, dump, directory, scripts = sys.argv[1], sys.argv[2] == "1", sys.argv[3], sys.argv[4]
sys.path.insert(0, scripts)
from wall_qwen35_server_process import load_record, matches
record = load_record(Path(state))
if record is None or not matches(record):
    raise SystemExit(1)
argv = record["argv"]
act_running = argv[argv.index("--action-precision") + 1] if "--action-precision" in argv else "fp16"
proc_env = {}
try:
    raw = Path(f"/proc/{record['pid']}/environ").read_bytes()
    for item in raw.split(b"\0"):
        if b"=" in item:
            k, v = item.split(b"=", 1)
            proc_env[k.decode("utf-8", "ignore")] = v.decode("utf-8", "ignore")
except OSError:
    pass
vis_running = proc_env.get("RPU_WALL_QWEN35_VISION_PRECISION", "fp16")
lang_running = proc_env.get("RPU_WALL_QWEN35_LANG_PRECISION", "fp16")
if act_running == "fp16" and vis_running == "fp16" and lang_running == "fp16":
    running = "fp16"
elif act_running == "mxint8" and vis_running == "fp16" and lang_running == "fp16":
    running = "action_mxint8"
elif act_running == "mxint8" and vis_running == "mxint8" and lang_running == "fp16":
    running = "mxint8"
elif act_running == "mxint8" and vis_running == "fp8_w8a8" and lang_running == "fp8_w8a8":
    running = "w8"
else:
    running = f"act={act_running},vis={vis_running},lang={lang_running}"
want_prec = "w8" if sys.argv[5] == "rpu_c3" else sys.argv[5]
if running != want_prec:
    print(f"Server already running with --prec {running}; stop it after the current test, then restart with --prec {sys.argv[5]}.")
    raise SystemExit(3)
steps = argv[argv.index("--num-flow-steps") + 1] if "--num-flow-steps" in argv else "8"
if steps != sys.argv[6]:
    print(f"Server already running with NFE {steps}; stop it after the current test, then restart with --nfe {sys.argv[6]}.")
    raise SystemExit(3)
if dump:
    if "--dump" not in argv:
        print("Server already running; dump is NOT enabled. Stop it after the current test, then restart with --dump.")
        raise SystemExit(3)
    if argv[argv.index("--dump-dir") + 1] != directory:
        print("Server already dumping to another directory; restart after the current test to change it.")
        raise SystemExit(3)
print(f"Already running: PID={record['pid']} ws://127.0.0.1:{record['port']} --prec {running} --nfe {steps}; log={record['log']}")
PY
    then exit 0
    elif [[ $? -eq 3 ]]; then exit 1
    fi
fi

sudo /usr/bin/env "${ENV_ARGS[@]}" "${MANAGER[@]}" start --state-dir "$STATE_DIR"     --host "$SERVER_HOST" --port "$SERVER_PORT" --timeout "$START_TIMEOUT" -- "${SERVER_ARGS[@]}"
SERVER_LOG="$(sudo /usr/bin/python3 -c 'import json,sys; print(json.load(open(sys.argv[1]))["log"])' "$STATE_FILE")"
sudo chown "$OWNER" -- "$SERVER_LOG"
ln -sfn -- "$SERVER_LOG" "$STATE_DIR/server.log"
echo "Ready: ws://$SERVER_HOST:$SERVER_PORT (--prec $PRECISION --nfe $NFE); health http://127.0.0.1:$SERVER_PORT/healthz"
echo "Log: $STATE_DIR/server.log"
(( SERVER_DUMP_ENABLED )) && echo "Dump: $SERVER_DUMP_DIR (root-owned until --stop)"
exit 0
