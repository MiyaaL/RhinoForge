#!/usr/bin/env bash
set -Eeuo pipefail
umask 077

SCRIPT_DIR="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd -P)"
# The served Yicheng (16685) sorting deployment (start_server_yicheng.sh)
# replayed on a held-out recorded Yicheng episode: same checkpoint, flow steps,
# RPU switches, rpu_ops binaries and environment, all from the shared profile.
# Differences are inherent to the protocol: no RTC (each request is one
# unpinned chunk compared with the recorded master-arm trajectory), the
# episode's own task text + meta block, and the non-RTC Graph/SDK budgets that
# the runtime selects; Graphs build on first use instead of a startup warmup.
# shellcheck source=scripts/yicheng_profile.sh
source "$SCRIPT_DIR/scripts/yicheng_profile.sh"
export ENV_SH="$YICHENG_ENV_SH"
export CHECKPOINT_PATH="$YICHENG_CHECKPOINT"
export NUM_INFERENCE_STEPS="$YICHENG_FLOW_STEPS"
export "${YICHENG_RPU_ENV[@]}"
# The server's librpu_ops, Launch library and operator asset: the installed
# rpu_ops prefix. RPU_OPS_ROOT stays the rpu_ops main checkout it was installed
# from, whose git state the runner records as provenance.
RPU_OPS_PREFIX="$(set +u; source "$ENV_SH" >/dev/null; yicheng_rpu_ops_prefix "$CONDA_PREFIX/bin/python")"
export RPU_OPS_ROOT="${RPU_OPS_ROOT:-$(cd -- "$SCRIPT_DIR/../rpu_ops" && pwd -P)}"
export RPU_OPS_LIBRARY="$RPU_OPS_PREFIX/lib/librpu_ops.so"
export RPU_KERNEL_LIB_PATH="$RPU_OPS_PREFIX/lib/rhinoOpLib_rhinoforge_v1.0.0.ref"
export RHINO_LAUNCH_LIB_DIR="$RPU_OPS_PREFIX/lib"

# --prec fp16|mxint8 (the server's option, from the shared profile) and
# --nfe N (cold Euler step count override, 1..10);
# every other argument goes to run_wall_qwen35_openloop.sh.
PRECISION="${PREC:-fp16}"
NFE="${NFE:-}"
FORWARD=()
while (($#)); do
    case "$1" in
        --prec)
            [[ $# -ge 2 && -n "$2" ]] || { echo '--prec requires fp16, action_mxint8, mxint8 or rpu_c3' >&2; exit 2; }
            PRECISION="$2"; shift 2 ;;
        --prec=*) PRECISION="${1#--prec=}"; shift ;;
        --nfe)
            [[ $# -ge 2 && -n "$2" ]] || { echo '--nfe requires an integer in 1..10' >&2; exit 2; }
            NFE="$2"; shift 2 ;;
        --nfe=*) NFE="${1#--nfe=}"; shift ;;
        *) FORWARD+=("$1"); shift ;;
    esac
done
set -- "${FORWARD[@]}"
yicheng_precision "$PRECISION" || exit 2
export "${YICHENG_PRECISION_ENV[@]}"
if [[ -n "$NFE" ]]; then
    [[ "$NFE" =~ ^[1-9][0-9]*$ && "$NFE" -le 10 ]]         || { echo "--nfe must be an integer in 1..10, got: $NFE" >&2; exit 2; }
    export NUM_INFERENCE_STEPS="$NFE"
fi

export DATASET_DIR="${DATASET_DIR:-/mnt/nvme/miyaa/work/dataset/20261203-day-desktop_sf_lg_sort_pkg_v3-lzy@MASTER_SLAVE_MODE@2026_12_03_11_53_34}"
export NOISE_SEED="${NOISE_SEED:-10236}"
export OUTPUT_DIR="${OUTPUT_DIR:-/mnt/nvme/miyaa/work/prof/wall_qwen35_yicheng_openloop_$(date +%Y%m%d_%H%M%S)_$$}"

for argument in "$@"; do
    case "$argument" in
        --help|-h)
            printf '%s\n' '益成 (16685) 快递分拣 open-loop：整条 held-out raw episode，H 从 checkpoint 读取，GT 从 anchor+1 开始。'
            printf '%s\n' '冻结 metadata 来自 openloop_meta.json；输出 run.log、report.json、meta.json 和预测/GT。'
            printf '%s\n' '运行配置与 start_server_yicheng.sh 共用 scripts/yicheng_profile.sh（checkpoint、步数、RPU 开关、rpu_ops 库），'
            printf '%s\n' '但 open-loop 不含 RTC、使用 episode 自带任务文本。沿用下列基础选项；--check/--dry-run 仅做板外输入检查。'
            printf '%s\n' '  --prec fp16|action_mxint8|mxint8|rpu_c3  精度（默认 fp16；rpu_c3 = Vision+Lang FP8 W8A8 + Action MXINT8）'
            printf '%s\n' "  --nfe N                  冷启动 Euler 步数 1..10（默认 ${YICHENG_FLOW_STEPS}，即 profile 的 YICHENG_FLOW_STEPS）"
            printf '%s\n' 'Profiling 默认关闭，指定目录才开启对应的 profile（会拉长时延，最终时延请不带 profiling 重跑）：'
            printf '%s\n' '  --torch-profile-dir DIR  每个请求一个 Torch trace'
            printf '%s\n' '  --hw-perf-dir DIR        r4 硬件 kernel/DMA Chrome trace'
            echo
            exec bash "$SCRIPT_DIR/run_wall_qwen35_openloop.sh" --help
            ;;
        --check|--dry-run)
            exec bash "$SCRIPT_DIR/run_wall_qwen35_openloop.sh"                 --evaluation-protocol sorting_raw_future "$@" --no-sudo
            ;;
    esac
done

# Keep the existing process-global lease throughout the launcher and inference.
# The Python runner additionally waits for actual device FDs/mappings immediately
# before installation. Other owners are never terminated.
BOARD_LEASE="$SCRIPT_DIR/skills/rhinoforge-kernel-opt/scripts/board_lease.py"
BOARD_JOURNAL=/tmp/rhinoforge-rpu-board-v3.lock
LAUNCHER=(bash "$SCRIPT_DIR/run_wall_qwen35_openloop.sh"
    --evaluation-protocol sorting_raw_future "$@")
if ((EUID == 0)) || [[ ! -e "$BOARD_JOURNAL" || -O "$BOARD_JOURNAL" ]]; then
    exec /usr/bin/python3 "$BOARD_LEASE" --timeout 86400 -- "${LAUNCHER[@]}"
fi
# board_lease.py only opens a journal owned by its effective user, and a sudo
# lease leaves it root-owned. Lease as root, then run the launcher as the caller
# with the variables that sudo strips or rewrites restored.
CALLER_ENV=("PATH=$PATH" "USER=$(id -un)" "LOGNAME=$(id -un)")
for name in PYTHONPATH LD_LIBRARY_PATH; do
    if [[ -v $name ]]; then
        CALLER_ENV+=("$name=${!name}")
    fi
done
exec sudo -n --preserve-env /usr/bin/python3 -I "$BOARD_LEASE" --timeout 86400 --     /usr/bin/setpriv --reuid="$(id -u)" --regid="$(id -g)" --init-groups --     /usr/bin/env -u SUDO_COMMAND -u SUDO_USER -u SUDO_UID -u SUDO_GID     "${CALLER_ENV[@]}" "${LAUNCHER[@]}"
