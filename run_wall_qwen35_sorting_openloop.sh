#!/usr/bin/env bash
set -Eeuo pipefail
umask 077

SCRIPT_DIR="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd -P)"
export DATASET_DIR="${DATASET_DIR:-/mnt/nvme/miyaa/work/dataset/20260924-night-desktop_sf_fuzhou_sort_pkg_v3-_c2_empty_desktop@MASTER_SLAVE_MODE@2026_09_24_22_42_56}"
export CHECKPOINT_PATH="${CHECKPOINT_PATH:-/mnt/nvme/miyaa/work/ckpt/qwen35_2B_2606mid-v0929-all-direction/1_76693}"
export NOISE_SEED="${NOISE_SEED:-10236}"
export OUTPUT_DIR="${OUTPUT_DIR:-/mnt/nvme/miyaa/work/prof/wall_qwen35_sorting_openloop_$(date +%Y%m%d_%H%M%S)_$$}"

for argument in "$@"; do
    case "$argument" in
        --help|-h)
            printf '%s\n' '快递分拣 open-loop：整条 raw episode，H 从 checkpoint 读取，GT 从 anchor+1 开始。'
            printf '%s\n' '冻结 metadata 来自 openloop_meta.json；输出 run.log、report.json、meta.json 和预测/GT。'
            printf '%s\n' '沿用下列基础选项；--check/--dry-run 仅做板外输入检查。'
            exec bash "$SCRIPT_DIR/run_wall_qwen35_openloop.sh" --help
            ;;
        --check|--dry-run)
            exec bash "$SCRIPT_DIR/run_wall_qwen35_openloop.sh" \
                --evaluation-protocol sorting_raw_future "$@" --no-sudo
            ;;
    esac
done

# Keep the existing process-global lease throughout the launcher and inference.
# The Python runner additionally waits for actual device FDs/mappings immediately
# before installation. Other owners are never terminated.
exec /usr/bin/python3 "$SCRIPT_DIR/skills/rhinoforge-kernel-opt/scripts/board_lease.py" \
    --timeout 86400 -- bash "$SCRIPT_DIR/run_wall_qwen35_openloop.sh" \
    --evaluation-protocol sorting_raw_future "$@"
