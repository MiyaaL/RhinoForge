# shellcheck shell=bash
# Yicheng (16685) package-sorting deployment
# (gzw_yc_v1116_meta_v1_c_qspeed_resume10k20k_1203/10_20000), sourced by
# start_server_yicheng.sh and run_wall_qwen35_yicheng_openloop.sh so the
# open loop measures the exact served model. Defines variables and helpers;
# runs nothing.
#
# Code comes from this RhinoForge checkout and rpu_ops main (../rpu_ops), both
# editable installs in the ENV_SH environment. rpu_ops supplies librpu_ops, the
# Launch library and the operator asset. Everything else is in the runtime dir.
YICHENG_RUNTIME_DIR="${RHINOFORGE_RUNTIME_DIR:-/mnt/nvme/miyaa/work/src/runtime}"
YICHENG_ENV_SH="${ENV_SH:-$YICHENG_RUNTIME_DIR/env.sh}"
YICHENG_CHECKPOINT="${CHECKPOINT_PATH:-/mnt/nvme/miyaa/work/ckpt/gzw_yc_v1116_meta_v1_c_qspeed_resume10k20k_1203/10_20000}"
# Saved scheduler keeps 10 steps; FP16 + 4NFE verified lossless vs 8NFE (use --nfe 8 to switch back).
YICHENG_FLOW_STEPS=4
# Source operators with Language, Vision and Action fusion (the M16 fused down
# program splits the clean RTC rows); RTC keeps the pre-reduce gate off. Each
# fused arm is byte-identical to its unfused arm on recorded requests; set
# RPU_QWEN35_VISION_FUSION, RPU_QWEN35_ACTION_FUSION or
# RPU_WALL_QWEN35_DEFERRED_GRAPHS to 0 to select that arm. The v1010/v1116
# Vision Graph signature follows the prefix bucket: retain one entry per bucket.
YICHENG_RPU_ENV=(
    "RPU_SOURCE_OPS=1" "WALL_QWEN35_OPT=1" "RPU_QWEN35_LANG_FUSION=1"
    "RPU_QWEN35_VISION_FUSION=${RPU_QWEN35_VISION_FUSION:-1}"
    "RPU_QWEN35_ACTION_FUSION=${RPU_QWEN35_ACTION_FUSION:-1}"
    "RPU_WALL_QWEN35_DEFERRED_GRAPHS=${RPU_WALL_QWEN35_DEFERRED_GRAPHS:-1}"
    "RPU_QWEN35_WALL_FUSED_SILU_MUL=0" "RPU_QWEN35_WALL_PREREDUCE_RESIDUAL_GATE=0"
    "RPU_FUSED_COEXIST_KEEP_PERSISTENT_GEN=1"
    "QWEN3_5_VISION_GRAPH_MAX_ENTRIES=8"
)

# --prec fp16|action_mxint8|mxint8|w8 (alias: rpu_c3).
#   fp16          : Action=fp16, Vision=fp16, Lang=fp16 (default)
#   action_mxint8 : Action=mxint8 (W8A16), Vision=fp16, Lang=fp16 (recommended P0)
#   mxint8        : Action=mxint8 (W8A16), Vision=mxint8 (W8A16), Lang=fp16 (compat)
# Set YICHENG_PRECISION_ENV (environment) and YICHENG_PRECISION_ARGS (server
# options) for one --prec value.
yicheng_precision() {
    case "$1" in
        fp16)
            YICHENG_PRECISION_ENV=(
                "RPU_WALL_QWEN35_ACTION_PRECISION=fp16"
                "RPU_WALL_QWEN35_VISION_PRECISION=fp16"
                "RPU_WALL_QWEN35_LANG_PRECISION=fp16"
            )
            YICHENG_PRECISION_ARGS=(--action-precision fp16) ;;
        action_mxint8)
            YICHENG_PRECISION_ENV=(
                "RPU_WALL_QWEN35_ACTION_PRECISION=mxint8"
                "RPU_WALL_QWEN35_VISION_PRECISION=fp16"
                "RPU_WALL_QWEN35_LANG_PRECISION=fp16"
            )
            YICHENG_PRECISION_ARGS=(--action-precision mxint8) ;;
        mxint8)
            YICHENG_PRECISION_ENV=(
                "RPU_WALL_QWEN35_ACTION_PRECISION=mxint8"
                "RPU_WALL_QWEN35_VISION_PRECISION=mxint8"
                "RPU_WALL_QWEN35_LANG_PRECISION=fp16"
            )
            YICHENG_PRECISION_ARGS=(--action-precision mxint8) ;;
        w8|rpu_c3)
            YICHENG_PRECISION_ENV=(
                "RPU_WALL_QWEN35_ACTION_PRECISION=mxint8"
                "RPU_WALL_QWEN35_VISION_PRECISION=fp8_w8a8"
                "RPU_WALL_QWEN35_LANG_PRECISION=fp8_w8a8"
                "RPU_WALL_QWEN35_ACTION_SPM_W=${RPU_WALL_QWEN35_ACTION_SPM_W:-1}"
            )
            YICHENG_PRECISION_ARGS=(--action-precision mxint8) ;;
        *) echo "--prec must be fp16, action_mxint8, mxint8 or w8, got: ${1:-<empty>}" >&2; return 2 ;;
    esac
}

# Print the installed rpu_ops SDK prefix for the given Python interpreter.
yicheng_rpu_ops_prefix() {
    "$1" -m rpu_ops --prefix         || { echo 'rpu_ops is not installed; run pip install -e . in rpu_ops main' >&2; return 1; }
}
