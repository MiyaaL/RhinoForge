# shellcheck shell=bash
# CES v1010 SF package-sorting deployment, sourced by start_server_shunfeng.sh and
# run_wall_qwen35_shunfeng_openloop.sh so the open loop measures the served model.
# Defines variables and one helper; runs nothing.
#
# Code comes from this RhinoForge checkout and rpu_ops main (../rpu_ops), both
# editable installs in the ENV_SH environment. rpu_ops supplies librpu_ops, the
# Launch library and the operator asset. Everything else is in the runtime dir.
SHUNFENG_RUNTIME_DIR="${RHINOFORGE_RUNTIME_DIR:-/mnt/nvme/miyaa/work/src/runtime}"
SHUNFENG_ENV_SH="${ENV_SH:-$SHUNFENG_RUNTIME_DIR/env.sh}"
SHUNFENG_CHECKPOINT="${CHECKPOINT_PATH:-/mnt/nvme/miyaa/work/ckpt/qwen35_2B_v1010_midtrain_30k}"
# CES keeps saved scheduler steps ten and serves eight.
SHUNFENG_FLOW_STEPS=8
# Source operators with Language, Vision and Action fusion (the M16 fused down
# program splits the clean RTC rows); RTC keeps the pre-reduce gate off. Each
# fused arm is byte-identical to its unfused arm on recorded requests; set
# RPU_QWEN35_VISION_FUSION, RPU_QWEN35_ACTION_FUSION or
# RPU_WALL_QWEN35_DEFERRED_GRAPHS to 0 to select that arm. The CES Vision
# Graph signature follows the prefix bucket: retain one entry per bucket (64..512).
SHUNFENG_RPU_ENV=(
    "RPU_SOURCE_OPS=1" "WALL_QWEN35_OPT=1" "RPU_QWEN35_LANG_FUSION=1"
    "RPU_QWEN35_VISION_FUSION=${RPU_QWEN35_VISION_FUSION:-1}"
    "RPU_QWEN35_ACTION_FUSION=${RPU_QWEN35_ACTION_FUSION:-1}"
    "RPU_WALL_QWEN35_DEFERRED_GRAPHS=${RPU_WALL_QWEN35_DEFERRED_GRAPHS:-1}"
    "RPU_QWEN35_WALL_FUSED_SILU_MUL=0" "RPU_QWEN35_WALL_PREREDUCE_RESIDUAL_GATE=0"
    "RPU_FUSED_COEXIST_KEEP_PERSISTENT_GEN=1"
    "QWEN3_5_VISION_GRAPH_MAX_ENTRIES=8"
)

# --prec fp16|mxint8. mxint8 selects MXINT8 W8A16 for every module that has an
# accuracy-checked MXINT8 path: the Action expert's GEMMs and the vision
# tower's, whose weights the device quantizes at startup from the loaded FP16
# weights. The language prefill GEMMs have no MXINT8 arm and stay FP16.
# Set SHUNFENG_PRECISION_ENV (environment) and SHUNFENG_PRECISION_ARGS (server
# options) for one --prec value.
shunfeng_precision() {
    case "$1" in
        fp16)
            SHUNFENG_PRECISION_ENV=(
                "RPU_WALL_QWEN35_ACTION_PRECISION=fp16"
                "RPU_WALL_QWEN35_VISION_PRECISION=fp16"
                "RPU_WALL_QWEN35_LANG_PRECISION=fp16"
            )
            SHUNFENG_PRECISION_ARGS=(--action-precision fp16) ;;
        action_mxint8)
            SHUNFENG_PRECISION_ENV=(
                "RPU_WALL_QWEN35_ACTION_PRECISION=mxint8"
                "RPU_WALL_QWEN35_VISION_PRECISION=fp16"
                "RPU_WALL_QWEN35_LANG_PRECISION=fp16"
            )
            SHUNFENG_PRECISION_ARGS=(--action-precision mxint8) ;;
        mxint8)
            SHUNFENG_PRECISION_ENV=(
                "RPU_WALL_QWEN35_ACTION_PRECISION=mxint8"
                "RPU_WALL_QWEN35_VISION_PRECISION=mxint8"
                "RPU_WALL_QWEN35_LANG_PRECISION=fp16"
            )
            SHUNFENG_PRECISION_ARGS=(--action-precision mxint8) ;;
        w8|rpu_c3)
            SHUNFENG_PRECISION_ENV=(
                "RPU_WALL_QWEN35_ACTION_PRECISION=mxint8"
                "RPU_WALL_QWEN35_VISION_PRECISION=fp8_w8a8"
                "RPU_WALL_QWEN35_LANG_PRECISION=fp8_w8a8"
                "RPU_WALL_QWEN35_ACTION_SPM_W=${RPU_WALL_QWEN35_ACTION_SPM_W:-1}"
            )
            SHUNFENG_PRECISION_ARGS=(--action-precision mxint8) ;;
        *) echo "--prec must be fp16, action_mxint8, mxint8 or w8, got: ${1:-<empty>}" >&2; return 2 ;;
    esac
}

# Print the installed rpu_ops SDK prefix for the given Python interpreter.
shunfeng_rpu_ops_prefix() {
    "$1" -m rpu_ops --prefix \
        || { echo 'rpu_ops is not installed; run pip install -e . in rpu_ops main' >&2; return 1; }
}
