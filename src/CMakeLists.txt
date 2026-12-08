cmake_minimum_required(VERSION 3.18)
project(rpu_backend LANGUAGES CXX)

set(CMAKE_CXX_STANDARD 17)
set(CMAKE_POSITION_INDEPENDENT_CODE ON)

# Keep production source membership explicit.
set(RPU_CORE_SOURCES
    "${CMAKE_CURRENT_SOURCE_DIR}/core/fused_model_base.cpp"
    "${CMAKE_CURRENT_SOURCE_DIR}/core/fmb_three_stage_chunk_plan.cpp"
    "${CMAKE_CURRENT_SOURCE_DIR}/core/rpu_backend.cpp"
    "${CMAKE_CURRENT_SOURCE_DIR}/core/rpu_caching_allocator.cpp"
    "${CMAKE_CURRENT_SOURCE_DIR}/core/rpu_inflight.cpp"
    "${CMAKE_CURRENT_SOURCE_DIR}/core/rpu_runtime_extras.cpp"
    "${CMAKE_CURRENT_SOURCE_DIR}/core/rpu_runtime_state.cpp"
    "${CMAKE_CURRENT_SOURCE_DIR}/core/rpu_spm_allocator.cpp"
    "${CMAKE_CURRENT_SOURCE_DIR}/core/rpu_spm_pipeline.cpp"
)

set(RPU_FUSED_SOURCES
    "${CMAKE_CURRENT_SOURCE_DIR}/fused/rpu_qwen3_model.cpp"
    "${CMAKE_CURRENT_SOURCE_DIR}/fused/rpu_qwen3_5_model.cpp"
    "${CMAKE_CURRENT_SOURCE_DIR}/fused/rpu_gemma_model.cpp"
    "${CMAKE_CURRENT_SOURCE_DIR}/fused/rpu_gemma4_model.cpp"
    "${CMAKE_CURRENT_SOURCE_DIR}/fused/rpu_adarms_model.cpp"
    "${CMAKE_CURRENT_SOURCE_DIR}/fused/rpu_rhino_vla_model.cpp"
    "${CMAKE_CURRENT_SOURCE_DIR}/fused/rpu_pi05_model.cpp"
    "${CMAKE_CURRENT_SOURCE_DIR}/fused/rpu_pi05_denoise_step_model.cpp"
    "${CMAKE_CURRENT_SOURCE_DIR}/fused/rpu_wall_oss_action_step_model.cpp"
    "${CMAKE_CURRENT_SOURCE_DIR}/fused/rpu_lingbot_v2_moe_model.cpp"
    "${CMAKE_CURRENT_SOURCE_DIR}/fused/rpu_hyvla_vlm_model.cpp"
    "${CMAKE_CURRENT_SOURCE_DIR}/fused/rpu_hyvla_expert_model.cpp"
    "${CMAKE_CURRENT_SOURCE_DIR}/fused/rpu_siglip_model.cpp"
    "${CMAKE_CURRENT_SOURCE_DIR}/fused/rpu_hyvit2_vision_model.cpp"
    "${CMAKE_CURRENT_SOURCE_DIR}/fused/rpu_qwen3vl_vision_model.cpp"
    "${CMAKE_CURRENT_SOURCE_DIR}/fused/rpu_qwen3_5_vision_model.cpp"
    "${CMAKE_CURRENT_SOURCE_DIR}/fused/rpu_qwen25vl_vision_model.cpp"
    "${CMAKE_CURRENT_SOURCE_DIR}/fused/rpu_dinov3_vision_model.cpp"
    "${CMAKE_CURRENT_SOURCE_DIR}/fused/rpu_gr00t_dit_model.cpp"
    "${CMAKE_CURRENT_SOURCE_DIR}/fused/rpu_gr00t_vl_encoder_model.cpp"
    "${CMAKE_CURRENT_SOURCE_DIR}/fused/rpu_navdp_model.cpp"
)

set(RPU_GRAPH_SOURCES
    "${CMAKE_CURRENT_SOURCE_DIR}/graph/graph_infra.cpp"
    "${CMAKE_CURRENT_SOURCE_DIR}/graph/graph_register_census.cpp"
    "${CMAKE_CURRENT_SOURCE_DIR}/graph/graph_runtime.cpp"
    "${CMAKE_CURRENT_SOURCE_DIR}/graph/graph_runtime_capture.cpp"
    "${CMAKE_CURRENT_SOURCE_DIR}/graph/graph_runtime_child.cpp"
    "${CMAKE_CURRENT_SOURCE_DIR}/graph/graph_runtime_execute.cpp"
    "${CMAKE_CURRENT_SOURCE_DIR}/graph/graph_cpu_fallback_stub.cpp"
    "${CMAKE_CURRENT_SOURCE_DIR}/graph/graph_pybind.cpp"
    "${CMAKE_CURRENT_SOURCE_DIR}/graph/custom_cpu_fallback_dispatch.cpp"
    "${CMAKE_CURRENT_SOURCE_DIR}/graph/graph_spm_reset_guard.cpp"
)

set(RPU_OPS_SOURCES
    "${CMAKE_CURRENT_SOURCE_DIR}/ops/rpu_wall_qwen35_preprocess.cpp"
    "${CMAKE_CURRENT_SOURCE_DIR}/ops/rpu_action_prefix.cpp"
    "${CMAKE_CURRENT_SOURCE_DIR}/ops/rpu_argmax.cpp"
    "${CMAKE_CURRENT_SOURCE_DIR}/ops/rpu_bmm.cpp"
    "${CMAKE_CURRENT_SOURCE_DIR}/ops/rpu_cast.cpp"
    "${CMAKE_CURRENT_SOURCE_DIR}/ops/rpu_concat.cpp"
    "${CMAKE_CURRENT_SOURCE_DIR}/ops/rpu_conv2d.cpp"
    "${CMAKE_CURRENT_SOURCE_DIR}/ops/rpu_eltwise_binary.cpp"
    "${CMAKE_CURRENT_SOURCE_DIR}/ops/rpu_eltwise_unary.cpp"
    "${CMAKE_CURRENT_SOURCE_DIR}/ops/rpu_embedding.cpp"
    "${CMAKE_CURRENT_SOURCE_DIR}/ops/rpu_im2col.cpp"
    "${CMAKE_CURRENT_SOURCE_DIR}/ops/rpu_layernorm.cpp"
    "${CMAKE_CURRENT_SOURCE_DIR}/ops/rpu_linear.cpp"
    "${CMAKE_CURRENT_SOURCE_DIR}/ops/rpu_llama_kvcache.cpp"
    "${CMAKE_CURRENT_SOURCE_DIR}/ops/rpu_hyvla_merger.cpp"
    "${CMAKE_CURRENT_SOURCE_DIR}/ops/rpu_memcpy.cpp"
    "${CMAKE_CURRENT_SOURCE_DIR}/ops/rpu_moe_select.cpp"
    "${CMAKE_CURRENT_SOURCE_DIR}/ops/rpu_mrope.cpp"
    "${CMAKE_CURRENT_SOURCE_DIR}/ops/rpu_partial_mrope.cpp"
    "${CMAKE_CURRENT_SOURCE_DIR}/ops/rpu_l2norm.cpp"
    "${CMAKE_CURRENT_SOURCE_DIR}/ops/rpu_cumsum.cpp"
    "${CMAKE_CURRENT_SOURCE_DIR}/ops/rpu_unit_tril_inv.cpp"
    "${CMAKE_CURRENT_SOURCE_DIR}/ops/rpu_fla_conv1d.cpp"
    "${CMAKE_CURRENT_SOURCE_DIR}/ops/rpu_tile.cpp"
    "${CMAKE_CURRENT_SOURCE_DIR}/ops/rpu_slice.cpp"
    "${CMAKE_CURRENT_SOURCE_DIR}/ops/rpu_permute.cpp"
    "${CMAKE_CURRENT_SOURCE_DIR}/ops/rpu_gdn_recurrent.cpp"
    "${CMAKE_CURRENT_SOURCE_DIR}/ops/rpu_pad.cpp"
    "${CMAKE_CURRENT_SOURCE_DIR}/ops/rpu_reduce.cpp"
    "${CMAKE_CURRENT_SOURCE_DIR}/ops/rpu_rmsnorm.cpp"
    "${CMAKE_CURRENT_SOURCE_DIR}/ops/rpu_rope.cpp"
    "${CMAKE_CURRENT_SOURCE_DIR}/ops/rpu_rope_2d.cpp"
    "${CMAKE_CURRENT_SOURCE_DIR}/ops/rpu_all_gather.cpp"
    "${CMAKE_CURRENT_SOURCE_DIR}/ops/rpu_sdpa.cpp"
    "${CMAKE_CURRENT_SOURCE_DIR}/ops/rpu_sdpa_dispatch.cpp"
    "${CMAKE_CURRENT_SOURCE_DIR}/ops/rpu_sdpa_vctxlen.cpp"
    "${CMAKE_CURRENT_SOURCE_DIR}/ops/rpu_sdpa_minibatch.cpp"
    "${CMAKE_CURRENT_SOURCE_DIR}/ops/rpu_softmax.cpp"
    "${CMAKE_CURRENT_SOURCE_DIR}/ops/rpu_transpose.cpp"
)

add_library(rpu_backend SHARED
    ${RPU_CORE_SOURCES}
    ${RPU_FUSED_SOURCES}
    ${RPU_OPS_SOURCES}
    ${RPU_GRAPH_SOURCES}
)

target_link_libraries(rpu_backend PRIVATE ${TORCH_LIBRARIES})
# Optional source operator library. Reference-only builds retain their existing
# dependency set. The top-level build discovers this Python's SDK before Launch.
if(TARGET rpu_ops::rpu_ops)
    # Pin the exact source-operator library selected for this build.  The
    # Python loader reads this installed sidecar, verifies the candidate bytes,
    # and preloads that inode before executing the extension module.
    get_target_property(_rpu_ops_imported rpu_ops::rpu_ops IMPORTED)
    if(NOT _rpu_ops_imported)
        message(FATAL_ERROR
            "rpu_ops::rpu_ops must be an imported SDK target so its exact library identity can be pinned")
    endif()
    set(_rpu_ops_library "")
    if(CMAKE_BUILD_TYPE)
        string(TOUPPER "${CMAKE_BUILD_TYPE}" _rpu_ops_build_config)
        get_target_property(
            _rpu_ops_library rpu_ops::rpu_ops
            "IMPORTED_LOCATION_${_rpu_ops_build_config}")
    endif()
    if(NOT _rpu_ops_library OR NOT EXISTS "${_rpu_ops_library}")
        get_target_property(_rpu_ops_library rpu_ops::rpu_ops IMPORTED_LOCATION)
    endif()
    if(NOT _rpu_ops_library OR NOT EXISTS "${_rpu_ops_library}")
        get_target_property(_rpu_ops_configs rpu_ops::rpu_ops IMPORTED_CONFIGURATIONS)
        list(LENGTH _rpu_ops_configs _rpu_ops_config_count)
        if(_rpu_ops_config_count EQUAL 1)
            list(GET _rpu_ops_configs 0 _rpu_ops_only_config)
            string(TOUPPER "${_rpu_ops_only_config}" _rpu_ops_only_config)
            get_target_property(
                _rpu_ops_library rpu_ops::rpu_ops
                "IMPORTED_LOCATION_${_rpu_ops_only_config}")
        endif()
    endif()
    if(NOT _rpu_ops_library OR NOT EXISTS "${_rpu_ops_library}")
        message(FATAL_ERROR
            "rpu_ops::rpu_ops does not expose the imported library for this build configuration")
    endif()
    if(DEFINED rpu_ops_ABI_VERSION AND
       rpu_ops_ABI_VERSION MATCHES "^[1-9][0-9]*$")
        file(SHA256 "${_rpu_ops_library}" _rpu_ops_library_sha256)
        set(_rpu_ops_identity "${CMAKE_CURRENT_BINARY_DIR}/rpu_ops_identity.json")
        file(WRITE "${_rpu_ops_identity}"
            "{\n"
            "  \"schema\": \"rhinoforge-rpu-ops-identity-v1\",\n"
            "  \"abi_version\": ${rpu_ops_ABI_VERSION},\n"
            "  \"soname\": \"librpu_ops.so.${rpu_ops_ABI_VERSION}\",\n"
            "  \"sha256\": \"${_rpu_ops_library_sha256}\"\n"
            "}\n")
        install(FILES "${_rpu_ops_identity}" DESTINATION rpu_backend)
    else()
        message(STATUS
            "The selected legacy rpu_ops SDK has no ABI identity metadata; source selection will fail closed")
    endif()
    target_link_libraries(rpu_backend PRIVATE rpu_ops::rpu_ops)
    target_compile_definitions(rpu_backend PRIVATE RPU_HAS_SOURCE_OPS=1)
    include(CheckCXXSourceCompiles)
    include(CMakePushCheckState)
    cmake_push_check_state(RESET)
    set(CMAKE_REQUIRED_LIBRARIES rpu_ops::rpu_ops)
    # Recheck when reconfiguring against another installed SDK prefix.
    unset(RPU_OPS_HAS_VISION_ABI6 CACHE)
    unset(RPU_OPS_HAS_ACTION_PREFIX_ABI6 CACHE)
    unset(RPU_OPS_HAS_ACTION_ABI10 CACHE)
    unset(RPU_OPS_HAS_EMBEDDING_ABI6 CACHE)
    unset(RPU_OPS_HAS_CAUSAL_CACHE_FEATURES CACHE)
    unset(RPU_OPS_HAS_LANG_FEATURES CACHE)
    unset(RPU_OPS_HAS_LANG_PLANAR_GEMM CACHE)
    unset(RPU_OPS_HAS_LANG_COMPACT_QKV CACHE)
    unset(RPU_OPS_HAS_LANG_DYNAMIC_SCRATCH CACHE)
    unset(RPU_OPS_HAS_ACTION_FUSION CACHE)
    unset(RPU_OPS_HAS_ACTION_MXINT8 CACHE)
    unset(RPU_OPS_HAS_ACTION_MXINT8_SPM CACHE)
    unset(RPU_OPS_HAS_VISION_MXINT8 CACHE)
    unset(RPU_OPS_HAS_FP8_W8A8 CACHE)
    unset(RPU_OPS_HAS_VISION_FUSION CACHE)
    unset(RPU_OPS_HAS_VISION_SMALL_ITEMS_FUSION CACHE)
    check_cxx_source_compiles("#include <rpu_ops/kernel_abi.hpp>
#include <rpu_ops/attention_abi.hpp>
#include <rpu_ops/vision_projection.hpp>
#include <rpu_ops/vision_aux_abi.hpp>
static_assert(rpu_ops::abi::version >= 6);
int main() { return 0; }" RPU_OPS_HAS_VISION_ABI6)
    check_cxx_source_compiles("#include <rpu_ops/kernel_abi.hpp>
static_assert(rpu_ops::abi::version >= 6);
int main() {
  rpu_ops::abi::CopyPhysicalPrefixF16Args args{};
  return args.layers.size() == rpu_ops::abi::wall_action_full_attention_layers &&
         rpu_ops::abi::Entry::CopyPhysicalPrefixF16 ==
             rpu_ops::abi::Entry::CopyPhysicalPrefixF16 ? 0 : 1;
}" RPU_OPS_HAS_ACTION_PREFIX_ABI6)
    check_cxx_source_compiles("#include <rpu_ops/kernel_abi.hpp>
#include <rpu_ops/causal_attention_abi.hpp>
static_assert(rpu_ops::abi::version >= 10);
int main() {
  rpu_ops::abi::ActionGemmArgs gemm{
      rpu_ops::abi::ActionGemmKind::ColumnParallel, 0, 0, 256, 0};
  rpu_ops::abi::ActionMaskedSdpaArgs sdpa{};
  return gemm.kind == rpu_ops::abi::ActionGemmKind::ColumnParallel &&
         rpu_ops::abi::Entry::ActionSdpaMaskedM32D256F16 ==
             rpu_ops::abi::Entry::ActionSdpaMaskedM32D256F16 &&
         sdpa.kv_length == 0 ? 0 : 1;
}" RPU_OPS_HAS_ACTION_ABI10)
    check_cxx_source_compiles("#include <rpu_ops/kernel_abi.hpp>
static_assert(rpu_ops::abi::version >= 6);
int main() {
  rpu_ops::abi::GatherEmbeddingF16Args args{};
  auto plan = rpu_ops::abi::gather_embedding_f16(args);
  return plan.entry == rpu_ops::abi::Entry::GatherEmbeddingF16 ? 0 : 1;
}" RPU_OPS_HAS_EMBEDDING_ABI6)
    check_cxx_source_compiles("#include <rpu_ops/kernel_abi.hpp>
#include <rpu_ops/causal_attention_abi.hpp>
int main() {
  const auto plan = rpu_ops::abi::causal_cache_insert(
      {0, 384, 0, 0x100000, false});
  return plan.register_count == 6 && plan.cores == 8 ? 0 : 1;
}" RPU_OPS_HAS_CAUSAL_CACHE_FEATURES)
    check_cxx_source_compiles("#include <rpu_ops/kernel_abi.hpp>
#include <rpu_ops/causal_attention_abi.hpp>
#include <rpu_ops/conv_abi.hpp>
int main() {
  using rpu_ops::abi::Entry;
  const Entry entries[] = {
      Entry::RMSNormF16, Entry::LangQkv, Entry::LangQkvZba,
      Entry::TpQkvCompactF16, Entry::QkvExpandKvF16, Entry::LangGateUp,
      Entry::LangO, Entry::LangDown, Entry::CausalDepthwiseConvPrefill,
      Entry::CausalDepthwiseConvStep, Entry::CumsumFp16,
      Entry::UnitTrilInvFp16, Entry::BmmFp16Spm,
      Entry::BmmFp16SpmColCol128, Entry::BmmFp16SpmRowRow64,
      Entry::BmmFp16SpmRowCol64K64, Entry::BmmFp16SpmRowCol64K128,
      Entry::AllReduceResidual, Entry::Fill, Entry::Rope,
      Entry::KcacheInsertD256, Entry::VcacheInsertD256,
      Entry::CausalSdpaD256, Entry::CausalSdpaPrefixSpmD256,
      Entry::VcacheInsertStagedD256, Entry::SiluMulFp16};
  auto conv = &rpu_ops::abi::causal_depthwise_conv1d_prefill;
  auto cache = &rpu_ops::abi::causal_cache_insert;
  auto rope = &rpu_ops::abi::partial_rope_tp8;
  auto staged = &rpu_ops::abi::causal_value_cache_insert_staged;
  auto resident = &rpu_ops::abi::causal_sdpa_prefix_spm;
  return rpu_ops::abi::name(entries[0]) && conv && cache && rope && staged &&
         resident ? 0 : 1;
}" RPU_OPS_HAS_LANG_FEATURES)
    check_cxx_source_compiles("#include <rpu_ops/kernel_abi.hpp>
#include <array>
int main() {
  rpu_ops::abi::LangGemmArgs args{};
  args.entry = rpu_ops::abi::Entry::LangQkv;
  args.dst = {0x200000, 0x230000, 0x260000, 0x290000, 0, 0};
  args.src = 0;
  args.rows = 64;
  args.weight_ddr_bytes = 0x100000;
  const auto plan = rpu_ops::abi::lang_gemm(args);
  return plan.register_count == 13 && plan.cores == 8 ? 0 : 1;
}" RPU_OPS_HAS_LANG_PLANAR_GEMM)
    check_cxx_source_compiles("#include <rpu_ops/kernel_abi.hpp>
int main() {
  const auto compact = rpu_ops::abi::lang_gemm({
      rpu_ops::abi::Entry::TpQkvCompactF16,
      {0x200000, 0, 0, 0, 0, 0}, 0, 64, 0x100000});
  const auto expanded = rpu_ops::abi::qkv_expand_kv(
      {0x300000, 0x200000, 64});
  return compact.cores == 8 && compact.grid[0] == 20 &&
                 expanded.cores == 8 && expanded.grid[0] == 4
             ? 0 : 1;
}" RPU_OPS_HAS_LANG_COMPACT_QKV)
    check_cxx_source_compiles("#include <rpu_ops/lang_conv_silu_prefill_abi.hpp>
#include <rpu_ops/lang_gdr_prefill_abi.hpp>
int main() {
  auto conv = &rpu_ops::fusion::conv_silu_prefill;
  auto gdr = &rpu_ops::fusion::gdr_prefill;
  return conv && gdr ? 0 : 1;
}" RPU_OPS_HAS_LANG_FUSION)
    check_cxx_source_compiles("#include <rpu_ops/lang_gdr_prefill_abi.hpp>
static_assert(rpu_ops::fusion::gdr_scratch_bytes_for_rows(384) == 1185792);
static_assert(rpu_ops::fusion::gdr_scratch_bytes_for_rows(512) == 1581056);
int main() { return 0; }
" RPU_OPS_HAS_LANG_DYNAMIC_SCRATCH)
    check_cxx_source_compiles("#include <rpu_ops/action_fusion_abi.hpp>
int main() {
  rpu_ops::action_fusion::DownAllReduceNormArgs down{};
  down.next2_row = 0;
  auto gate_up = &rpu_ops::action_fusion::gate_up_silu;
  auto qkv = &rpu_ops::action_fusion::qkv_rope;
  return gate_up && qkv && down.w_out == 0 ? 0 : 1;
}" RPU_OPS_HAS_ACTION_FUSION)
    check_cxx_source_compiles("#include <rpu_ops/mxint8_abi.hpp>
int main() {
  rpu_ops::mxint8::DownAllReduceNormArgs down{};
  auto quant = &rpu_ops::mxint8::quant_rows;
  auto gate_up = &rpu_ops::mxint8::gate_up_silu;
  auto qkv = &rpu_ops::mxint8::qkv_rope;
  auto weights = &rpu_ops::mxint8::quant_col_weight;
  return quant && gate_up && qkv && weights ? 0 : 1;
}" RPU_OPS_HAS_ACTION_MXINT8)
    check_cxx_source_compiles("#include <rpu_ops/mxint8_abi.hpp>
int main() {
  auto gate_up = &rpu_ops::mxint8::gate_up_silu_spm;
  auto qkv = &rpu_ops::mxint8::qkv_rope_spm;
  auto down = &rpu_ops::mxint8::down_allreduce_rmsnorm_spm;
  return gate_up && qkv && down ? 0 : 1;
}" RPU_OPS_HAS_ACTION_MXINT8_SPM)
    check_cxx_source_compiles("#include <rpu_ops/kernel_abi.hpp>
#include <rpu_ops/vision_fusion_abi.hpp>
#include <rpu_ops/vision_projection.hpp>
#include <rpu_ops/mxint8_abi.hpp>
int main() {
  using rpu_ops::abi::Entry;
  auto qkv = &rpu_ops::abi::vision_qkv_rope_mxint8;
  auto up = &rpu_ops::abi::vision_up_gelu_mxint8;
  auto fc1 = &rpu_ops::abi::merger_fc1_gelu_mxint8;
  auto col1024 = &rpu_ops::mxint8::quant_col_weight;
  auto col4096 = &rpu_ops::mxint8::quant_col_weight_k4096;
  auto row1024 = &rpu_ops::mxint8::quant_row_weight_k1024;
  auto row4096 = &rpu_ops::mxint8::quant_row_weight_k4096;
  return qkv && up && fc1 && col1024 && col4096 && row1024 && row4096 &&
         Entry::VisionQkvRopeMxint8 != Entry::VisionO &&
         Entry::MergerFc2Mxint8 != Entry::MergerFc2 ? 0 : 1;
}" RPU_OPS_HAS_VISION_MXINT8)
    check_cxx_source_compiles("#include <rpu_ops/fp8_w8a8_abi.hpp>
int main() {
  auto qr = &rpu_ops::fp8_w8a8::quant_rows;
  auto lq = &rpu_ops::fp8_w8a8::lang_qkv;
  auto vq = &rpu_ops::fp8_w8a8::vision_qkv_rope;
  return qr && lq && vq ? 0 : 1;
}" RPU_OPS_HAS_FP8_W8A8)
    check_cxx_source_compiles("#include <rpu_ops/vision_fusion_abi.hpp>
int main() {
  using rpu_ops::abi::Entry;
  auto qkv = &rpu_ops::abi::vision_qkv_rope;
  auto up = &rpu_ops::abi::vision_up_gelu;
  auto attention = &rpu_ops::abi::vision_flash_attention_spm;
  auto reduce_norm = &rpu_ops::abi::vision_all_reduce_layernorm;
  return qkv && up && attention && reduce_norm &&
         Entry::VisionFlashAttentionSpmFusion != Entry::VisionQkvRopeFusion ? 0 : 1;
}" RPU_OPS_HAS_VISION_FUSION)
    check_cxx_source_compiles("#include <rpu_ops/vision_fusion_abi.hpp>
int main() {
  auto merger = &rpu_ops::abi::merger_fc1_gelu;
  auto embedding = &rpu_ops::abi::gather_embedding_tp8_f16;
  return merger && embedding ? 0 : 1;
}" RPU_OPS_HAS_VISION_SMALL_ITEMS_FUSION)
    cmake_pop_check_state()
    if(RPU_OPS_HAS_VISION_ABI6)
        target_compile_definitions(rpu_backend PRIVATE RPU_HAS_SOURCE_VISION=1)
    endif()
    if(RPU_OPS_HAS_ACTION_PREFIX_ABI6)
        target_compile_definitions(rpu_backend PRIVATE RPU_HAS_SOURCE_ACTION_PREFIX=1)
    endif()
    if(RPU_OPS_HAS_ACTION_ABI10)
        target_compile_definitions(rpu_backend PRIVATE RPU_HAS_SOURCE_ACTION=1)
    endif()
    if(RPU_OPS_HAS_EMBEDDING_ABI6)
        target_compile_definitions(rpu_backend PRIVATE RPU_HAS_SOURCE_EMBEDDING=1)
    endif()
    if(RPU_OPS_HAS_CAUSAL_CACHE_FEATURES)
        target_compile_definitions(rpu_backend PRIVATE RPU_HAS_SOURCE_CAUSAL_CACHE=1)
    endif()
    if(RPU_OPS_HAS_LANG_FEATURES)
        target_compile_definitions(rpu_backend PRIVATE
            RPU_HAS_SOURCE_LANG=1 RPU_OPS_HAS_RMSNORM=1)
    endif()
    if(RPU_OPS_HAS_LANG_PLANAR_GEMM)
        target_compile_definitions(rpu_backend PRIVATE
            RPU_HAS_SOURCE_LANG_PLANAR=1)
    endif()
    if(RPU_OPS_HAS_LANG_COMPACT_QKV)
        target_compile_definitions(rpu_backend PRIVATE
            RPU_HAS_SOURCE_LANG_COMPACT_QKV=1)
    endif()
    if(RPU_OPS_HAS_LANG_FUSION)
        target_compile_definitions(rpu_backend PRIVATE
            RPU_HAS_SOURCE_LANG_FUSION=1)
        if(RPU_OPS_HAS_LANG_DYNAMIC_SCRATCH)
            target_compile_definitions(rpu_backend PRIVATE
                RPU_HAS_SOURCE_LANG_DYNAMIC_SCRATCH=1)
        endif()
    endif()
    if(RPU_OPS_HAS_VISION_ABI6 AND RPU_OPS_HAS_VISION_FUSION)
        target_compile_definitions(rpu_backend PRIVATE
            RPU_HAS_SOURCE_VISION_FUSION=1)
        if(RPU_OPS_HAS_VISION_SMALL_ITEMS_FUSION)
            target_compile_definitions(rpu_backend PRIVATE
                RPU_HAS_SOURCE_VISION_SMALL_ITEMS_FUSION=1)
        endif()
        if(RPU_OPS_HAS_VISION_MXINT8)
            target_compile_definitions(rpu_backend PRIVATE
                RPU_HAS_SOURCE_VISION_MXINT8=1)
        endif()
        if(RPU_OPS_HAS_FP8_W8A8)
            target_compile_definitions(rpu_backend PRIVATE
                RPU_HAS_SOURCE_FP8_W8A8=1)
        endif()
    endif()
    if(RPU_OPS_HAS_ACTION_ABI10 AND RPU_OPS_HAS_ACTION_FUSION)
        target_compile_definitions(rpu_backend PRIVATE
            RPU_HAS_SOURCE_ACTION_FUSION=1)
        if(RPU_OPS_HAS_ACTION_MXINT8)
            target_compile_definitions(rpu_backend PRIVATE
                RPU_HAS_SOURCE_ACTION_MXINT8=1)
            if(RPU_OPS_HAS_ACTION_MXINT8_SPM)
                target_compile_definitions(rpu_backend PRIVATE
                    RPU_HAS_SOURCE_ACTION_MXINT8_SPM=1)
            endif()
        endif()
    endif()
endif()
option(RPU_BUILD_SOURCE_OPS_GRAPH_TEST "Include the board-only source-library Graph test hook" OFF)
if(RPU_BUILD_SOURCE_OPS_GRAPH_TEST)
    if(NOT TARGET rpu_ops::rpu_ops)
        message(FATAL_ERROR "The source Graph test requires rpu_ops_DIR")
    endif()
    target_sources(rpu_backend PRIVATE "${CMAKE_CURRENT_SOURCE_DIR}/../tests/source_ops_graph_smoke.cpp")
    target_sources(rpu_backend PRIVATE "${CMAKE_CURRENT_SOURCE_DIR}/../tests/source_rmsnorm_graph_smoke.cpp")
    target_sources(rpu_backend PRIVATE "${CMAKE_CURRENT_SOURCE_DIR}/../tests/source_causal_cache_graph_smoke.cpp")
    target_sources(rpu_backend PRIVATE "${CMAKE_CURRENT_SOURCE_DIR}/../tests/source_allreduce_graph_smoke.cpp")
    target_sources(rpu_backend PRIVATE "${CMAKE_CURRENT_SOURCE_DIR}/../tests/source_action_prefix_graph_smoke.cpp")
endif()
target_include_directories(rpu_backend PRIVATE
    ${TORCH_INCLUDE_DIRS}
    ${CMAKE_CURRENT_SOURCE_DIR}
    ${CMAKE_CURRENT_SOURCE_DIR}/core
    ${CMAKE_CURRENT_SOURCE_DIR}/fused
    ${CMAKE_CURRENT_SOURCE_DIR}/ops
    ${CMAKE_CURRENT_SOURCE_DIR}/graph
)

target_link_libraries(rpu_backend
    PRIVATE
    rhino_launch::rhino_launch
    rpu_api
    Hxil
)

set_target_properties(rpu_backend PROPERTIES
    PREFIX ""
    SUFFIX ".so"
    CXX_VISIBILITY_PRESET hidden
    VISIBILITY_INLINES_HIDDEN YES
)
