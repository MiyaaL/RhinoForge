"""Execute production Prefill declarations and the first-fit planner on the CPU."""
from pathlib import Path
import shutil
import subprocess

import pytest


ROOT = Path(__file__).resolve().parents[1]


def _section(source, start, end):
    return start + source.split(start, 1)[1].split(end, 1)[0]


@pytest.fixture(scope="module")
def planner_probe(tmp_path_factory):
    compiler = shutil.which("c++")
    if compiler is None:
        pytest.skip("C++ compiler is required for the native SPM planning contract")
    cpp = (ROOT / "src/fused/rpu_qwen3_5_model.cpp").read_text()
    allocator = (ROOT / "src/core/rpu_spm_allocator.cpp").read_text()
    helpers = (ROOT / "src/core/rpu_helpers.h").read_text()
    fmb = (ROOT / "src/core/fused_model_base.h").read_text()
    declarations = _section(cpp, "std::vector<BufferDecl> Qwen3_5Model::declare_buffers(",
                            "\n\nint64_t Qwen3_5Model::subclass_layout_hash()")
    first_fit = _section(allocator, "SpmAllocator::AliasedPlan SpmAllocator::plan_temporary_aliased(",
                         "\nstd::vector<uint32_t> SpmAllocator::alloc_temporary_aliased(")
    buffer_types = _section(fmb, "enum class StorageClass", "\nnamespace detail {")
    # Compile the real SDPA sizing functions too. These sections are pure host
    # arithmetic; the intervening launch/register wrappers are deliberately absent.
    sdpa_types = _section(helpers, "inline int64_t sdpa_tile_m_v16_initial(",
                         "// =============================================================================\n// Shared utility:")
    sdpa_tiling = _section(helpers, "inline bool sdpa_try_compute_tiling(",
                          "// Per-call operator-asset constraint check")
    harness = r'''
#include "rpu_spm_allocator.h"
#include <algorithm>
#include <array>
#include <cassert>
#include <cstdint>
#include <functional>
#include <iostream>
#include <map>
#include <optional>
#include <stdexcept>
#include <string>
#include <vector>
#define TORCH_CHECK(ok, ...) do { if (!(ok)) throw std::runtime_error("guard"); } while (0)
constexpr int NUM_CORES = 8, DWIDTH = 2;
constexpr int64_t kGdnPrefillPaddingCap = 127;
inline int64_t Align(int64_t n, int64_t a) { return (n+a-1)/a*a; }
inline int64_t CeilDiv(int64_t n, int64_t a) { return (n+a-1)/a; }
namespace c10 { struct Half {}; }
namespace at {
enum { kPrivateUse1, kHalf };
struct Tensor {
 bool present=false;
 bool defined() const { return present; }
 template<class T> T* data_ptr() const { return nullptr; }
 struct Device { int type() const { return kPrivateUse1; } };
 Device device() const { return {}; }
 int scalar_type() const { return kHalf; }
 bool is_contiguous() const { return true; }
 int dim() const { return 2; }
 int64_t size(int d) const { return d==0 ? 384 : 32; }
};
}
class FusedModelBase {};
struct LayoutContext { int64_t chunk_size=0; };
bool source_enabled=true, fusion_enabled=true, debug_export=false, ces_profile=false;
bool get_debug_export() { return debug_export; }
namespace rpu_source_ops { enum class LangOp { Rope, Cache, ResidentAttention, CompactQkv }; }
namespace qwen35_lang_attention_source {
 bool physical_prefill_bucket(int64_t n, int64_t maximum=384) { return n>=64 && n<=maximum && n%64==0; }
 bool selected(rpu_source_ops::LangOp, bool action) { return source_enabled && !action; }
}
namespace qwen35_lang_packed_source {
 bool selected(rpu_source_ops::LangOp) { return false; }
}
namespace qwen35_lang_source {
 bool fusion_enabled(bool action) { return ::fusion_enabled && !action; }
 uint64_t fusion_scratch_bytes(int64_t maximum=384) { return maximum==512 ? 1581056 : 1185792; }
}
template<class... Args> void rpu_launch_ddr_broadcast_spm_dma(Args...) {}
'''
    model = r'''
class Qwen3_5Model : public FusedModelBase {
public:
 int64_t h_=2048, intermediate_=6144;
 int64_t hidden_size() const { return h_; }
 int64_t intermediate_size() const { return intermediate_; }
 int64_t num_q_heads() const { return 8; }
 int64_t num_kv_heads() const { return 8; }
 int64_t head_dim() const { return 256; }
 int64_t num_layers() const { return 24; }
 int64_t attn_tp() const { return 8; }
 int action_sdpa_mask_type() const { return action_prefix_mask_.defined() ? 4 : 0; }
 SdpaConfig make_sdpa_config(int mask=1) const {
   return {SdpaKernelType::FLASH_ATTN_SPM,256,8,8,8,mask};
 }
 bool action_mode_=false, wall_action_mode_=false, wall_action_fusion_=false, wall_action_mxint8_=false, wall_lang_fp8_w8a8_=false, wall_action_w_spm_=false;
 int64_t action_w_stage_bytes_=0;
 bool wall_v1010_profile_=false;
 int64_t wall_max_prefix_rows() const { return wall_v1010_profile_ ? 512 : 384; }
 bool wall_action_rtc_enabled_=false, has_mrope_=true, has_qk_norm_=true, has_gdn_=true;
 int64_t rotary_dim_=64, action_len_=16, action_dim_pad_=64;
 int64_t gdn_nvh_=16, gdn_dk_=128, gdn_dv_=128, gdn_conv_dim_=6144, gdn_kc_=4;
 at::Tensor action_prefix_mask_, action_input_w_, action_input_b_, action_output_b_;
 at::Tensor prefill_cos_, prefill_sin_, final_norm_w_;
 struct LayerWeights { at::Tensor input_norm_w,post_norm_w,q_norm_w,k_norm_w; };
 std::vector<LayerWeights> layer_weights_{24};
 std::vector<bool> layer_is_full_=std::vector<bool>(24,true);
 std::vector<BufferDecl> declare_buffers(const LayoutContext&);
};
'''
    main = r'''
using Slots = std::map<std::string,std::pair<BufferDecl,uint32_t>>;
int64_t planned(const std::vector<BufferDecl>& decls, Slots* slots=nullptr) {
 std::vector<SpmAllocator::AllocRequest> requests;
 std::vector<BufferDecl> temps;
 for (const auto& d : decls) if (d.storage==StorageClass::Temp && !d.alias_of) {
   temps.push_back(d); requests.push_back({d.size,d.phase_start,d.phase_end,int(d.scope)});
 }
 const auto plan=SpmAllocator::plan_temporary_aliased(requests);
 for (size_t i=0;i<temps.size();++i) {
   if (slots) (*slots)[temps[i].name]={temps[i],plan.offsets[i]};
   for (size_t j=0;j<i;++j) {
     bool live=temps[i].phase_start<=temps[j].phase_end && temps[j].phase_start<=temps[i].phase_end;
     bool overlap=plan.offsets[i]<plan.offsets[j]+temps[j].size && plan.offsets[j]<plan.offsets[i]+temps[i].size;
     assert(!live || !overlap);
   }
 }
 return plan.peak_bytes;
}
void legacy_carry(std::vector<BufferDecl>& decls) {
 auto it=std::find_if(decls.begin(),decls.end(),[](const BufferDecl& d){return std::string(d.name)=="gdn_c_fused_cs";});
 if(it==decls.end()) return;
 auto carry=*it; decls.erase(it); carry.phase_start=12;
 auto value=std::find_if(decls.begin(),decls.end(),[](const BufferDecl& d){return std::string(d.name)=="gdn_c_value";});
 decls.insert(value+1,carry);
}
int main(int argc,char** argv) {
 const int rows=std::stoi(argv[1]); const std::string mode=argv[2];
 Qwen3_5Model m;
 if(mode=="ces" || mode=="ces_fp8") { ces_profile=true; m.wall_v1010_profile_=true; }
 if(mode=="ces_fp8" || mode=="fused_fp8") m.wall_lang_fp8_w8a8_=true;
 if(mode=="unfused") fusion_enabled=false;
 if(mode=="reference") { fusion_enabled=false; source_enabled=false; }
 if(mode=="action" || mode=="action_mxint8" || mode=="action_w_spm_1") {
   m.action_mode_=m.wall_action_mode_=m.wall_action_fusion_=true;
   m.wall_action_mxint8_=mode!="action";
   if(mode=="action_w_spm_1") { m.wall_action_w_spm_=true; m.action_w_stage_bytes_=811008; }
   m.has_gdn_=false; m.h_=1024; m.intermediate_=2048; m.action_len_=rows;
   m.action_prefix_mask_.present=m.action_input_w_.present=true;
 }
 auto decls=m.declare_buffers({rows}); Slots slots;
 auto peak=planned(decls,&slots);
 std::cout<<peak;
 if(mode=="ces" || mode=="ces_fp8") {
   int64_t persistent=0;
   for(const auto& d:decls) {
     if(d.storage==StorageClass::Persistent) persistent+=d.size;
     if(d.storage==StorageClass::PersistentPerLayer) persistent+=d.size*d.per_layer;
   }
   assert(rows<=512);
   if(rows>384) {
     const auto scratch=std::find_if(decls.begin(),decls.end(),[](const BufferDecl& d) {
       return std::string(d.name)=="gdn_c_fused_scratch"; });
     const auto output=std::find_if(decls.begin(),decls.end(),[](const BufferDecl& d) {
       return std::string(d.name)=="output"; });
     assert(scratch->alias_of && std::string(scratch->alias_of)=="input_norm");
     assert(output->alias_of && std::string(output->alias_of)=="input_norm");
     assert(qwen35_lang_source::fusion_scratch_bytes(512)<=uint64_t(rows*2048*2));
     assert(scratch->phase_start==13 && scratch->phase_end==15);
     assert(output->phase_start==3 && output->phase_end==6);
   }
   std::cout<<" "<<persistent;
 }
 if(mode=="fused" && rows>128) {
   const auto carry=slots.at("gdn_c_fused_cs");
   assert(carry.first.phase_start==11 && carry.first.phase_end==16);
   // Conv input history is read while history_out is written; carry must be
   // separate from pads, input history, all query/key/value outputs, and GDR state.
   for (const auto* name : {"gdn_cs","gdn_c_q_pad","gdn_c_k_pad","gdn_c_v_pad",
                           "gdn_c_query","gdn_c_key","gdn_c_value","gdn_state"}) {
     const auto input=slots.at(name);
     assert(carry.second+carry.first.size<=input.second || input.second+input.first.size<=carry.second);
   }
   // Every GDR operand must coexist with scratch and output for the entire
   // launch; only after it completes may the output projection reuse scratch.
   const auto scratch=slots.at("gdn_c_fused_scratch");
   const auto output=slots.at("gdn_c_gated");
   assert(scratch.first.phase_start==13 && scratch.first.phase_end==15);
   assert(output.first.phase_start==13 && output.first.phase_end==16);
   legacy_carry(decls);
   std::cout<<" "<<planned(decls);
 }
 assert(slots.count("sdpa_tmp")==1);
 std::cout<<"\n";
}
'''
    directory = tmp_path_factory.mktemp("wall-prefill-first-fit")
    source = directory / "probe.cpp"
    source.write_text(harness + buffer_types + sdpa_types + sdpa_tiling + model
                      + declarations + first_fit + main)
    executable = directory / "probe"
    subprocess.run([compiler, "-std=c++17", "-I", str(ROOT / "src/core"),
                    str(source), "-o", str(executable)],
                   check=True, capture_output=True, text=True)

    def run(rows, mode="fused"):
        completed = subprocess.run([str(executable), str(rows), mode],
                                   check=True, capture_output=True, text=True)
        return tuple(map(int, completed.stdout.split()))
    return run


@pytest.mark.parametrize("rows,peak", [(448, 6_193_152), (512, 7_077_888)])
def test_ces_envelope_real_planner_fits_all_three_component_owners(planner_probe, rows, peak):
    assert planner_probe(rows, "ces") == (peak, 290_816)
    # The target Vision path uses temporary residual + persistent DDR handoff.
    # This is the exact documented co-resident H16 persistent budget.
    available = 8_387_584 - (501_760 + 290_816 + 188_672) - 65_536
    assert available - peak >= 65_536


@pytest.mark.parametrize("rows,new_peak,old_peak", [
    (320, 5_090_560, 5_215_488), (384, 5_898_240, 6_235_392),
])
@pytest.mark.parametrize("horizon,action_persistent", [
    (16, 188_672), (32, 225_536),
])
def test_whole_bucket_fits_with_vision_language_and_action_persistent_spm(
        planner_probe, rows, new_peak, old_peak, horizon, action_persistent):
    assert planner_probe(rows) == (new_peak, old_peak)
    # Source Vision reserves the maximum 588-patch envelope. Both horizons keep
    # all three persistent manifests resident, including Action's H-sized
    # zero residual, input, and padding-velocity buffers.
    assert action_persistent == 188_672 + (horizon - 16) * (1024 * 2 + 2 * 64 * 2)
    persistent = 1_670_144 + 274_432 + action_persistent
    physical_capacity = 8 * 1024 * 1024 - 1024
    temporary_available = physical_capacity - persistent - 64 * 1024
    assert new_peak <= temporary_available
    if rows == 384:
        assert old_peak > temporary_available


@pytest.mark.parametrize("rows,peak", [
    (64, 2_452_736), (128, 3_603_712), (192, 3_575_040), (256, 4_332_800),
])
def test_small_or_split_bucket_keeps_legal_nonoverlapping_lifetimes(planner_probe, rows, peak):
    result = planner_probe(rows)
    assert result[0] == peak
    if rows > 128:
        assert result[1] == peak


@pytest.mark.parametrize("mode,rows,peak", [
    ("unfused", 320, 5_457_664), ("unfused", 384, 6_477_568),
    ("reference", 128, 2_792_704), ("action", 16, 289_280), ("action", 32, 442_368),
    ("action_mxint8", 16, 289_280),  # W8A16: FP16 activations, weights stay in DDR
])
def test_reference_unfused_and_action_manifests_remain_legal(planner_probe, mode, rows, peak):
    assert planner_probe(rows, mode) == (peak,)


@pytest.mark.parametrize("rows,fp16_peak", [(448, 6_193_152), (464, 6_414_336), (512, 7_077_888)])
def test_ces_fp8_w8a8_fits_within_zero_peak_budget(planner_probe, rows, fp16_peak):
    peak, persistent = planner_probe(rows, "ces_fp8")
    assert persistent == 290_816
    # Phase-scoped FP8 activation buffers + residual1-aliased down scratch
    # must stay within the co-resident H16 temporary budget with >=64 KiB margin.
    available = 8_387_584 - (501_760 + 290_816 + 188_672) - 65_536
    assert available - peak >= 65_536, f"rows={rows}: peak={peak}, available={available}"
    assert peak <= fp16_peak + 131_072, f"rows={rows}: peak={peak} vs fp16={fp16_peak}"


def test_action_w_spm_co_residency_with_m464_and_m448(planner_probe):
    """Verify 1 staged identity layer (811,008 B) co-resides cleanly with Yicheng M464 & M448."""
    assert planner_probe(16, "action_w_spm_1") == (289_280,)
    # Co-resident persistent = Vision (501,760) + Lang (290,816) + Action base (188,672) + 1 identity layer (811,008)
    persistent_total = 501_760 + 290_816 + 188_672 + 811_008
    available = 8_387_584 - persistent_total - 65_536
    # Verify M464 (Yicheng production bucket) and M448 both fit comfortably with >112 KiB headroom
    for rows in (448, 464):
        peak, _ = planner_probe(rows, "ces_fp8")
        assert available - peak >= 100_000, f"rows={rows}: peak={peak}, avail={available}"
