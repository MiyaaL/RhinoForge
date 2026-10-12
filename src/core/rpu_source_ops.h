#pragma once

#include <cstdlib>
#include <cstdint>
#include <stdexcept>
#include <string>
#include <string_view>

namespace rpu_source_ops {
enum class LangOp : std::uint64_t {
    RmsNorm = 1ULL << 0,
    Qkv = 1ULL << 1,
    QkvZba = 1ULL << 2,
    CompactQkv = 1ULL << 3,
    GateUp = 1ULL << 4,
    O = 1ULL << 5,
    Down = 1ULL << 6,
    Conv = 1ULL << 7,
    Scan = 1ULL << 8,
    Tril = 1ULL << 9,
    Bmm = 1ULL << 10,
    AllReduce = 1ULL << 11,
    Fill = 1ULL << 12,
    Rope = 1ULL << 13,
    Cache = 1ULL << 14,
    ResidentAttention = 1ULL << 15,
    Silu = 1ULL << 16,
    Slice = 1ULL << 17,
    Transpose = 1ULL << 18,
    Binary = 1ULL << 19,
    Scalar = 1ULL << 20,
    Unary = 1ULL << 21,
    Bcast = 1ULL << 22,
    L2norm = 1ULL << 23,
};

inline constexpr std::uint64_t lang_bit(LangOp op) {
    return static_cast<std::uint64_t>(op);
}

inline constexpr std::uint64_t kLangAllMask = (1ULL << 24) - 1;
// `all` chooses the ordinary-QKV layout. Compact QKV changes the intermediate
// layout and must be selected explicitly in a separate process.
inline constexpr std::uint64_t kLangDefaultAllMask =
    kLangAllMask & ~lang_bit(LangOp::CompactQkv);

// The generic SPM binary launcher is shared by several model families.
// Scope source dispatch to this model's language Graph construction only.
inline thread_local bool language_graph_build_active = false;
struct ScopedLanguageGraphBuild {
    bool previous;
    explicit ScopedLanguageGraphBuild(bool active)
        : previous(language_graph_build_active) {
        language_graph_build_active = active;
    }
    ~ScopedLanguageGraphBuild() { language_graph_build_active = previous; }
    ScopedLanguageGraphBuild(const ScopedLanguageGraphBuild&) = delete;
    ScopedLanguageGraphBuild& operator=(const ScopedLanguageGraphBuild&) = delete;
};

struct LangConfiguration {
    std::uint64_t mask = 0;

    bool selected(LangOp op) const { return (mask & lang_bit(op)) != 0; }
};

inline LangOp parse_lang_op(std::string_view token) {
    if (token == "rmsnorm") return LangOp::RmsNorm;
    if (token == "qkv") return LangOp::Qkv;
    if (token == "qkv_zba") return LangOp::QkvZba;
    if (token == "compact_qkv") return LangOp::CompactQkv;
    if (token == "gateup") return LangOp::GateUp;
    if (token == "o") return LangOp::O;
    if (token == "down") return LangOp::Down;
    if (token == "conv") return LangOp::Conv;
    if (token == "scan") return LangOp::Scan;
    if (token == "tril") return LangOp::Tril;
    if (token == "bmm") return LangOp::Bmm;
    if (token == "allreduce") return LangOp::AllReduce;
    if (token == "fill") return LangOp::Fill;
    if (token == "rope") return LangOp::Rope;
    if (token == "cache") return LangOp::Cache;
    if (token == "resident_attention") return LangOp::ResidentAttention;
    if (token == "silu") return LangOp::Silu;
    if (token == "slice") return LangOp::Slice;
    if (token == "transpose") return LangOp::Transpose;
    if (token == "binary") return LangOp::Binary;
    if (token == "scalar") return LangOp::Scalar;
    if (token == "unary") return LangOp::Unary;
    if (token == "bcast") return LangOp::Bcast;
    if (token == "l2norm") return LangOp::L2norm;
    throw std::invalid_argument(
        "RPU_QWEN35_LANG_SOURCE_OPS accepts only rmsnorm,qkv,qkv_zba,compact_qkv,gateup,o,down,conv,scan,tril,bmm,allreduce,fill,rope,cache,resident_attention,silu,slice,transpose,binary,scalar,unary,bcast,l2norm or all");
}

inline LangConfiguration parse_lang(const char* value, bool lang_enabled) {
    if (!lang_enabled) {
        if (value && *value) {
            throw std::invalid_argument(
                "RPU_QWEN35_LANG_SOURCE_OPS requires RPU_SOURCE_OPS=1 or lang");
        }
        return {};
    }
    // RPU_SOURCE_OPS=1 (or the diagnostic lang token) selects the complete
    // admitted language set. The per-operator list only narrows it for
    // component diagnostics.
    if (!value || !*value) return {kLangDefaultAllMask};
    const std::string text(value);
    if (text == "all") return {kLangDefaultAllMask};
    if (text.find("all") != std::string::npos) {
        std::size_t start = 0;
        while (start <= text.size()) {
            const auto comma = text.find(',', start);
            const auto token = text.substr(
                start, comma == std::string::npos ? comma : comma - start);
            if (token == "all") {
                throw std::invalid_argument(
                    "RPU_QWEN35_LANG_SOURCE_OPS=all cannot be combined with other selectors");
            }
            if (comma == std::string::npos) break;
            start = comma + 1;
        }
    }

    LangConfiguration config;
    std::size_t start = 0;
    while (true) {
        const auto comma = text.find(',', start);
        const auto token = text.substr(
            start, comma == std::string::npos ? comma : comma - start);
        const auto op = parse_lang_op(token);
        const auto bit = lang_bit(op);
        if (config.mask & bit) {
            throw std::invalid_argument(
                "RPU_QWEN35_LANG_SOURCE_OPS contains a duplicate selector: " + token);
        }
        config.mask |= bit;
        if (comma == std::string::npos) break;
        start = comma + 1;
    }
    if (config.selected(LangOp::Qkv) && config.selected(LangOp::CompactQkv)) {
        throw std::invalid_argument(
            "RPU_QWEN35_LANG_SOURCE_OPS cannot select qkv and compact_qkv together");
    }
    if (config.selected(LangOp::ResidentAttention) &&
        !config.selected(LangOp::Cache)) {
        throw std::invalid_argument(
            "RPU_QWEN35_LANG_SOURCE_OPS=resident_attention requires cache");
    }
    return config;
}

inline bool lang_selected(const LangConfiguration& config,
                          std::string_view selector) {
    if (selector == "all") {
        return (config.mask & kLangDefaultAllMask) == kLangDefaultAllMask;
    }
    return config.selected(parse_lang_op(selector));
}

struct Configuration {
    bool gelu = false, layernorm = false, rmsnorm = false, vision = false;
    bool action = false, action_prefix = false, embedding = false;
    bool causal_cache = false, lang = false;
    LangConfiguration lang_ops;
};
inline Configuration parse(const char* value) {
    Configuration config;
    if (!value || !*value) return config;
    const std::string text(value);
    if (text == "0") return config;
    if (text == "1") {
        config.vision = config.action = config.action_prefix = true;
        config.lang = true;
        return config;
    }
    // Named selectors remain available to standalone component diagnostics.
    std::size_t start = 0;
    while (true) {
        const auto comma = text.find(',', start);
        const auto token = text.substr(start, comma == std::string::npos ? comma : comma - start);
        if (token == "gelu") config.gelu = true;
        else if (token == "layernorm") config.layernorm = true;
        else if (token == "rmsnorm") config.rmsnorm = true;
        else if (token == "vision") config.vision = true;
        else if (token == "action") {
            config.action = true;
            config.action_prefix = true;
        }
        else if (token == "action_prefix") config.action_prefix = true;
        else if (token == "embedding") config.embedding = true;
        else if (token == "causal_cache") config.causal_cache = true;
        else if (token == "lang") config.lang = true;
        else throw std::invalid_argument(
            "RPU_SOURCE_OPS accepts 0 (reference), 1 (Vision+Language+Action source), "
            "or diagnostic selectors gelu,layernorm,rmsnorm,vision,action,action_prefix,embedding,causal_cache,lang or an empty value");
        if (comma == std::string::npos) break;
        start = comma + 1;
    }
    return config;
}
inline Configuration parse_configuration(const char* source_value,
                                         const char* lang_value) {
    auto config = parse(source_value);
    config.lang_ops = parse_lang(lang_value, config.lang);
    return config;
}
// Immutable for this process, including Graph BUILD/REPLAY and cache teardown.
inline const Configuration& configuration() {
    static const auto config = parse_configuration(
        std::getenv("RPU_SOURCE_OPS"),
        std::getenv("RPU_QWEN35_LANG_SOURCE_OPS"));
    return config;
}

// Process-cold diagnostic switch: two device programs replace the complete
// Wall prefill linear-attention mixer. Keep the unfused arm available for
// independent numerical and timing comparisons.
inline bool lang_fusion_enabled() {
    static const bool enabled = [] {
        const char* value = std::getenv("RPU_QWEN35_LANG_FUSION");
        if (!value || std::string_view(value) == "0") return false;
        if (std::string_view(value) != "1")
            throw std::invalid_argument("RPU_QWEN35_LANG_FUSION accepts only 0 or 1");
        const auto& source = configuration();
        if (!source.lang || source.lang_ops.mask != kLangDefaultAllMask)
            throw std::invalid_argument(
                "RPU_QWEN35_LANG_FUSION=1 requires the complete language source set");
        const char* fast = std::getenv("RPU_WALL_OSS_FAST_REPLAY");
        if (fast && fast[0] && fast[0] != '0' && fast[0] != 'f' && fast[0] != 'F')
            throw std::invalid_argument(
                "RPU_QWEN35_LANG_FUSION=1 requires RPU_WALL_OSS_FAST_REPLAY=0 "
                "so every replay rebinds the logical token length");
        return true;
    }();
    return enabled;
}

// Process-cold switch for the three fused Wall Action programs (gate/up+SiLU,
// q/k/v/gate+QK norm/M-RoPE, down/o+all-reduce+gate+next AdaRMSNorm). They are
// bit-identical to the unfused Action source chain, so they default on with
// Action source selection; RPU_QWEN35_ACTION_FUSION=0 keeps the unfused chain
// for comparisons and fallback.
inline bool action_fusion_enabled() {
    static const bool enabled = [] {
        const char* value = std::getenv("RPU_QWEN35_ACTION_FUSION");
        const std::string_view text = value ? value : "";
        if (text == "0") return false;
        if (!text.empty() && text != "1")
            throw std::invalid_argument("RPU_QWEN35_ACTION_FUSION accepts only 0 or 1");
        const bool explicit_on = text == "1";
        if (!configuration().action) {
            if (explicit_on)
                throw std::invalid_argument(
                    "RPU_QWEN35_ACTION_FUSION=1 requires Wall Action source "
                    "operators (RPU_SOURCE_OPS=1 or action)");
            return false;
        }
#ifdef RPU_HAS_SOURCE_ACTION_FUSION
        return true;
#else
        if (explicit_on)
            throw std::invalid_argument(
                "RPU_QWEN35_ACTION_FUSION=1 requires an rpu_ops SDK with "
                "rpu_ops/action_fusion_abi.hpp and a rebuilt RhinoForge");
        return false;
#endif
    }();
    return enabled;
}
inline bool action_fusion_explicit() {
    const char* value = std::getenv("RPU_QWEN35_ACTION_FUSION");
    return value && std::string_view(value) == "1";
}

// Process-cold switch for the four fused Wall Vision programs (Q/K/V
// projection + 2D RoPE, varlen attention reading K/V in place from SPM,
// fc1 + tanh GELU, and reduce + LayerNorm). They are bit-identical to the unfused
// Vision source chain, so they default on with Vision source selection;
// RPU_QWEN35_VISION_FUSION=0 keeps the unfused chain for comparisons and fallback.
inline bool vision_fusion_enabled() {
    static const bool enabled = [] {
        const char* value = std::getenv("RPU_QWEN35_VISION_FUSION");
        const std::string_view text = value ? value : "";
        if (text == "0") return false;
        if (!text.empty() && text != "1")
            throw std::invalid_argument("RPU_QWEN35_VISION_FUSION accepts only 0 or 1");
        const bool explicit_on = text == "1";
        if (!configuration().vision) {
            if (explicit_on)
                throw std::invalid_argument(
                    "RPU_QWEN35_VISION_FUSION=1 requires Wall Vision source "
                    "operators (RPU_SOURCE_OPS=1 or vision)");
            return false;
        }
#ifdef RPU_HAS_SOURCE_VISION_FUSION
        return true;
#else
        if (explicit_on)
            throw std::invalid_argument(
                "RPU_QWEN35_VISION_FUSION=1 requires an rpu_ops SDK with "
                "rpu_ops/vision_fusion_abi.hpp and a rebuilt RhinoForge");
        return false;
#endif
    }();
    return enabled;
}
// Older SDKs provide the four encoder fusions without the optional merger
// and TP8 embedding entries. Preserve their encoder path and load the two
// additional programs only when the corresponding headers were feature-probed.
inline bool vision_small_items_fusion_enabled() {
#ifdef RPU_HAS_SOURCE_VISION_SMALL_ITEMS_FUSION
    return vision_fusion_enabled();
#else
    return false;
#endif
}
}  // namespace rpu_source_ops

#ifdef RPU_HAS_SOURCE_OPS
#include <rpu_ops/kernel_abi.hpp>
#include <rpu_ops/library.hpp>
#ifdef RPU_HAS_SOURCE_CAUSAL_CACHE
#include <rpu_ops/causal_attention_abi.hpp>
#endif
#include <optional>

namespace rpu_source_ops {
// These paths are opt-in source integrations. Multi-core and unsupported
// layouts stay on the existing reference wrappers until separately validated.
inline std::optional<rpu_ops::abi::LaunchPlan> gelu_plan(
    bool enabled, std::uint32_t input, std::uint32_t output,
    std::int64_t elements, bool tanh, int cores) {
    if (!enabled || cores != 1 || elements <= 0 || elements > UINT32_MAX) return {};
    try {
        return rpu_ops::abi::gelu({rpu_ops::abi::local_spm_offset(output),
            rpu_ops::abi::local_spm_offset(input), static_cast<std::uint32_t>(elements),
            tanh ? rpu_ops::abi::GeluMode::Tanh : rpu_ops::abi::GeluMode::Erf});
    } catch (const std::invalid_argument&) { return {}; }
}
inline std::optional<rpu_ops::abi::LaunchPlan> layernorm_plan(
    bool enabled, std::uint32_t input, std::uint32_t output,
    std::uint32_t weight, std::uint32_t bias, std::int64_t rows,
    std::int64_t cols, double epsilon, bool has_skip, int cores) {
    if (!enabled || has_skip || cores != 1 || rows <= 0 || rows > 65535 ||
        cols <= 0 || cols > 65520) return {};
    try {
        return rpu_ops::abi::layernorm({rpu_ops::abi::local_spm_offset(output),
            rpu_ops::abi::local_spm_offset(input), rpu_ops::abi::local_spm_offset(weight),
            rpu_ops::abi::local_spm_offset(bias), static_cast<std::uint32_t>(rows),
            static_cast<std::uint32_t>(cols), true, static_cast<float>(epsilon)});
    } catch (const std::invalid_argument&) { return {}; }
}
#ifdef RPU_OPS_HAS_RMSNORM
// Diagnostic eight-core profile. The caller must reject a missing plan when
// selected: silently falling back would invalidate the stability experiment.
inline std::optional<rpu_ops::abi::LaunchPlan> rmsnorm_plan(
    bool enabled, std::uint32_t input, std::uint32_t output,
    std::uint32_t weight, std::int64_t rows, std::int64_t cols, double epsilon) {
    if (!enabled || rows <= 0 || rows > UINT32_MAX ||
        cols <= 0 || cols > UINT32_MAX) return {};
    try {
        return rpu_ops::abi::rmsnorm_f16({rpu_ops::abi::local_spm_offset(output),
            rpu_ops::abi::local_spm_offset(input), rpu_ops::abi::local_spm_offset(weight),
            static_cast<std::uint32_t>(rows), static_cast<std::uint32_t>(cols),
            static_cast<float>(epsilon)});
    } catch (const std::invalid_argument&) { return {}; }
}
#endif
#ifdef RPU_HAS_SOURCE_EMBEDDING
inline std::optional<rpu_ops::abi::LaunchPlan> embedding_plan(
    bool enabled, std::uint64_t ids_ddr_bytes,
    std::uint64_t vocab_ddr_bytes, std::uint32_t dst_spm_address,
    std::uint32_t vocab_rows, std::uint32_t valid_rows,
    std::uint32_t output_rows) {
    if (!enabled) return {};
    try {
        return rpu_ops::abi::gather_embedding_f16({
            ids_ddr_bytes, vocab_ddr_bytes,
            rpu_ops::abi::local_spm_offset(dst_spm_address), vocab_rows,
            valid_rows, output_rows});
    } catch (const std::invalid_argument&) { return {}; }
}
#endif

#ifdef RPU_HAS_SOURCE_CAUSAL_CACHE
// Exact Wall Qwen3.5 prefill candidate. Unsupported shapes retain the existing
// reference route. Once this exact profile is selected, ABI/address rejection
// is surfaced by the caller instead of silently changing implementations.
inline std::optional<rpu_ops::abi::LaunchPlan> causal_cache_plan(
    bool enabled, bool value, std::uint32_t source,
    std::uint64_t cache_ddr_bytes, std::int64_t rows,
    std::int64_t position, std::int64_t num_kv_heads,
    std::int64_t head_dim, int cores) {
    if (!enabled || rows < 64 || rows > 384 || rows % 64 != 0 ||
        position != 0 || num_kv_heads != 8 || head_dim != 256 || cores != 8)
        return {};
    return rpu_ops::abi::causal_cache_insert({
        rpu_ops::abi::local_spm_offset(source),
        static_cast<std::uint32_t>(rows),
        static_cast<std::uint32_t>(position), cache_ddr_bytes, value});
}
#endif
}  // namespace rpu_source_ops
#endif
