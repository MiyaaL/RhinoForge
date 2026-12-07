#pragma once

// wall_qwen35_neon_preprocess.h
//
// 100% bit-exact ARM64 NEON (with scalar fallback) fused two-stage bicubic
// resize + normalization + temporal replication + spatial merge-block FP16/FP32
// patch packing for Wall Qwen3.5 (yicheng / ces-v1010 and legacy profiles).
//
// Algorithm bit-exactness guarantees:
//   - BicubicQuantMode::PillowInt32: exact Pillow 12.3 Resample.c algorithm
//     (Catmull-Rom cubic a=-0.5, separable H->uint8 then V->uint8,
//     precision_bits=22 int32 fixed-point weights, +(1<<(pb-1)) >> pb + clip8).
//   - BicubicQuantMode::TorchInt16: exact PyTorch 2.10 / Torchvision
//     _upsample_bicubic2d_aa uint8 CPU algorithm (Catmull-Rom cubic a=-0.5,
//     separable H->uint8 then V->uint8, dynamic int16 precision_bits <= 22,
//     +(1<<(pb-1)) >> pb + clip8).
//   - FP16 packing: exact bit-for-bit match to
//     c10::Half((float(u8) - 127.5f) / 127.5f) in merge-block patch order
//     [patches, 3, 2, 16, 16] == [patches, 1536].
//
// Standalone C++17 header: no PyTorch/ATen dependency required.

#include <algorithm>
#include <array>
#include <atomic>
#include <cmath>
#include <condition_variable>
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <memory>
#include <mutex>
#include <stdexcept>
#include <thread>
#include <vector>

#if !defined(WALL_QWEN35_NEON_FORCE_SCALAR) && (defined(__ARM_NEON) || defined(__aarch64__))
#define WALL_QWEN35_HAS_NEON 1
#include <arm_neon.h>
#if defined(__aarch64__) && defined(__linux__)
#include <asm/hwcap.h>
#include <sys/auxv.h>
#ifndef HWCAP_ASIMDDP
#define HWCAP_ASIMDDP (1 << 20)
#endif
#endif
#else
#define WALL_QWEN35_HAS_NEON 0
#endif

#if WALL_QWEN35_HAS_NEON && defined(__aarch64__) && \
    (defined(__ARM_FEATURE_DOTPROD) || (defined(__GNUC__) && !defined(__clang__) && (__GNUC__ >= 9)))
#define WALL_QWEN35_HAS_SDOT_CODEGEN 1
#else
#define WALL_QWEN35_HAS_SDOT_CODEGEN 0
#endif

namespace wall_qwen35_neon {

enum class BicubicQuantMode : uint8_t {
    PillowInt32 = 0,  // Exact Pillow 12.3 Resample.c (int32, pb=22)
    TorchInt16 = 1,   // Exact PyTorch 2.10 _upsample_bicubic2d_aa uint8 (int16, dynamic pb)
};

struct CameraSpec {
    const uint8_t* src_rgb = nullptr;             // Contiguous HWC uint8 RGB (or RGBX/RGBA if src_pixel_stride == 4)
    const uint8_t* const* src_row_ptrs = nullptr; // Optional array of src_h row pointers (e.g. Pillow image32)
    int src_w = 0;
    int src_h = 0;
    int src_row_stride = 0;            // Bytes per source row; 0 => src_w * src_pixel_stride
    int src_pixel_stride = 3;          // 3 (RGB) or 4 (RGBX/RGBA)
    int mid_w = 0;                     // Stage-1 width (e.g., 224)
    int mid_h = 0;                     // Stage-1 height (e.g., 128 or 160)
    int dst_w = 0;                     // Stage-2 width (e.g., 352 or 320; divisible by 32)
    int dst_h = 0;                     // Stage-2 height (e.g., 224; divisible by 32)
    uint16_t* dst_fp16 = nullptr;      // Output [patches, 1536] raw IEEE-754 float16 bits (set this OR dst_fp32)
    float* dst_fp32 = nullptr;         // Optional output [patches, 1536] float32
    BicubicQuantMode stage1_mode = BicubicQuantMode::PillowInt32;
    BicubicQuantMode stage2_mode = BicubicQuantMode::TorchInt16;
};

namespace detail {

static inline void cpu_relax() noexcept {
#if defined(__aarch64__)
    asm volatile("yield" ::: "memory");
#elif defined(__x86_64__) || defined(__i386__)
    asm volatile("pause" ::: "memory");
#else
    std::this_thread::yield();
#endif
}

static inline bool has_cpu_dotprod() noexcept {
#if WALL_QWEN35_HAS_SDOT_CODEGEN
#if defined(__ARM_FEATURE_DOTPROD)
    return true;
#elif defined(__aarch64__) && defined(__linux__)
    static const bool supported = (getauxval(AT_HWCAP) & HWCAP_ASIMDDP) != 0;
    return supported;
#else
    return false;
#endif
#else
    return false;
#endif
}

static inline uint8_t clip8_s32(int32_t v) noexcept {
    if (v <= 0) return 0;
    if (v >= 255) return 255;
    return static_cast<uint8_t>(v);
}

// Exact IEEE-754 float32 -> float16 round-to-nearest-even conversion (pure C++17).
static inline uint16_t f32_to_f16_rne(float value) noexcept {
    uint32_t bits = 0;
    std::memcpy(&bits, &value, sizeof(bits));
    const uint32_t sign = (bits >> 16) & 0x8000u;
    const uint32_t exp = (bits >> 23) & 0xFFu;
    const uint32_t mant = bits & 0x007FFFFFu;
    if (exp == 0xFFu) {
        if (mant == 0) return static_cast<uint16_t>(sign | 0x7C00u);
        uint32_t nan_mant = mant >> 13;
        return static_cast<uint16_t>(sign | 0x7C00u | (nan_mant ? nan_mant : 1u));
    }
    int32_t new_exp = static_cast<int32_t>(exp) - 127 + 15;
    if (new_exp >= 31) {
        return static_cast<uint16_t>(sign | 0x7C00u);
    }
    if (new_exp <= 0) {
        if (new_exp < -10) return static_cast<uint16_t>(sign);
        uint32_t full_mant = (0x00800000u | mant);
        int shift = 14 - new_exp;
        uint32_t half_mant = full_mant >> shift;
        uint32_t rem_mask = (1u << shift) - 1u;
        uint32_t rem = full_mant & rem_mask;
        uint32_t half = 1u << (shift - 1);
        if (rem > half || (rem == half && (half_mant & 1u))) {
            half_mant += 1u;
        }
        return static_cast<uint16_t>(sign | half_mant);
    }
    uint32_t half_mant = mant >> 13;
    uint32_t rem = mant & 0x1FFFu;
    if (rem > 0x1000u || (rem == 0x1000u && (half_mant & 1u))) {
        half_mant += 1u;
        if (half_mant == 0x0400u) {
            half_mant = 0;
            new_exp += 1;
            if (new_exp >= 31) return static_cast<uint16_t>(sign | 0x7C00u);
        }
    }
    return static_cast<uint16_t>(sign | (static_cast<uint32_t>(new_exp) << 10) | half_mant);
}

static inline const std::array<uint16_t, 256>& get_fp16_lut() noexcept {
    static const std::array<uint16_t, 256> kLut = []() {
        std::array<uint16_t, 256> lut{};
        for (int i = 0; i < 256; ++i) {
            const float f = (static_cast<float>(i) - 127.5f) / 127.5f;
            lut[static_cast<size_t>(i)] = f32_to_f16_rne(f);
        }
        return lut;
    }();
    return kLut;
}

static inline const std::array<float, 256>& get_fp32_lut() noexcept {
    static const std::array<float, 256> kLut = []() {
        std::array<float, 256> lut{};
        for (int i = 0; i < 256; ++i) {
            lut[static_cast<size_t>(i)] = (static_cast<float>(i) - 127.5f) / 127.5f;
        }
        return lut;
    }();
    return kLut;
}

// Catmull-Rom bicubic kernel (a = -0.5), matching Pillow Resample.c & PyTorch UpSampleKernel.cpp.
static inline double bicubic_filter(double x) noexcept {
    if (x < 0.0) x = -x;
    if (x < 1.0) {
        return ((1.5 * x - 2.5) * x) * x + 1.0;
    }
    if (x < 2.0) {
        return (((x - 5.0) * x + 8.0) * x - 4.0) * (-0.5);
    }
    return 0.0;
}

struct FilterTable {
    int in_size = 0;
    int out_size = 0;
    BicubicQuantMode mode = BicubicQuantMode::PillowInt32;
    int precision_bits = 22;
    int ksize = 0;
    int ksize_pad4 = 0;
    int ksize_pad16 = 0;
    bool is_identity = false;
    bool fits_i16 = false;
    bool can_sdot = false;
    bool sdot_fits_i32 = false;

    std::vector<int> bounds;         // [2 * out_size]: (xmin, xsize)
    std::vector<int32_t> weights_i32;  // [out_size * ksize_pad4]
    std::vector<int16_t> weights_i16;  // [out_size * ksize_pad4] when fits_i16

    // Exact 3-byte signed decomposition for ARM64 SDOT: w == w0 + 256*w1 + 65536*w2
    std::vector<int8_t> w0;          // [out_size * ksize_pad16]
    std::vector<int8_t> w1;          // [out_size * ksize_pad16]
    std::vector<int8_t> w2;          // [out_size * ksize_pad16]
    std::vector<int64_t> bias_sdot;  // [out_size]: (1 << (pb-1)) + 128 * sum(w)
    std::vector<int32_t> bias_sdot32;  // [out_size] when sdot_fits_i32
};

static inline std::shared_ptr<const FilterTable> build_filter_table(
    int in_size, int out_size, BicubicQuantMode mode) {
    if (in_size <= 0 || out_size <= 0) {
        throw std::invalid_argument("wall_qwen35_neon: image dimensions must be positive");
    }
    auto tbl = std::make_shared<FilterTable>();
    tbl->in_size = in_size;
    tbl->out_size = out_size;
    tbl->mode = mode;

    if (in_size == out_size) {
        tbl->is_identity = true;
        tbl->precision_bits = 14;
        tbl->ksize = 1;
        tbl->ksize_pad4 = 4;
        tbl->ksize_pad16 = 16;
        tbl->fits_i16 = true;
        tbl->can_sdot = false;
        tbl->bounds.resize(static_cast<size_t>(out_size) * 2);
        tbl->weights_i32.assign(static_cast<size_t>(out_size) * 4, 0);
        tbl->weights_i16.assign(static_cast<size_t>(out_size) * 4, 0);
        for (int xx = 0; xx < out_size; ++xx) {
            tbl->bounds[static_cast<size_t>(xx) * 2 + 0] = xx;
            tbl->bounds[static_cast<size_t>(xx) * 2 + 1] = 1;
            tbl->weights_i32[static_cast<size_t>(xx) * 4] = 1 << 14;
            tbl->weights_i16[static_cast<size_t>(xx) * 4] = static_cast<int16_t>(1 << 14);
        }
        return tbl;
    }

    const double scale = static_cast<double>(in_size) / static_cast<double>(out_size);
    const double filterscale = (scale < 1.0) ? 1.0 : scale;
    const double support = 2.0 * filterscale;
    const double inv_filterscale = 1.0 / filterscale;
    const int max_ksize = static_cast<int>(std::ceil(support)) * 2 + 1;

    std::vector<double> kk(static_cast<size_t>(out_size) * static_cast<size_t>(max_ksize), 0.0);
    tbl->bounds.resize(static_cast<size_t>(out_size) * 2);

    int actual_max_ksize = 0;
    double max_abs_w = 0.0;
    double max_pos_w = 0.0;

    for (int xx = 0; xx < out_size; ++xx) {
        const double center = (static_cast<double>(xx) + 0.5) * scale;
        int xmin = static_cast<int>(center - support + 0.5);
        if (xmin < 0) xmin = 0;
        int xmax = static_cast<int>(center + support + 0.5);
        if (xmax > in_size) xmax = in_size;
        const int xsize = xmax - xmin;

        tbl->bounds[static_cast<size_t>(xx) * 2 + 0] = xmin;
        tbl->bounds[static_cast<size_t>(xx) * 2 + 1] = xsize;
        if (xsize > actual_max_ksize) actual_max_ksize = xsize;

        double* krow = &kk[static_cast<size_t>(xx) * static_cast<size_t>(max_ksize)];
        double ww = 0.0;
        for (int x = 0; x < xsize; ++x) {
            const double w = bicubic_filter(
                (static_cast<double>(x + xmin) - center + 0.5) * inv_filterscale);
            krow[x] = w;
            ww += w;
        }
        for (int x = 0; x < xsize; ++x) {
            const double nw = krow[x] / ww;
            krow[x] = nw;
            if (nw > max_pos_w) max_pos_w = nw;
            const double aw = std::abs(nw);
            if (aw > max_abs_w) max_abs_w = aw;
        }
    }

    int pb = 22;
    if (mode == BicubicQuantMode::PillowInt32) {
        // Pillow Resample.c normalize_coeffs_8bpc: precision_bits = 32 - 8 - 2 = 22.
        pb = 22;
        while (pb > 0) {
            const double scaled = 0.5 + max_pos_w * static_cast<double>(1LL << pb);
            if (scaled < static_cast<double>(1LL << 23)) break;
            --pb;
        }
    } else {
        // PyTorch UpSampleKernel.cpp _compute_weights_uint8: max int16 precision <= 22.
        pb = 0;
        for (; pb < 22; ++pb) {
            const int64_t next_val =
                static_cast<int64_t>(0.5 + max_abs_w * static_cast<double>(1LL << (pb + 1)));
            if (next_val >= (1LL << 15)) break;
        }
    }

    tbl->precision_bits = pb;
    tbl->ksize = actual_max_ksize;
    tbl->ksize_pad4 = (actual_max_ksize + 3) & ~3;
    tbl->ksize_pad16 = (actual_max_ksize + 15) & ~15;

    tbl->weights_i32.assign(
        static_cast<size_t>(out_size) * static_cast<size_t>(tbl->ksize_pad4), 0);

    const double qscale = static_cast<double>(1LL << pb);
    int32_t max_q_abs = 0;
    for (int xx = 0; xx < out_size; ++xx) {
        const int xsize = tbl->bounds[static_cast<size_t>(xx) * 2 + 1];
        const double* krow = &kk[static_cast<size_t>(xx) * static_cast<size_t>(max_ksize)];
        int32_t* qrow = &tbl->weights_i32[static_cast<size_t>(xx) * static_cast<size_t>(tbl->ksize_pad4)];
        for (int x = 0; x < xsize; ++x) {
            const double v = krow[x];
            const int32_t q = (v < 0.0) ? static_cast<int32_t>(-0.5 + v * qscale)
                                        : static_cast<int32_t>(0.5 + v * qscale);
            qrow[x] = q;
            const int32_t aq = q < 0 ? -q : q;
            if (aq > max_q_abs) max_q_abs = aq;
        }
    }

    tbl->fits_i16 = (max_q_abs <= 32767);
    if (tbl->fits_i16) {
        tbl->weights_i16.assign(
            static_cast<size_t>(out_size) * static_cast<size_t>(tbl->ksize_pad4), 0);
        for (size_t i = 0; i < tbl->weights_i32.size(); ++i) {
            tbl->weights_i16[i] = static_cast<int16_t>(tbl->weights_i32[i]);
        }
    }

    // Build exact 3-byte SDOT decomposition when |w| <= 8,355,839 (127*65536 + 127*256 + 127).
    tbl->can_sdot = (!tbl->fits_i16) && (max_q_abs <= 8355839);
    if (tbl->can_sdot) {
        const size_t n16 = static_cast<size_t>(out_size) * static_cast<size_t>(tbl->ksize_pad16);
        tbl->w0.assign(n16, 0);
        tbl->w1.assign(n16, 0);
        tbl->w2.assign(n16, 0);
        tbl->bias_sdot.assign(static_cast<size_t>(out_size), 0);
        tbl->bias_sdot32.assign(static_cast<size_t>(out_size), 0);
        const int64_t round_bias = 1LL << (pb - 1);
        bool all_fit_i32 = true;
        for (int xx = 0; xx < out_size; ++xx) {
            const int xsize = tbl->bounds[static_cast<size_t>(xx) * 2 + 1];
            const int32_t* qrow =
                &tbl->weights_i32[static_cast<size_t>(xx) * static_cast<size_t>(tbl->ksize_pad4)];
            const size_t base = static_cast<size_t>(xx) * static_cast<size_t>(tbl->ksize_pad16);
            int64_t wsum = 0;
            int64_t abs_s0 = 0, abs_s1 = 0, abs_s2 = 0;
            for (int x = 0; x < xsize; ++x) {
                const int32_t w = qrow[x];
                wsum += w;
                const int8_t b0 = static_cast<int8_t>(w & 0xFF);
                const int32_t r1 = (w - static_cast<int32_t>(b0)) >> 8;
                const int8_t b1 = static_cast<int8_t>(r1 & 0xFF);
                const int32_t r2 = (r1 - static_cast<int32_t>(b1)) >> 8;
                const int8_t b2 = static_cast<int8_t>(r2);
                tbl->w0[base + static_cast<size_t>(x)] = b0;
                tbl->w1[base + static_cast<size_t>(x)] = b1;
                tbl->w2[base + static_cast<size_t>(x)] = b2;
                abs_s0 += std::abs(static_cast<int64_t>(b0));
                abs_s1 += std::abs(static_cast<int64_t>(b1));
                abs_s2 += std::abs(static_cast<int64_t>(b2));
            }
            const int64_t bias = round_bias + (wsum << 7);
            tbl->bias_sdot[static_cast<size_t>(xx)] = bias;
            tbl->bias_sdot32[static_cast<size_t>(xx)] = static_cast<int32_t>(bias);
            // Worst-case triangle-inequality check guarantees zero signed int32 overflow
            // at every intermediate step (s1<<8, s2<<16, and partial sums).
            const int64_t max_p0 = 128LL * abs_s0;
            const int64_t max_p1 = (128LL * abs_s1) << 8;
            const int64_t max_p2 = (128LL * abs_s2) << 16;
            if (std::abs(bias) + max_p0 + max_p1 + max_p2 >= 2147000000LL) {
                all_fit_i32 = false;
            }
        }
        tbl->sdot_fits_i32 = all_fit_i32;
    }

    return tbl;
}

class FilterTableCache {
public:
    static FilterTableCache& instance() {
        static FilterTableCache cache;
        return cache;
    }

    std::shared_ptr<const FilterTable> get(int in_size, int out_size, BicubicQuantMode mode) {
        const uint64_t key = make_key(in_size, out_size, mode);
        std::lock_guard<std::mutex> lk(mu_);
        for (const auto& entry : entries_) {
            if (entry.key == key) return entry.table;
        }
        auto tbl = build_filter_table(in_size, out_size, mode);
        if (entries_.size() >= 64) {
            entries_.erase(entries_.begin());
        }
        entries_.push_back({key, tbl});
        return tbl;
    }

private:
    struct Entry {
        uint64_t key;
        std::shared_ptr<const FilterTable> table;
    };
    static uint64_t make_key(int in_size, int out_size, BicubicQuantMode mode) noexcept {
        return (static_cast<uint64_t>(static_cast<uint32_t>(in_size)) << 33) |
               (static_cast<uint64_t>(static_cast<uint32_t>(out_size)) << 2) |
               static_cast<uint64_t>(mode);
    }
    std::mutex mu_;
    std::vector<Entry> entries_;
};

// ============================================================================
// Persistent Low-Latency Worker Pool (spin-then-sleep, zero per-call allocs)
// ============================================================================
class WorkerPool {
public:
    using JobFn = void (*)(void*, int);

    static WorkerPool& instance() {
        static WorkerPool pool;
        return pool;
    }

    static int default_num_threads() noexcept {
        static const int kDefault = []() {
            if (const char* env = std::getenv("WALL_QWEN35_NEON_THREADS")) {
                const int parsed = std::atoi(env);
                if (parsed >= 1 && parsed <= 64) return parsed;
            }
            const unsigned hc = std::thread::hardware_concurrency();
            if (hc == 0) return 4;
            return static_cast<int>(std::min<unsigned>(hc, 12u));
        }();
        return kDefault;
    }

    struct ScratchArena {
        std::vector<uint8_t> stage1_h_buf;
        std::vector<uint8_t> stage2_h_buf;
    };

    // Acquires exclusive access to the pool + reusable scratch arena (ensuring capacity
    // before waking workers!) and runs fn(scratch, tid, total_threads).
    template <typename Fn>
    void execute(int num_threads, size_t min_s1_bytes, size_t min_s2_bytes, Fn&& fn) {
        const int hw = std::max(1, static_cast<int>(std::thread::hardware_concurrency()));
        int T = (num_threads > 0) ? num_threads : default_num_threads();
        T = std::max(1, std::min(T, std::min(hw, 32)));

        std::lock_guard<std::mutex> call_lk(call_mu_);
        if (scratch_.stage1_h_buf.size() < min_s1_bytes) {
            scratch_.stage1_h_buf.resize(min_s1_bytes);
        }
        if (scratch_.stage2_h_buf.size() < min_s2_bytes) {
            scratch_.stage2_h_buf.resize(min_s2_bytes);
        }
        if (T == 1) {
            fn(scratch_, 0, 1);
            return;
        }

        const int num_bg = T - 1;
        ensure_workers(num_bg);

        struct Ctx {
            ScratchArena* scratch;
            Fn* fn;
            int total_threads;
        } ctx{&scratch_, &fn, T};

        Job job{
            [](void* p, int tid) {
                auto* c = static_cast<Ctx*>(p);
                (*c->fn)(*c->scratch, tid, c->total_threads);
            },
            &ctx,
        };

        {
            std::lock_guard<std::mutex> lk(mu_);
            job_ = &job;
            done_workers_.store(0, std::memory_order_relaxed);
            const uint64_t next_epoch = (state_.load(std::memory_order_relaxed) >> 16) + 1;
            const uint64_t next_state = (next_epoch << 16) | static_cast<uint64_t>(num_bg);
            state_.store(next_state, std::memory_order_release);
        }
        cv_.notify_all();

        job.fn(job.ctx, 0);

        while (done_workers_.load(std::memory_order_acquire) < num_bg) {
            cpu_relax();
        }
    }

    ~WorkerPool() {
        {
            std::lock_guard<std::mutex> lk(mu_);
            stop_.store(true, std::memory_order_release);
        }
        cv_.notify_all();
        for (auto& t : workers_) {
            if (t.joinable()) t.join();
        }
    }

private:
    struct Job {
        JobFn fn;
        void* ctx;
    };

    WorkerPool() = default;

    void ensure_workers(int needed) {
        if (static_cast<int>(workers_.size()) >= needed) return;
        const uint64_t cur_epoch = state_.load(std::memory_order_acquire) >> 16;
        while (static_cast<int>(workers_.size()) < needed) {
            const int wid = static_cast<int>(workers_.size());
            workers_.emplace_back(&WorkerPool::worker_loop, this, wid, cur_epoch);
        }
    }

    void worker_loop(int wid, uint64_t initial_epoch) {
        uint64_t my_epoch = initial_epoch;
        while (true) {
            uint64_t st = state_.load(std::memory_order_acquire);
            uint64_t cur_epoch = st >> 16;
            if (cur_epoch == my_epoch) {
                for (int s = 0; s < 1024; ++s) {
                    cpu_relax();
                    st = state_.load(std::memory_order_acquire);
                    cur_epoch = st >> 16;
                    if (cur_epoch != my_epoch || stop_.load(std::memory_order_acquire)) break;
                }
                if (cur_epoch == my_epoch) {
                    std::unique_lock<std::mutex> lk(mu_);
                    cv_.wait(lk, [&] {
                        return stop_.load(std::memory_order_acquire) ||
                               (state_.load(std::memory_order_acquire) >> 16) != my_epoch;
                    });
                    st = state_.load(std::memory_order_acquire);
                    cur_epoch = st >> 16;
                }
            }
            if (stop_.load(std::memory_order_acquire)) return;
            my_epoch = cur_epoch;
            const int active = static_cast<int>(st & 0xFFFFu);
            if (wid < active) {
                Job* j = job_;
                j->fn(j->ctx, wid + 1);
                done_workers_.fetch_add(1, std::memory_order_release);
            }
        }
    }

    std::mutex call_mu_;
    ScratchArena scratch_;

    std::mutex mu_;
    std::condition_variable cv_;
    std::atomic<uint64_t> state_{0};  // (epoch << 16) | active_workers
    std::atomic<bool> stop_{false};
    std::atomic<int> done_workers_{0};
    Job* job_ = nullptr;
    std::vector<std::thread> workers_;
};

// Simple single-use atomic spin barrier for intra-call phases (T threads).
struct SpinBarrier {
    std::atomic<int> count{0};
    void arrive_and_wait(int total_threads) noexcept {
        if (total_threads <= 1) return;
        count.fetch_add(1, std::memory_order_acq_rel);
        while (count.load(std::memory_order_acquire) < total_threads) {
            cpu_relax();
        }
    }
};

// ============================================================================
// Deinterleave Helpers: HWC RGB/RGBX -> Planar R, G, B (optional XOR 0x80 for SDOT)
// ============================================================================
static inline void deinterleave_row_rgb(
    const uint8_t* __restrict__ src,
    int width,
    int pixel_stride,
    bool xor_128,
    uint8_t* __restrict__ r_out,
    uint8_t* __restrict__ g_out,
    uint8_t* __restrict__ b_out) noexcept {
    int x = 0;
#if WALL_QWEN35_HAS_NEON
    const uint8x16_t v80 = vdupq_n_u8(0x80u);
    if (pixel_stride == 3) {
        if (xor_128) {
            for (; x + 16 <= width; x += 16) {
                uint8x16x3_t rgb = vld3q_u8(src + x * 3);
                vst1q_u8(r_out + x, veorq_u8(rgb.val[0], v80));
                vst1q_u8(g_out + x, veorq_u8(rgb.val[1], v80));
                vst1q_u8(b_out + x, veorq_u8(rgb.val[2], v80));
            }
        } else {
            for (; x + 16 <= width; x += 16) {
                uint8x16x3_t rgb = vld3q_u8(src + x * 3);
                vst1q_u8(r_out + x, rgb.val[0]);
                vst1q_u8(g_out + x, rgb.val[1]);
                vst1q_u8(b_out + x, rgb.val[2]);
            }
        }
    } else if (pixel_stride == 4) {
        if (xor_128) {
            for (; x + 16 <= width; x += 16) {
                uint8x16x4_t rgba = vld4q_u8(src + x * 4);
                vst1q_u8(r_out + x, veorq_u8(rgba.val[0], v80));
                vst1q_u8(g_out + x, veorq_u8(rgba.val[1], v80));
                vst1q_u8(b_out + x, veorq_u8(rgba.val[2], v80));
            }
        } else {
            for (; x + 16 <= width; x += 16) {
                uint8x16x4_t rgba = vld4q_u8(src + x * 4);
                vst1q_u8(r_out + x, rgba.val[0]);
                vst1q_u8(g_out + x, rgba.val[1]);
                vst1q_u8(b_out + x, rgba.val[2]);
            }
        }
    }
#endif
    const uint8_t mask = xor_128 ? 0x80u : 0x00u;
    for (; x < width; ++x) {
        const uint8_t* p = src + static_cast<size_t>(x) * static_cast<size_t>(pixel_stride);
        r_out[x] = static_cast<uint8_t>(p[0] ^ mask);
        g_out[x] = static_cast<uint8_t>(p[1] ^ mask);
        b_out[x] = static_cast<uint8_t>(p[2] ^ mask);
    }
    // Zero-fill 32 bytes of trailing safety padding for vector over-reads (weights are 0 there).
    std::memset(r_out + width, 0, 32);
    std::memset(g_out + width, 0, 32);
    std::memset(b_out + width, 0, 32);
}

// ============================================================================
// Horizontal Resample Kernels (Planar 4-row & 1-row)
// ============================================================================

// Exact scalar 1-row planar horizontal resample.
static inline void resample_h_planar_1row_scalar(
    const uint8_t* __restrict__ src_row,
    uint8_t* __restrict__ dst_row,
    const FilterTable& tbl) noexcept {
    if (tbl.is_identity) {
        std::memcpy(dst_row, src_row, static_cast<size_t>(tbl.out_size));
        return;
    }
    const int out_w = tbl.out_size;
    const int pb = tbl.precision_bits;
    const int32_t init = 1 << (pb - 1);
    const int kpad = tbl.ksize_pad4;
    const int* bounds = tbl.bounds.data();
    const int32_t* weights = tbl.weights_i32.data();
    for (int xx = 0; xx < out_w; ++xx) {
        const int xmin = bounds[xx * 2 + 0];
        const int xsize = bounds[xx * 2 + 1];
        const int32_t* w = weights + xx * kpad;
        const uint8_t* p = src_row + xmin;
        int32_t ss = init;
        for (int k = 0; k < xsize; ++k) {
            ss += static_cast<int32_t>(p[k]) * w[k];
        }
        dst_row[xx] = clip8_s32(ss >> pb);
    }
}

#if WALL_QWEN35_HAS_SDOT_CODEGEN
#if !defined(__ARM_FEATURE_DOTPROD) && defined(__GNUC__) && !defined(__clang__)
#pragma GCC push_options
#pragma GCC target("arch=armv8.2-a+dotprod")
#endif

// Helper: finish 4-row SDOT sums -> store 4 output bytes (int32 fast path vs int64 safe path).
static inline void finish_sdot_4rows_i32(
    int32x4_t s0, int32x4_t s1, int32x4_t s2,
    int32x4_t vbias32, int pb, int32x4_t vneg_pb32,
    uint8_t* __restrict__ d0, uint8_t* __restrict__ d1,
    uint8_t* __restrict__ d2, uint8_t* __restrict__ d3,
    int xx) noexcept {
    int32x4_t sum = vaddq_s32(vbias32, s0);
    sum = vaddq_s32(sum, vshlq_n_s32(s1, 8));
    sum = vaddq_s32(sum, vshlq_n_s32(s2, 16));
    sum = (pb == 22) ? vshrq_n_s32(sum, 22) : vshlq_s32(sum, vneg_pb32);
    const uint16x4_t r16 = vqmovun_s32(sum);
    const uint8x8_t r8 = vqmovn_u16(vcombine_u16(r16, r16));
    vst1_lane_u8(d0 + xx, r8, 0);
    vst1_lane_u8(d1 + xx, r8, 1);
    vst1_lane_u8(d2 + xx, r8, 2);
    vst1_lane_u8(d3 + xx, r8, 3);
}

static inline void finish_sdot_4rows_i64(
    int32x4_t s0, int32x4_t s1, int32x4_t s2,
    int64x2_t vbias64, int64x2_t vneg_pb64,
    uint8_t* __restrict__ d0, uint8_t* __restrict__ d1,
    uint8_t* __restrict__ d2, uint8_t* __restrict__ d3,
    int xx) noexcept {
    int64x2_t lo = vaddw_s32(vbias64, vget_low_s32(s0));
    lo = vaddq_s64(lo, vshll_n_s32(vget_low_s32(s1), 8));
    lo = vaddq_s64(lo, vshll_n_s32(vget_low_s32(s2), 16));
    int64x2_t hi = vaddw_s32(vbias64, vget_high_s32(s0));
    hi = vaddq_s64(hi, vshll_n_s32(vget_high_s32(s1), 8));
    hi = vaddq_s64(hi, vshll_n_s32(vget_high_s32(s2), 16));
    const int32x4_t r32 = vcombine_s32(
        vmovn_s64(vshlq_s64(lo, vneg_pb64)),
        vmovn_s64(vshlq_s64(hi, vneg_pb64)));
    const uint16x4_t r16 = vqmovun_s32(r32);
    const uint8x8_t r8 = vqmovn_u16(vcombine_u16(r16, r16));
    vst1_lane_u8(d0 + xx, r8, 0);
    vst1_lane_u8(d1 + xx, r8, 1);
    vst1_lane_u8(d2 + xx, r8, 2);
    vst1_lane_u8(d3 + xx, r8, 3);
}

// ARM64 SDOT 4-row horizontal resample on XOR-0x80 planar rows (all 3 channels).
// Guaranteed 100% bit-exact with int32 Pillow Resample.c.
__attribute__((noinline))
static void resample_h_planar_4rows_sdot(
    const int8_t* const rows_c[3][4],
    uint8_t* const dst_c[3][4],
    const FilterTable& tbl) noexcept {
    const int out_w = tbl.out_size;
    const int pb = tbl.precision_bits;
    const int kpad16 = tbl.ksize_pad16;
    const bool use_i32 = tbl.sdot_fits_i32;
    const int* __restrict__ bounds = tbl.bounds.data();
    const int8_t* __restrict__ w0_all = tbl.w0.data();
    const int8_t* __restrict__ w1_all = tbl.w1.data();
    const int8_t* __restrict__ w2_all = tbl.w2.data();
    const int32_t* __restrict__ bias32_all = tbl.bias_sdot32.data();
    const int64_t* __restrict__ bias64_all = tbl.bias_sdot.data();
    const int32x4_t vneg_pb32 = vdupq_n_s32(-pb);
    const int64x2_t vneg_pb64 = vdupq_n_s64(-pb);
    const int32x4_t vzero = vdupq_n_s32(0);

    const int ksize = tbl.ksize;
    if (ksize <= 12 && use_i32) {
        // Specialized 3-group (<=12 taps, e.g. 640->224) transpose-SDOT_lane kernel:
        // Zero vpaddq_s32 reductions; all 4 rows sit directly in lanes 0..3!
        for (int c = 0; c < 3; ++c) {
            const int8_t* __restrict__ r0 = rows_c[c][0];
            const int8_t* __restrict__ r1 = rows_c[c][1];
            const int8_t* __restrict__ r2 = rows_c[c][2];
            const int8_t* __restrict__ r3 = rows_c[c][3];
            uint8_t* __restrict__ d0 = dst_c[c][0];
            uint8_t* __restrict__ d1 = dst_c[c][1];
            uint8_t* __restrict__ d2 = dst_c[c][2];
            uint8_t* __restrict__ d3 = dst_c[c][3];
            for (int xx = 0; xx < out_w; ++xx) {
                const int xmin = bounds[xx * 2 + 0];
                const size_t off = static_cast<size_t>(xx) * static_cast<size_t>(kpad16);

                // Load 16 bytes from each of 4 rows and transpose 4x3 blocks of 4 bytes:
                // g0={r0[0..3], r1[0..3], r2[0..3], r3[0..3]}, g1=taps 4..7, g2=taps 8..11.
                const uint32x4_t p0 = vreinterpretq_u32_s8(vld1q_s8(r0 + xmin));
                const uint32x4_t p1 = vreinterpretq_u32_s8(vld1q_s8(r1 + xmin));
                const uint32x4_t p2 = vreinterpretq_u32_s8(vld1q_s8(r2 + xmin));
                const uint32x4_t p3 = vreinterpretq_u32_s8(vld1q_s8(r3 + xmin));
                const uint64x2_t t0 = vreinterpretq_u64_u32(vtrn1q_u32(p0, p1));
                const uint64x2_t t1 = vreinterpretq_u64_u32(vtrn2q_u32(p0, p1));
                const uint64x2_t t2 = vreinterpretq_u64_u32(vtrn1q_u32(p2, p3));
                const uint64x2_t t3 = vreinterpretq_u64_u32(vtrn2q_u32(p2, p3));
                const int8x16_t g0 = vreinterpretq_s8_u64(vtrn1q_u64(t0, t2));
                const int8x16_t g1 = vreinterpretq_s8_u64(vtrn1q_u64(t1, t3));
                const int8x16_t g2 = vreinterpretq_s8_u64(vtrn2q_u64(t0, t2));

                const int8x16_t vw0 = vld1q_s8(w0_all + off);
                const int8x16_t vw1 = vld1q_s8(w1_all + off);
                const int8x16_t vw2 = vld1q_s8(w2_all + off);

                int32x4_t a0 = vdupq_n_s32(bias32_all[xx]);
                a0 = vdotq_laneq_s32(a0, g0, vw0, 0);
                a0 = vdotq_laneq_s32(a0, g1, vw0, 1);
                a0 = vdotq_laneq_s32(a0, g2, vw0, 2);

                int32x4_t a1 = vdotq_laneq_s32(vzero, g0, vw1, 0);
                a1 = vdotq_laneq_s32(a1, g1, vw1, 1);
                a1 = vdotq_laneq_s32(a1, g2, vw1, 2);

                int32x4_t a2 = vdotq_laneq_s32(vzero, g0, vw2, 0);
                a2 = vdotq_laneq_s32(a2, g1, vw2, 1);
                a2 = vdotq_laneq_s32(a2, g2, vw2, 2);

                a0 = vaddq_s32(a0, vshlq_n_s32(a1, 8));
                a0 = vaddq_s32(a0, vshlq_n_s32(a2, 16));
                a0 = (pb == 22) ? vshrq_n_s32(a0, 22) : vshlq_s32(a0, vneg_pb32);
                const uint16x4_t r16 = vqmovun_s32(a0);
                const uint8x8_t r8 = vqmovn_u16(vcombine_u16(r16, r16));
                vst1_lane_u8(d0 + xx, r8, 0);
                vst1_lane_u8(d1 + xx, r8, 1);
                vst1_lane_u8(d2 + xx, r8, 2);
                vst1_lane_u8(d3 + xx, r8, 3);
            }
        }
    } else if (kpad16 == 32 && ksize <= 24 && use_i32) {
        // Specialized 6-group (<=24 taps, e.g. 1280->224 has 23 taps) transpose-SDOT_lane kernel:
        // Zero vpaddq_s32 reductions; 18 SDOT_lane + 12 transpose ops for all 4 rows!
        for (int c = 0; c < 3; ++c) {
            const int8_t* __restrict__ r0 = rows_c[c][0];
            const int8_t* __restrict__ r1 = rows_c[c][1];
            const int8_t* __restrict__ r2 = rows_c[c][2];
            const int8_t* __restrict__ r3 = rows_c[c][3];
            uint8_t* __restrict__ d0 = dst_c[c][0];
            uint8_t* __restrict__ d1 = dst_c[c][1];
            uint8_t* __restrict__ d2 = dst_c[c][2];
            uint8_t* __restrict__ d3 = dst_c[c][3];
            for (int xx = 0; xx < out_w; ++xx) {
                const int xmin = bounds[xx * 2 + 0];
                const size_t off = static_cast<size_t>(xx) * static_cast<size_t>(kpad16);

                // First 16 taps (g0..g3)
                const uint32x4_t p0a = vreinterpretq_u32_s8(vld1q_s8(r0 + xmin));
                const uint32x4_t p1a = vreinterpretq_u32_s8(vld1q_s8(r1 + xmin));
                const uint32x4_t p2a = vreinterpretq_u32_s8(vld1q_s8(r2 + xmin));
                const uint32x4_t p3a = vreinterpretq_u32_s8(vld1q_s8(r3 + xmin));
                const uint64x2_t t0 = vreinterpretq_u64_u32(vtrn1q_u32(p0a, p1a));
                const uint64x2_t t1 = vreinterpretq_u64_u32(vtrn2q_u32(p0a, p1a));
                const uint64x2_t t2 = vreinterpretq_u64_u32(vtrn1q_u32(p2a, p3a));
                const uint64x2_t t3 = vreinterpretq_u64_u32(vtrn2q_u32(p2a, p3a));
                const int8x16_t g0 = vreinterpretq_s8_u64(vtrn1q_u64(t0, t2));
                const int8x16_t g1 = vreinterpretq_s8_u64(vtrn1q_u64(t1, t3));
                const int8x16_t g2 = vreinterpretq_s8_u64(vtrn2q_u64(t0, t2));
                const int8x16_t g3 = vreinterpretq_s8_u64(vtrn2q_u64(t1, t3));

                const int8x16_t vw0a = vld1q_s8(w0_all + off);
                const int8x16_t vw1a = vld1q_s8(w1_all + off);
                const int8x16_t vw2a = vld1q_s8(w2_all + off);

                int32x4_t a0 = vdupq_n_s32(bias32_all[xx]);
                a0 = vdotq_laneq_s32(a0, g0, vw0a, 0);
                a0 = vdotq_laneq_s32(a0, g1, vw0a, 1);
                a0 = vdotq_laneq_s32(a0, g2, vw0a, 2);
                a0 = vdotq_laneq_s32(a0, g3, vw0a, 3);

                int32x4_t a1 = vdotq_laneq_s32(vzero, g0, vw1a, 0);
                a1 = vdotq_laneq_s32(a1, g1, vw1a, 1);
                a1 = vdotq_laneq_s32(a1, g2, vw1a, 2);
                a1 = vdotq_laneq_s32(a1, g3, vw1a, 3);

                int32x4_t a2 = vdotq_laneq_s32(vzero, g0, vw2a, 0);
                a2 = vdotq_laneq_s32(a2, g1, vw2a, 1);
                a2 = vdotq_laneq_s32(a2, g2, vw2a, 2);
                a2 = vdotq_laneq_s32(a2, g3, vw2a, 3);

                // Remaining 8 taps (g4, g5)
                const uint32x2_t p0b = vreinterpret_u32_s8(vld1_s8(r0 + xmin + 16));
                const uint32x2_t p1b = vreinterpret_u32_s8(vld1_s8(r1 + xmin + 16));
                const uint32x2_t p2b = vreinterpret_u32_s8(vld1_s8(r2 + xmin + 16));
                const uint32x2_t p3b = vreinterpret_u32_s8(vld1_s8(r3 + xmin + 16));
                const int8x16_t g4 = vreinterpretq_s8_u32(vcombine_u32(vtrn1_u32(p0b, p1b), vtrn1_u32(p2b, p3b)));
                const int8x16_t g5 = vreinterpretq_s8_u32(vcombine_u32(vtrn2_u32(p0b, p1b), vtrn2_u32(p2b, p3b)));

                const int8x8_t vw0b = vld1_s8(w0_all + off + 16);
                const int8x8_t vw1b = vld1_s8(w1_all + off + 16);
                const int8x8_t vw2b = vld1_s8(w2_all + off + 16);

                a0 = vdotq_lane_s32(a0, g4, vw0b, 0);
                a0 = vdotq_lane_s32(a0, g5, vw0b, 1);
                a1 = vdotq_lane_s32(a1, g4, vw1b, 0);
                a1 = vdotq_lane_s32(a1, g5, vw1b, 1);
                a2 = vdotq_lane_s32(a2, g4, vw2b, 0);
                a2 = vdotq_lane_s32(a2, g5, vw2b, 1);

                a0 = vaddq_s32(a0, vshlq_n_s32(a1, 8));
                a0 = vaddq_s32(a0, vshlq_n_s32(a2, 16));
                a0 = (pb == 22) ? vshrq_n_s32(a0, 22) : vshlq_s32(a0, vneg_pb32);
                const uint16x4_t r16 = vqmovun_s32(a0);
                const uint8x8_t r8 = vqmovn_u16(vcombine_u16(r16, r16));
                vst1_lane_u8(d0 + xx, r8, 0);
                vst1_lane_u8(d1 + xx, r8, 1);
                vst1_lane_u8(d2 + xx, r8, 2);
                vst1_lane_u8(d3 + xx, r8, 3);
            }
        }
    } else {
        // General SDOT loop (handles any kpad16 and int64-safe fallback).
        for (int c = 0; c < 3; ++c) {
            const int8_t* __restrict__ r0 = rows_c[c][0];
            const int8_t* __restrict__ r1 = rows_c[c][1];
            const int8_t* __restrict__ r2 = rows_c[c][2];
            const int8_t* __restrict__ r3 = rows_c[c][3];
            uint8_t* __restrict__ d0 = dst_c[c][0];
            uint8_t* __restrict__ d1 = dst_c[c][1];
            uint8_t* __restrict__ d2 = dst_c[c][2];
            uint8_t* __restrict__ d3 = dst_c[c][3];
            for (int xx = 0; xx < out_w; ++xx) {
                const int xmin = bounds[xx * 2 + 0];
                const int xsize = bounds[xx * 2 + 1];
                const size_t off = static_cast<size_t>(xx) * static_cast<size_t>(kpad16);
                int32x4_t a0_0 = vzero, a0_1 = vzero, a0_2 = vzero, a0_3 = vzero;
                int32x4_t a1_0 = vzero, a1_1 = vzero, a1_2 = vzero, a1_3 = vzero;
                int32x4_t a2_0 = vzero, a2_1 = vzero, a2_2 = vzero, a2_3 = vzero;
                for (int k = 0; k < xsize; k += 16) {
                    const int8x16_t vw0 = vld1q_s8(w0_all + off + static_cast<size_t>(k));
                    const int8x16_t vw1 = vld1q_s8(w1_all + off + static_cast<size_t>(k));
                    const int8x16_t vw2 = vld1q_s8(w2_all + off + static_cast<size_t>(k));
                    const int8x16_t p0 = vld1q_s8(r0 + xmin + k);
                    const int8x16_t p1 = vld1q_s8(r1 + xmin + k);
                    const int8x16_t p2 = vld1q_s8(r2 + xmin + k);
                    const int8x16_t p3 = vld1q_s8(r3 + xmin + k);
                    a0_0 = vdotq_s32(a0_0, p0, vw0);
                    a0_1 = vdotq_s32(a0_1, p1, vw0);
                    a0_2 = vdotq_s32(a0_2, p2, vw0);
                    a0_3 = vdotq_s32(a0_3, p3, vw0);
                    a1_0 = vdotq_s32(a1_0, p0, vw1);
                    a1_1 = vdotq_s32(a1_1, p1, vw1);
                    a1_2 = vdotq_s32(a1_2, p2, vw1);
                    a1_3 = vdotq_s32(a1_3, p3, vw1);
                    a2_0 = vdotq_s32(a2_0, p0, vw2);
                    a2_1 = vdotq_s32(a2_1, p1, vw2);
                    a2_2 = vdotq_s32(a2_2, p2, vw2);
                    a2_3 = vdotq_s32(a2_3, p3, vw2);
                }
                const int32x4_t s0 = vpaddq_s32(vpaddq_s32(a0_0, a0_1), vpaddq_s32(a0_2, a0_3));
                const int32x4_t s1 = vpaddq_s32(vpaddq_s32(a1_0, a1_1), vpaddq_s32(a1_2, a1_3));
                const int32x4_t s2 = vpaddq_s32(vpaddq_s32(a2_0, a2_1), vpaddq_s32(a2_2, a2_3));
                if (use_i32) {
                    finish_sdot_4rows_i32(
                        s0, s1, s2, vdupq_n_s32(bias32_all[xx]), pb, vneg_pb32, d0, d1, d2, d3, xx);
                } else {
                    finish_sdot_4rows_i64(
                        s0, s1, s2, vdupq_n_s64(bias64_all[xx]), vneg_pb64, d0, d1, d2, d3, xx);
                }
            }
        }
    }
}

#if !defined(__ARM_FEATURE_DOTPROD) && defined(__GNUC__) && !defined(__clang__)
#pragma GCC pop_options
#endif
#endif  // WALL_QWEN35_HAS_SDOT_CODEGEN

#if WALL_QWEN35_HAS_NEON
// ARMv8.0-A NEON 4-row horizontal resample for general int32 weights (used if no SDOT).
static inline void resample_h_planar_4rows_neon_i32(
    const uint8_t* const rows[4],
    uint8_t* const dst[4],
    const FilterTable& tbl) noexcept {
    if (tbl.is_identity) {
        for (int r = 0; r < 4; ++r) {
            std::memcpy(dst[r], rows[r], static_cast<size_t>(tbl.out_size));
        }
        return;
    }
    const int out_w = tbl.out_size;
    const int pb = tbl.precision_bits;
    const int kpad = tbl.ksize_pad4;
    const int* __restrict__ bounds = tbl.bounds.data();
    const int32_t* __restrict__ weights = tbl.weights_i32.data();
    const int32x4_t vinit = vdupq_n_s32(1 << (pb - 1));
    const int32x4_t vneg_pb = vdupq_n_s32(-pb);
    const uint8_t* __restrict__ r0 = rows[0];
    const uint8_t* __restrict__ r1 = rows[1];
    const uint8_t* __restrict__ r2 = rows[2];
    const uint8_t* __restrict__ r3 = rows[3];
    uint8_t* __restrict__ d0 = dst[0];
    uint8_t* __restrict__ d1 = dst[1];
    uint8_t* __restrict__ d2 = dst[2];
    uint8_t* __restrict__ d3 = dst[3];

    for (int xx = 0; xx < out_w; ++xx) {
        const int xmin = bounds[xx * 2 + 0];
        const int xsize = bounds[xx * 2 + 1];
        const int32_t* w = weights + static_cast<size_t>(xx) * static_cast<size_t>(kpad);
        int32x4_t a0 = vdupq_n_s32(0), a1 = vdupq_n_s32(0), a2 = vdupq_n_s32(0), a3 = vdupq_n_s32(0);
        for (int k = 0; k < xsize; k += 4) {
            const int32x4_t vw = vld1q_s32(w + k);
            const uint32x2_t p0 = vreinterpret_u32_u8(vld1_u8(r0 + xmin + k));
            const uint32x2_t p1 = vreinterpret_u32_u8(vld1_u8(r1 + xmin + k));
            const uint32x2_t p2 = vreinterpret_u32_u8(vld1_u8(r2 + xmin + k));
            const uint32x2_t p3 = vreinterpret_u32_u8(vld1_u8(r3 + xmin + k));
            const uint16x8_t q01 = vmovl_u8(vreinterpret_u8_u32(vzip1_u32(p0, p1)));
            const uint16x8_t q23 = vmovl_u8(vreinterpret_u8_u32(vzip1_u32(p2, p3)));
            a0 = vmlaq_s32(a0, vreinterpretq_s32_u32(vmovl_u16(vget_low_u16(q01))), vw);
            a1 = vmlaq_s32(a1, vreinterpretq_s32_u32(vmovl_high_u16(q01)), vw);
            a2 = vmlaq_s32(a2, vreinterpretq_s32_u32(vmovl_u16(vget_low_u16(q23))), vw);
            a3 = vmlaq_s32(a3, vreinterpretq_s32_u32(vmovl_high_u16(q23)), vw);
        }
        int32x4_t sum = vpaddq_s32(vpaddq_s32(a0, a1), vpaddq_s32(a2, a3));
        sum = vaddq_s32(sum, vinit);
        sum = (pb == 22) ? vshrq_n_s32(sum, 22) : vshlq_s32(sum, vneg_pb);
        const uint16x4_t r16 = vqmovun_s32(sum);
        const uint8x8_t r8 = vqmovn_u16(vcombine_u16(r16, r16));
        vst1_lane_u8(d0 + xx, r8, 0);
        vst1_lane_u8(d1 + xx, r8, 1);
        vst1_lane_u8(d2 + xx, r8, 2);
        vst1_lane_u8(d3 + xx, r8, 3);
    }
}

// Ultra-fast ARM64 NEON 4-row horizontal resample for int16 weights with <= 4 taps (Stage 2 H!).
// Uses pure NEON vld1_u8 + vzip1_u32 (zero GPR transfers) and 2-column paired packing.
static inline void resample_h_planar_4rows_neon_i16_4tap(
    const uint8_t* const rows[4],
    uint8_t* const dst[4],
    const FilterTable& tbl) noexcept {
    const int out_w = tbl.out_size;
    const int pb = tbl.precision_bits;
    const int* __restrict__ bounds = tbl.bounds.data();
    const int16_t* __restrict__ weights = tbl.weights_i16.data();
    const int32x4_t vinit = vdupq_n_s32(1 << (pb - 1));
    const int32x4_t vneg_pb = vdupq_n_s32(-pb);
    const uint8_t* __restrict__ r0 = rows[0];
    const uint8_t* __restrict__ r1 = rows[1];
    const uint8_t* __restrict__ r2 = rows[2];
    const uint8_t* __restrict__ r3 = rows[3];
    uint8_t* __restrict__ d0 = dst[0];
    uint8_t* __restrict__ d1 = dst[1];
    uint8_t* __restrict__ d2 = dst[2];
    uint8_t* __restrict__ d3 = dst[3];

    int xx = 0;
    for (; xx + 2 <= out_w; xx += 2) {
        const int xmin_a = bounds[xx * 2 + 0];
        const int xmin_b = bounds[xx * 2 + 2];
        const int16x8_t vw_ab = vld1q_s16(weights + xx * 4);
        const int16x4_t vw_a = vget_low_s16(vw_ab);
        const int16x4_t vw_b = vget_high_s16(vw_ab);
        const int16x8_t vw_a2 = vcombine_s16(vw_a, vw_a);
        const int16x8_t vw_b2 = vcombine_s16(vw_b, vw_b);

        // Column xx
        const uint32x2_t p0a = vreinterpret_u32_u8(vld1_u8(r0 + xmin_a));
        const uint32x2_t p1a = vreinterpret_u32_u8(vld1_u8(r1 + xmin_a));
        const uint32x2_t p2a = vreinterpret_u32_u8(vld1_u8(r2 + xmin_a));
        const uint32x2_t p3a = vreinterpret_u32_u8(vld1_u8(r3 + xmin_a));
        const int16x8_t s01a = vreinterpretq_s16_u16(vmovl_u8(vreinterpret_u8_u32(vzip1_u32(p0a, p1a))));
        const int16x8_t s23a = vreinterpretq_s16_u16(vmovl_u8(vreinterpret_u8_u32(vzip1_u32(p2a, p3a))));
        const int32x4_t m0a = vmull_s16(vget_low_s16(s01a), vw_a);
        const int32x4_t m1a = vmull_high_s16(s01a, vw_a2);
        const int32x4_t m2a = vmull_s16(vget_low_s16(s23a), vw_a);
        const int32x4_t m3a = vmull_high_s16(s23a, vw_a2);
        int32x4_t suma = vaddq_s32(vpaddq_s32(vpaddq_s32(m0a, m1a), vpaddq_s32(m2a, m3a)), vinit);

        // Column xx + 1
        const uint32x2_t p0b = vreinterpret_u32_u8(vld1_u8(r0 + xmin_b));
        const uint32x2_t p1b = vreinterpret_u32_u8(vld1_u8(r1 + xmin_b));
        const uint32x2_t p2b = vreinterpret_u32_u8(vld1_u8(r2 + xmin_b));
        const uint32x2_t p3b = vreinterpret_u32_u8(vld1_u8(r3 + xmin_b));
        const int16x8_t s01b = vreinterpretq_s16_u16(vmovl_u8(vreinterpret_u8_u32(vzip1_u32(p0b, p1b))));
        const int16x8_t s23b = vreinterpretq_s16_u16(vmovl_u8(vreinterpret_u8_u32(vzip1_u32(p2b, p3b))));
        const int32x4_t m0b = vmull_s16(vget_low_s16(s01b), vw_b);
        const int32x4_t m1b = vmull_high_s16(s01b, vw_b2);
        const int32x4_t m2b = vmull_s16(vget_low_s16(s23b), vw_b);
        const int32x4_t m3b = vmull_high_s16(s23b, vw_b2);
        int32x4_t sumb = vaddq_s32(vpaddq_s32(vpaddq_s32(m0b, m1b), vpaddq_s32(m2b, m3b)), vinit);

        if (pb == 14) {
            suma = vshrq_n_s32(suma, 14);
            sumb = vshrq_n_s32(sumb, 14);
        } else {
            suma = vshlq_s32(suma, vneg_pb);
            sumb = vshlq_s32(sumb, vneg_pb);
        }
        const uint8x8_t r8 = vqmovn_u16(vcombine_u16(vqmovun_s32(suma), vqmovun_s32(sumb)));
        const uint8x8_t tr = vzip1_u8(r8, vext_u8(r8, r8, 4));
        const uint16x4_t t16 = vreinterpret_u16_u8(tr);
        uint16_t v0 = vget_lane_u16(t16, 0);
        uint16_t v1 = vget_lane_u16(t16, 1);
        uint16_t v2 = vget_lane_u16(t16, 2);
        uint16_t v3 = vget_lane_u16(t16, 3);
        std::memcpy(d0 + xx, &v0, 2);
        std::memcpy(d1 + xx, &v1, 2);
        std::memcpy(d2 + xx, &v2, 2);
        std::memcpy(d3 + xx, &v3, 2);
    }
    for (; xx < out_w; ++xx) {
        const int xmin = bounds[xx * 2 + 0];
        const int16x4_t vw = vld1_s16(weights + xx * 4);
        const int16x8_t vw2 = vcombine_s16(vw, vw);
        const uint32x2_t p0 = vreinterpret_u32_u8(vld1_u8(r0 + xmin));
        const uint32x2_t p1 = vreinterpret_u32_u8(vld1_u8(r1 + xmin));
        const uint32x2_t p2 = vreinterpret_u32_u8(vld1_u8(r2 + xmin));
        const uint32x2_t p3 = vreinterpret_u32_u8(vld1_u8(r3 + xmin));
        const int16x8_t s01 = vreinterpretq_s16_u16(vmovl_u8(vreinterpret_u8_u32(vzip1_u32(p0, p1))));
        const int16x8_t s23 = vreinterpretq_s16_u16(vmovl_u8(vreinterpret_u8_u32(vzip1_u32(p2, p3))));
        const int32x4_t m0 = vmull_s16(vget_low_s16(s01), vw);
        const int32x4_t m1 = vmull_high_s16(s01, vw2);
        const int32x4_t m2 = vmull_s16(vget_low_s16(s23), vw);
        const int32x4_t m3 = vmull_high_s16(s23, vw2);
        int32x4_t sum = vaddq_s32(vpaddq_s32(vpaddq_s32(m0, m1), vpaddq_s32(m2, m3)), vinit);
        sum = (pb == 14) ? vshrq_n_s32(sum, 14) : vshlq_s32(sum, vneg_pb);
        const uint16x4_t r16 = vqmovun_s32(sum);
        const uint8x8_t r8 = vqmovn_u16(vcombine_u16(r16, r16));
        vst1_lane_u8(d0 + xx, r8, 0);
        vst1_lane_u8(d1 + xx, r8, 1);
        vst1_lane_u8(d2 + xx, r8, 2);
        vst1_lane_u8(d3 + xx, r8, 3);
    }
}

// General ARM64 NEON 4-row horizontal resample for int16 weights (> 4 taps).
static inline void resample_h_planar_4rows_neon_i16(
    const uint8_t* const rows[4],
    uint8_t* const dst[4],
    const FilterTable& tbl) noexcept {
    if (tbl.ksize_pad4 == 4) {
        resample_h_planar_4rows_neon_i16_4tap(rows, dst, tbl);
        return;
    }
    const int out_w = tbl.out_size;
    const int pb = tbl.precision_bits;
    const int kpad = tbl.ksize_pad4;
    const int* __restrict__ bounds = tbl.bounds.data();
    const int16_t* __restrict__ weights = tbl.weights_i16.data();
    const int32x4_t vinit = vdupq_n_s32(1 << (pb - 1));
    const int32x4_t vneg_pb = vdupq_n_s32(-pb);

    for (int xx = 0; xx < out_w; ++xx) {
        const int xmin = bounds[xx * 2 + 0];
        const int xsize = bounds[xx * 2 + 1];
        const int16_t* w = weights + static_cast<size_t>(xx) * static_cast<size_t>(kpad);
        int32x4_t a0 = vdupq_n_s32(0), a1 = vdupq_n_s32(0), a2 = vdupq_n_s32(0), a3 = vdupq_n_s32(0);
        for (int k = 0; k < xsize; k += 4) {
            const int16x4_t vw = vld1_s16(w + k);
            const int16x8_t vw2 = vcombine_s16(vw, vw);
            uint32_t p0, p1, p2, p3;
            std::memcpy(&p0, rows[0] + xmin + k, 4);
            std::memcpy(&p1, rows[1] + xmin + k, 4);
            std::memcpy(&p2, rows[2] + xmin + k, 4);
            std::memcpy(&p3, rows[3] + xmin + k, 4);
            const uint8x8_t u01 = vreinterpret_u8_u32(
                vcreate_u32(static_cast<uint64_t>(p0) | (static_cast<uint64_t>(p1) << 32)));
            const uint8x8_t u23 = vreinterpret_u8_u32(
                vcreate_u32(static_cast<uint64_t>(p2) | (static_cast<uint64_t>(p3) << 32)));
            const int16x8_t s01 = vreinterpretq_s16_u16(vmovl_u8(u01));
            const int16x8_t s23 = vreinterpretq_s16_u16(vmovl_u8(u23));
            a0 = vmlal_s16(a0, vget_low_s16(s01), vw);
            a1 = vmlal_high_s16(a1, s01, vw2);
            a2 = vmlal_s16(a2, vget_low_s16(s23), vw);
            a3 = vmlal_high_s16(a3, s23, vw2);
        }
        int32x4_t sum = vpaddq_s32(vpaddq_s32(a0, a1), vpaddq_s32(a2, a3));
        sum = vshlq_s32(vaddq_s32(sum, vinit), vneg_pb);
        const uint16x4_t r16 = vqmovun_s32(sum);
        const uint8x8_t r8 = vqmovn_u16(vcombine_u16(r16, r16));
        dst[0][xx] = vget_lane_u8(r8, 0);
        dst[1][xx] = vget_lane_u8(r8, 1);
        dst[2][xx] = vget_lane_u8(r8, 2);
        dst[3][xx] = vget_lane_u8(r8, 3);
    }
}
#endif  // WALL_QWEN35_HAS_NEON

// Dispatch Stage-1 H for a strip of rows [y_begin, y_end) from HWC RGB/RGBX to planar [3, src_h, mid_w].
static inline void run_stage1_h_strip(
    const uint8_t* __restrict__ src_rgb,
    const uint8_t* const* src_row_ptrs,
    int src_w,
    int src_h,
    int src_row_stride,
    int src_pixel_stride,
    uint8_t* __restrict__ dst_planar,
    int y_begin,
    int y_end,
    const FilterTable& h_tbl) noexcept {
    const int out_w = h_tbl.out_size;
    const size_t plane_stride = static_cast<size_t>(src_h) * static_cast<size_t>(out_w);
    uint8_t* dst_p0 = dst_planar;
    uint8_t* dst_p1 = dst_planar + plane_stride;
    uint8_t* dst_p2 = dst_planar + 2 * plane_stride;

    const int row_buf_stride = ((src_w + 32) + 15) & ~15;
    alignas(64) uint8_t stack_buf[3 * 4 * 2080];
    std::vector<uint8_t> heap_buf;
    uint8_t* scratch = stack_buf;
    if (3 * 4 * row_buf_stride > static_cast<int>(sizeof(stack_buf))) {
        heap_buf.resize(static_cast<size_t>(3 * 4 * row_buf_stride));
        scratch = heap_buf.data();
    }

    uint8_t* rows_u8[3][4];
    for (int c = 0; c < 3; ++c) {
        for (int r = 0; r < 4; ++r) {
            rows_u8[c][r] = scratch + static_cast<size_t>((c * 4 + r) * row_buf_stride);
        }
    }

    const bool use_sdot = WALL_QWEN35_HAS_SDOT_CODEGEN && has_cpu_dotprod() &&
                          h_tbl.can_sdot && !h_tbl.is_identity;

    int y = y_begin;
    for (; y + 4 <= y_end; y += 4) {
        for (int r = 0; r < 4; ++r) {
            const uint8_t* row_ptr = src_row_ptrs
                ? src_row_ptrs[y + r]
                : (src_rgb + static_cast<size_t>(y + r) * static_cast<size_t>(src_row_stride));
            deinterleave_row_rgb(
                row_ptr,
                src_w, src_pixel_stride, use_sdot,
                rows_u8[0][r], rows_u8[1][r], rows_u8[2][r]);
        }
        uint8_t* dst_c[3][4];
        for (int r = 0; r < 4; ++r) {
            const size_t row_off = static_cast<size_t>(y + r) * static_cast<size_t>(out_w);
            dst_c[0][r] = dst_p0 + row_off;
            dst_c[1][r] = dst_p1 + row_off;
            dst_c[2][r] = dst_p2 + row_off;
        }
#if WALL_QWEN35_HAS_SDOT_CODEGEN
        if (use_sdot) {
            const int8_t* rows_s8[3][4];
            for (int c = 0; c < 3; ++c) {
                for (int r = 0; r < 4; ++r) {
                    rows_s8[c][r] = reinterpret_cast<const int8_t*>(rows_u8[c][r]);
                }
            }
            resample_h_planar_4rows_sdot(rows_s8, dst_c, h_tbl);
            continue;
        }
#endif
#if WALL_QWEN35_HAS_NEON
        for (int c = 0; c < 3; ++c) {
            const uint8_t* cr[4] = {rows_u8[c][0], rows_u8[c][1], rows_u8[c][2], rows_u8[c][3]};
            if (h_tbl.is_identity) {
                for (int r = 0; r < 4; ++r) std::memcpy(dst_c[c][r], cr[r], static_cast<size_t>(out_w));
            } else if (h_tbl.fits_i16) {
                resample_h_planar_4rows_neon_i16(cr, dst_c[c], h_tbl);
            } else {
                resample_h_planar_4rows_neon_i32(cr, dst_c[c], h_tbl);
            }
        }
#else
        for (int c = 0; c < 3; ++c) {
            for (int r = 0; r < 4; ++r) {
                resample_h_planar_1row_scalar(rows_u8[c][r], dst_c[c][r], h_tbl);
            }
        }
#endif
    }

    // Tail rows (y_end - y < 4)
    for (; y < y_end; ++y) {
        const uint8_t* row_ptr = src_row_ptrs
            ? src_row_ptrs[y]
            : (src_rgb + static_cast<size_t>(y) * static_cast<size_t>(src_row_stride));
        deinterleave_row_rgb(
            row_ptr,
            src_w, src_pixel_stride, false,
            rows_u8[0][0], rows_u8[1][0], rows_u8[2][0]);
        const size_t row_off = static_cast<size_t>(y) * static_cast<size_t>(out_w);
        resample_h_planar_1row_scalar(rows_u8[0][0], dst_p0 + row_off, h_tbl);
        resample_h_planar_1row_scalar(rows_u8[1][0], dst_p1 + row_off, h_tbl);
        resample_h_planar_1row_scalar(rows_u8[2][0], dst_p2 + row_off, h_tbl);
    }
}

// ============================================================================
// Vertical Resample Row Helper (1 output row, planar [in_h, width] -> [width])
// ============================================================================
static inline void resample_v_planar_row(
    const uint8_t* __restrict__ src_plane,
    int width,
    int yy,
    uint8_t* __restrict__ dst_row,
    const FilterTable& v_tbl) noexcept {
    if (v_tbl.is_identity) {
        std::memcpy(dst_row, src_plane + static_cast<size_t>(yy) * static_cast<size_t>(width),
                    static_cast<size_t>(width));
        return;
    }
    const int ymin = v_tbl.bounds[yy * 2 + 0];
    const int ysize = v_tbl.bounds[yy * 2 + 1];
    const int pb = v_tbl.precision_bits;
    const int32_t init = 1 << (pb - 1);
    const int kpad = v_tbl.ksize_pad4;
    const int32_t* __restrict__ w32 =
        v_tbl.weights_i32.data() + static_cast<size_t>(yy) * static_cast<size_t>(kpad);

    int x = 0;
#if WALL_QWEN35_HAS_NEON
    const int32x4_t vinit = vdupq_n_s32(init);
    const int32x4_t vneg_pb = vdupq_n_s32(-pb);
    if (v_tbl.fits_i16) {
        const int16_t* __restrict__ w16 =
            v_tbl.weights_i16.data() + static_cast<size_t>(yy) * static_cast<size_t>(kpad);
        for (; x + 16 <= width; x += 16) {
            int32x4_t a0 = vinit, a1 = vinit, a2 = vinit, a3 = vinit;
            int k = 0;
            for (; k + 4 <= ysize; k += 4) {
                const int16x4_t wv = vld1_s16(w16 + k);
                const uint8_t* base =
                    src_plane + static_cast<size_t>(ymin + k) * static_cast<size_t>(width) + x;
                const uint8x16_t p0 = vld1q_u8(base);
                const uint8x16_t p1 = vld1q_u8(base + width);
                const uint8x16_t p2 = vld1q_u8(base + 2 * width);
                const uint8x16_t p3 = vld1q_u8(base + 3 * width);

                const int16x8_t l0 = vreinterpretq_s16_u16(vmovl_u8(vget_low_u8(p0)));
                const int16x8_t h0 = vreinterpretq_s16_u16(vmovl_high_u8(p0));
                a0 = vmlal_lane_s16(a0, vget_low_s16(l0), wv, 0);
                a1 = vmlal_high_lane_s16(a1, l0, wv, 0);
                a2 = vmlal_lane_s16(a2, vget_low_s16(h0), wv, 0);
                a3 = vmlal_high_lane_s16(a3, h0, wv, 0);

                const int16x8_t l1 = vreinterpretq_s16_u16(vmovl_u8(vget_low_u8(p1)));
                const int16x8_t h1 = vreinterpretq_s16_u16(vmovl_high_u8(p1));
                a0 = vmlal_lane_s16(a0, vget_low_s16(l1), wv, 1);
                a1 = vmlal_high_lane_s16(a1, l1, wv, 1);
                a2 = vmlal_lane_s16(a2, vget_low_s16(h1), wv, 1);
                a3 = vmlal_high_lane_s16(a3, h1, wv, 1);

                const int16x8_t l2 = vreinterpretq_s16_u16(vmovl_u8(vget_low_u8(p2)));
                const int16x8_t h2 = vreinterpretq_s16_u16(vmovl_high_u8(p2));
                a0 = vmlal_lane_s16(a0, vget_low_s16(l2), wv, 2);
                a1 = vmlal_high_lane_s16(a1, l2, wv, 2);
                a2 = vmlal_lane_s16(a2, vget_low_s16(h2), wv, 2);
                a3 = vmlal_high_lane_s16(a3, h2, wv, 2);

                const int16x8_t l3 = vreinterpretq_s16_u16(vmovl_u8(vget_low_u8(p3)));
                const int16x8_t h3 = vreinterpretq_s16_u16(vmovl_high_u8(p3));
                a0 = vmlal_lane_s16(a0, vget_low_s16(l3), wv, 3);
                a1 = vmlal_high_lane_s16(a1, l3, wv, 3);
                a2 = vmlal_lane_s16(a2, vget_low_s16(h3), wv, 3);
                a3 = vmlal_high_lane_s16(a3, h3, wv, 3);
            }
            for (; k < ysize; ++k) {
                const int16_t wk = w16[k];
                const uint8x16_t p = vld1q_u8(
                    src_plane + static_cast<size_t>(ymin + k) * static_cast<size_t>(width) + x);
                const int16x8_t lo = vreinterpretq_s16_u16(vmovl_u8(vget_low_u8(p)));
                const int16x8_t hi = vreinterpretq_s16_u16(vmovl_high_u8(p));
                a0 = vmlal_n_s16(a0, vget_low_s16(lo), wk);
                a1 = vmlal_high_n_s16(a1, lo, wk);
                a2 = vmlal_n_s16(a2, vget_low_s16(hi), wk);
                a3 = vmlal_high_n_s16(a3, hi, wk);
            }
            const uint16x4_t q0 = vqmovun_s32(vshlq_s32(a0, vneg_pb));
            const uint16x4_t q1 = vqmovun_s32(vshlq_s32(a1, vneg_pb));
            const uint16x4_t q2 = vqmovun_s32(vshlq_s32(a2, vneg_pb));
            const uint16x4_t q3 = vqmovun_s32(vshlq_s32(a3, vneg_pb));
            vst1q_u8(dst_row + x, vcombine_u8(
                vqmovn_u16(vcombine_u16(q0, q1)),
                vqmovn_u16(vcombine_u16(q2, q3))));
        }
    } else {
        for (; x + 16 <= width; x += 16) {
            int32x4_t a0 = vinit, a1 = vinit, a2 = vinit, a3 = vinit;
            int k = 0;
            for (; k + 4 <= ysize; k += 4) {
                const int32x4_t wv = vld1q_s32(w32 + k);
                const uint8_t* base =
                    src_plane + static_cast<size_t>(ymin + k) * static_cast<size_t>(width) + x;
                const uint8x16_t p0 = vld1q_u8(base);
                const uint8x16_t p1 = vld1q_u8(base + width);
                const uint8x16_t p2 = vld1q_u8(base + 2 * width);
                const uint8x16_t p3 = vld1q_u8(base + 3 * width);

                const uint16x8_t l0 = vmovl_u8(vget_low_u8(p0));
                const uint16x8_t h0 = vmovl_high_u8(p0);
                a0 = vmlaq_laneq_s32(a0, vreinterpretq_s32_u32(vmovl_u16(vget_low_u16(l0))), wv, 0);
                a1 = vmlaq_laneq_s32(a1, vreinterpretq_s32_u32(vmovl_high_u16(l0)), wv, 0);
                a2 = vmlaq_laneq_s32(a2, vreinterpretq_s32_u32(vmovl_u16(vget_low_u16(h0))), wv, 0);
                a3 = vmlaq_laneq_s32(a3, vreinterpretq_s32_u32(vmovl_high_u16(h0)), wv, 0);

                const uint16x8_t l1 = vmovl_u8(vget_low_u8(p1));
                const uint16x8_t h1 = vmovl_high_u8(p1);
                a0 = vmlaq_laneq_s32(a0, vreinterpretq_s32_u32(vmovl_u16(vget_low_u16(l1))), wv, 1);
                a1 = vmlaq_laneq_s32(a1, vreinterpretq_s32_u32(vmovl_high_u16(l1)), wv, 1);
                a2 = vmlaq_laneq_s32(a2, vreinterpretq_s32_u32(vmovl_u16(vget_low_u16(h1))), wv, 1);
                a3 = vmlaq_laneq_s32(a3, vreinterpretq_s32_u32(vmovl_high_u16(h1)), wv, 1);

                const uint16x8_t l2 = vmovl_u8(vget_low_u8(p2));
                const uint16x8_t h2 = vmovl_high_u8(p2);
                a0 = vmlaq_laneq_s32(a0, vreinterpretq_s32_u32(vmovl_u16(vget_low_u16(l2))), wv, 2);
                a1 = vmlaq_laneq_s32(a1, vreinterpretq_s32_u32(vmovl_high_u16(l2)), wv, 2);
                a2 = vmlaq_laneq_s32(a2, vreinterpretq_s32_u32(vmovl_u16(vget_low_u16(h2))), wv, 2);
                a3 = vmlaq_laneq_s32(a3, vreinterpretq_s32_u32(vmovl_high_u16(h2)), wv, 2);

                const uint16x8_t l3 = vmovl_u8(vget_low_u8(p3));
                const uint16x8_t h3 = vmovl_high_u8(p3);
                a0 = vmlaq_laneq_s32(a0, vreinterpretq_s32_u32(vmovl_u16(vget_low_u16(l3))), wv, 3);
                a1 = vmlaq_laneq_s32(a1, vreinterpretq_s32_u32(vmovl_high_u16(l3)), wv, 3);
                a2 = vmlaq_laneq_s32(a2, vreinterpretq_s32_u32(vmovl_u16(vget_low_u16(h3))), wv, 3);
                a3 = vmlaq_laneq_s32(a3, vreinterpretq_s32_u32(vmovl_high_u16(h3)), wv, 3);
            }
            for (; k < ysize; ++k) {
                const int32_t wk = w32[k];
                const uint8x16_t p = vld1q_u8(
                    src_plane + static_cast<size_t>(ymin + k) * static_cast<size_t>(width) + x);
                const uint16x8_t lo = vmovl_u8(vget_low_u8(p));
                const uint16x8_t hi = vmovl_high_u8(p);
                a0 = vmlaq_n_s32(a0, vreinterpretq_s32_u32(vmovl_u16(vget_low_u16(lo))), wk);
                a1 = vmlaq_n_s32(a1, vreinterpretq_s32_u32(vmovl_high_u16(lo)), wk);
                a2 = vmlaq_n_s32(a2, vreinterpretq_s32_u32(vmovl_u16(vget_low_u16(hi))), wk);
                a3 = vmlaq_n_s32(a3, vreinterpretq_s32_u32(vmovl_high_u16(hi)), wk);
            }
            const uint16x4_t q0 = vqmovun_s32(vshlq_s32(a0, vneg_pb));
            const uint16x4_t q1 = vqmovun_s32(vshlq_s32(a1, vneg_pb));
            const uint16x4_t q2 = vqmovun_s32(vshlq_s32(a2, vneg_pb));
            const uint16x4_t q3 = vqmovun_s32(vshlq_s32(a3, vneg_pb));
            vst1q_u8(dst_row + x, vcombine_u8(
                vqmovn_u16(vcombine_u16(q0, q1)),
                vqmovn_u16(vcombine_u16(q2, q3))));
        }
    }
#endif
    for (; x < width; ++x) {
        int32_t ss = init;
        for (int k = 0; k < ysize; ++k) {
            ss += static_cast<int32_t>(
                      src_plane[static_cast<size_t>(ymin + k) * static_cast<size_t>(width) + x]) *
                  w32[k];
        }
        dst_row[x] = clip8_s32(ss >> pb);
    }
}

// ============================================================================
// Phase 2: FUSED Stage-1 V + Stage-2 H (keeps Stage-1 output 100% in L1 stack!)
// ============================================================================
static inline void run_fused_stage1v_stage2h_strip(
    const uint8_t* __restrict__ s1h_planar,
    int src_h,
    int mid_w,
    int mid_h,
    uint8_t* __restrict__ s2h_planar,
    int dst_w,
    int y_begin,
    int y_end,
    const FilterTable& v1_tbl,
    const FilterTable& h2_tbl) noexcept {
    const size_t s1_plane_stride = static_cast<size_t>(src_h) * static_cast<size_t>(mid_w);
    const size_t s2_plane_stride = static_cast<size_t>(mid_h) * static_cast<size_t>(dst_w);
    const int row_pad = ((mid_w + 32) + 15) & ~15;

    alignas(64) uint8_t stack_mid[4 * 1024];
    std::vector<uint8_t> heap_mid;
    uint8_t* mid_buf = stack_mid;
    if (4 * row_pad > static_cast<int>(sizeof(stack_mid))) {
        heap_mid.resize(static_cast<size_t>(4 * row_pad));
        mid_buf = heap_mid.data();
    }
    uint8_t* mid_r[4] = {
        mid_buf + 0 * row_pad,
        mid_buf + 1 * row_pad,
        mid_buf + 2 * row_pad,
        mid_buf + 3 * row_pad,
    };

    for (int c = 0; c < 3; ++c) {
        const uint8_t* src_plane = s1h_planar + static_cast<size_t>(c) * s1_plane_stride;
        uint8_t* dst_plane = s2h_planar + static_cast<size_t>(c) * s2_plane_stride;

        int yy = y_begin;
        for (; yy + 4 <= y_end; yy += 4) {
            for (int r = 0; r < 4; ++r) {
                resample_v_planar_row(src_plane, mid_w, yy + r, mid_r[r], v1_tbl);
                std::memset(mid_r[r] + mid_w, 0, 32);
            }
            uint8_t* dst_r[4] = {
                dst_plane + static_cast<size_t>(yy + 0) * static_cast<size_t>(dst_w),
                dst_plane + static_cast<size_t>(yy + 1) * static_cast<size_t>(dst_w),
                dst_plane + static_cast<size_t>(yy + 2) * static_cast<size_t>(dst_w),
                dst_plane + static_cast<size_t>(yy + 3) * static_cast<size_t>(dst_w),
            };
#if WALL_QWEN35_HAS_NEON
            const uint8_t* cr[4] = {mid_r[0], mid_r[1], mid_r[2], mid_r[3]};
            if (h2_tbl.is_identity) {
                for (int r = 0; r < 4; ++r) std::memcpy(dst_r[r], cr[r], static_cast<size_t>(dst_w));
            } else if (h2_tbl.fits_i16) {
                resample_h_planar_4rows_neon_i16(cr, dst_r, h2_tbl);
            } else {
                resample_h_planar_4rows_neon_i32(cr, dst_r, h2_tbl);
            }
#else
            for (int r = 0; r < 4; ++r) {
                resample_h_planar_1row_scalar(mid_r[r], dst_r[r], h2_tbl);
            }
#endif
        }

        for (; yy < y_end; ++yy) {
            resample_v_planar_row(src_plane, mid_w, yy, mid_r[0], v1_tbl);
            std::memset(mid_r[0] + mid_w, 0, 32);
            resample_h_planar_1row_scalar(
                mid_r[0],
                dst_plane + static_cast<size_t>(yy) * static_cast<size_t>(dst_w),
                h2_tbl);
        }
    }
}

// ============================================================================
// Phase 3: FUSED Vertical Resample + Normalize + Temporal Dup + Merge-Block Pack
// Directly scatters 16-pixel patch rows into [patches, 1536] FP16 or FP32.
// ============================================================================
static inline void store_patch_row16_fp16_from_u8(
    const uint8_t* __restrict__ pix16,
    uint16_t* __restrict__ d0) noexcept {
    uint16_t* __restrict__ d1 = d0 + 256;
#if WALL_QWEN35_HAS_NEON && defined(__aarch64__)
    const float32x4_t vm1 = vdupq_n_f32(-1.0f);
    const float32x4_t vinv = vdupq_n_f32(1.0f / 127.5f);
    const uint8x16_t p = vld1q_u8(pix16);
    const uint16x8_t u01 = vmovl_u8(vget_low_u8(p));
    const uint16x8_t u23 = vmovl_high_u8(p);
    const float32x4_t f0 = vfmaq_f32(vm1, vcvtq_f32_u32(vmovl_u16(vget_low_u16(u01))), vinv);
    const float32x4_t f1 = vfmaq_f32(vm1, vcvtq_f32_u32(vmovl_high_u16(u01)), vinv);
    const float32x4_t f2 = vfmaq_f32(vm1, vcvtq_f32_u32(vmovl_u16(vget_low_u16(u23))), vinv);
    const float32x4_t f3 = vfmaq_f32(vm1, vcvtq_f32_u32(vmovl_high_u16(u23)), vinv);
    const uint16x8_t h0 = vreinterpretq_u16_f16(vcvt_high_f16_f32(vcvt_f16_f32(f0), f1));
    const uint16x8_t h1 = vreinterpretq_u16_f16(vcvt_high_f16_f32(vcvt_f16_f32(f2), f3));
    vst1q_u16(d0, h0);
    vst1q_u16(d0 + 8, h1);
    vst1q_u16(d1, h0);
    vst1q_u16(d1 + 8, h1);
#else
    const auto& lut = get_fp16_lut();
    for (int px = 0; px < 16; ++px) {
        const uint16_t h = lut[pix16[px]];
        d0[px] = h;
        d1[px] = h;
    }
#endif
}

static inline void store_patch_row16_fp32_from_u8(
    const uint8_t* __restrict__ pix16,
    float* __restrict__ d0) noexcept {
    float* __restrict__ d1 = d0 + 256;
    const auto& lut = get_fp32_lut();
    for (int px = 0; px < 16; ++px) {
        const float v = lut[pix16[px]];
        d0[px] = v;
        d1[px] = v;
    }
}

static inline void run_fused_v_pack_patch_row(
    const uint8_t* __restrict__ src_planar,
    int in_h,
    int dst_w,
    int pr,
    uint16_t* __restrict__ dst_fp16,
    float* __restrict__ dst_fp32,
    const FilterTable& v_tbl) noexcept {
    const size_t plane_stride = static_cast<size_t>(in_h) * static_cast<size_t>(dst_w);
    const int merge_cols = dst_w >> 5;
    const int patch_cols = dst_w >> 4;
    const int mr = pr >> 1;
    const int a = pr & 1;
    const int y0 = pr * 16;

    if (v_tbl.is_identity) {
        for (int c = 0; c < 3; ++c) {
            const uint8_t* plane = src_planar + static_cast<size_t>(c) * plane_stride;
            for (int py = 0; py < 16; ++py) {
                const uint8_t* srow = plane + static_cast<size_t>(y0 + py) * static_cast<size_t>(dst_w);
                for (int pc = 0; pc < patch_cols; ++pc) {
                    const int patch_idx = 4 * (mr * merge_cols + (pc >> 1)) + (a << 1) + (pc & 1);
                    const size_t out_off =
                        static_cast<size_t>(patch_idx) * 1536u + static_cast<size_t>(c) * 512u +
                        static_cast<size_t>(py) * 16u;
                    if (dst_fp16) {
                        store_patch_row16_fp16_from_u8(srow + pc * 16, dst_fp16 + out_off);
                    } else {
                        store_patch_row16_fp32_from_u8(srow + pc * 16, dst_fp32 + out_off);
                    }
                }
            }
        }
        return;
    }

    const int pb = v_tbl.precision_bits;
    const int32_t init = 1 << (pb - 1);
    const int kpad = v_tbl.ksize_pad4;

#if WALL_QWEN35_HAS_NEON && defined(__aarch64__)
    const int32x4_t vinit = vdupq_n_s32(init);
    const int32x4_t vneg_pb = vdupq_n_s32(-pb);
    const uint16x8_t v255 = vdupq_n_u16(255u);
    const float32x4_t vm1 = vdupq_n_f32(-1.0f);
    const float32x4_t vinv = vdupq_n_f32(1.0f / 127.5f);
    const float32x4_t v1275 = vdupq_n_f32(127.5f);

    if (v_tbl.fits_i16 && v_tbl.ksize_pad4 == 4) {
        // Ultra-fast fused Stage-2 V (<=4 int16 taps) + direct FP16/FP32 merge-block store.
        for (int c = 0; c < 3; ++c) {
            const uint8_t* plane = src_planar + static_cast<size_t>(c) * plane_stride;
            for (int py = 0; py < 16; ++py) {
                const int yy = y0 + py;
                const int ymin = v_tbl.bounds[yy * 2 + 0];
                const int ysize = v_tbl.bounds[yy * 2 + 1];
                const int16x4_t wv = vld1_s16(v_tbl.weights_i16.data() + yy * 4);
                const uint8_t* r0 = plane + static_cast<size_t>(ymin) * static_cast<size_t>(dst_w);
                const uint8_t* r1 = (ysize > 1) ? (r0 + dst_w) : r0;
                const uint8_t* r2 = (ysize > 2) ? (r0 + 2 * dst_w) : r0;
                const uint8_t* r3 = (ysize > 3) ? (r0 + 3 * dst_w) : r0;

                for (int pc = 0; pc < patch_cols; ++pc) {
                    const int x0 = pc * 16;
                    const uint8x16_t p0 = vld1q_u8(r0 + x0);
                    const uint8x16_t p1 = vld1q_u8(r1 + x0);
                    const uint8x16_t p2 = vld1q_u8(r2 + x0);
                    const uint8x16_t p3 = vld1q_u8(r3 + x0);

                    const int16x8_t l0 = vreinterpretq_s16_u16(vmovl_u8(vget_low_u8(p0)));
                    const int16x8_t h0 = vreinterpretq_s16_u16(vmovl_high_u8(p0));
                    int32x4_t a0 = vmlal_lane_s16(vinit, vget_low_s16(l0), wv, 0);
                    int32x4_t a1 = vmlal_high_lane_s16(vinit, l0, wv, 0);
                    int32x4_t a2 = vmlal_lane_s16(vinit, vget_low_s16(h0), wv, 0);
                    int32x4_t a3 = vmlal_high_lane_s16(vinit, h0, wv, 0);

                    const int16x8_t l1 = vreinterpretq_s16_u16(vmovl_u8(vget_low_u8(p1)));
                    const int16x8_t h1 = vreinterpretq_s16_u16(vmovl_high_u8(p1));
                    a0 = vmlal_lane_s16(a0, vget_low_s16(l1), wv, 1);
                    a1 = vmlal_high_lane_s16(a1, l1, wv, 1);
                    a2 = vmlal_lane_s16(a2, vget_low_s16(h1), wv, 1);
                    a3 = vmlal_high_lane_s16(a3, h1, wv, 1);

                    const int16x8_t l2 = vreinterpretq_s16_u16(vmovl_u8(vget_low_u8(p2)));
                    const int16x8_t h2 = vreinterpretq_s16_u16(vmovl_high_u8(p2));
                    a0 = vmlal_lane_s16(a0, vget_low_s16(l2), wv, 2);
                    a1 = vmlal_high_lane_s16(a1, l2, wv, 2);
                    a2 = vmlal_lane_s16(a2, vget_low_s16(h2), wv, 2);
                    a3 = vmlal_high_lane_s16(a3, h2, wv, 2);

                    const int16x8_t l3 = vreinterpretq_s16_u16(vmovl_u8(vget_low_u8(p3)));
                    const int16x8_t h3 = vreinterpretq_s16_u16(vmovl_high_u8(p3));
                    a0 = vmlal_lane_s16(a0, vget_low_s16(l3), wv, 3);
                    a1 = vmlal_high_lane_s16(a1, l3, wv, 3);
                    a2 = vmlal_lane_s16(a2, vget_low_s16(h3), wv, 3);
                    a3 = vmlal_high_lane_s16(a3, h3, wv, 3);

                    const uint16x4_t q0 = vqmovun_s32(pb == 14 ? vshrq_n_s32(a0, 14) : vshlq_s32(a0, vneg_pb));
                    const uint16x4_t q1 = vqmovun_s32(pb == 14 ? vshrq_n_s32(a1, 14) : vshlq_s32(a1, vneg_pb));
                    const uint16x4_t q2 = vqmovun_s32(pb == 14 ? vshrq_n_s32(a2, 14) : vshlq_s32(a2, vneg_pb));
                    const uint16x4_t q3 = vqmovun_s32(pb == 14 ? vshrq_n_s32(a3, 14) : vshlq_s32(a3, vneg_pb));
                    const uint16x8_t u01 = vminq_u16(vcombine_u16(q0, q1), v255);
                    const uint16x8_t u23 = vminq_u16(vcombine_u16(q2, q3), v255);

                    const int patch_idx = 4 * (mr * merge_cols + (pc >> 1)) + (a << 1) + (pc & 1);
                    const size_t out_off =
                        static_cast<size_t>(patch_idx) * 1536u + static_cast<size_t>(c) * 512u +
                        static_cast<size_t>(py) * 16u;

                    if (dst_fp16) {
                        const float32x4_t f0 =
                            vfmaq_f32(vm1, vcvtq_f32_u32(vmovl_u16(vget_low_u16(u01))), vinv);
                        const float32x4_t f1 =
                            vfmaq_f32(vm1, vcvtq_f32_u32(vmovl_high_u16(u01)), vinv);
                        const float32x4_t f2 =
                            vfmaq_f32(vm1, vcvtq_f32_u32(vmovl_u16(vget_low_u16(u23))), vinv);
                        const float32x4_t f3 =
                            vfmaq_f32(vm1, vcvtq_f32_u32(vmovl_high_u16(u23)), vinv);
                        const uint16x8_t hh0 =
                            vreinterpretq_u16_f16(vcvt_high_f16_f32(vcvt_f16_f32(f0), f1));
                        const uint16x8_t hh1 =
                            vreinterpretq_u16_f16(vcvt_high_f16_f32(vcvt_f16_f32(f2), f3));
                        uint16_t* d0 = dst_fp16 + out_off;
                        uint16_t* d1 = d0 + 256;
                        vst1q_u16(d0, hh0);
                        vst1q_u16(d0 + 8, hh1);
                        vst1q_u16(d1, hh0);
                        vst1q_u16(d1 + 8, hh1);
                    } else {
                        const float32x4_t f0 = vdivq_f32(
                            vsubq_f32(vcvtq_f32_u32(vmovl_u16(vget_low_u16(u01))), v1275), v1275);
                        const float32x4_t f1 = vdivq_f32(
                            vsubq_f32(vcvtq_f32_u32(vmovl_high_u16(u01)), v1275), v1275);
                        const float32x4_t f2 = vdivq_f32(
                            vsubq_f32(vcvtq_f32_u32(vmovl_u16(vget_low_u16(u23))), v1275), v1275);
                        const float32x4_t f3 = vdivq_f32(
                            vsubq_f32(vcvtq_f32_u32(vmovl_high_u16(u23)), v1275), v1275);
                        float* d0 = dst_fp32 + out_off;
                        float* d1 = d0 + 256;
                        vst1q_f32(d0 + 0, f0);
                        vst1q_f32(d0 + 4, f1);
                        vst1q_f32(d0 + 8, f2);
                        vst1q_f32(d0 + 12, f3);
                        vst1q_f32(d1 + 0, f0);
                        vst1q_f32(d1 + 4, f1);
                        vst1q_f32(d1 + 8, f2);
                        vst1q_f32(d1 + 12, f3);
                    }
                }
            }
        }
        return;
    }

    // General NEON V (any tap count, int32 weights â€” e.g., single-stage PIL or Stage-2 PIL) + fused pack.
    for (int c = 0; c < 3; ++c) {
        const uint8_t* plane = src_planar + static_cast<size_t>(c) * plane_stride;
        for (int py = 0; py < 16; ++py) {
            const int yy = y0 + py;
            const int ymin = v_tbl.bounds[yy * 2 + 0];
            const int ysize = v_tbl.bounds[yy * 2 + 1];
            const int32_t* w32 =
                v_tbl.weights_i32.data() + static_cast<size_t>(yy) * static_cast<size_t>(kpad);

            for (int pc = 0; pc < patch_cols; ++pc) {
                const int x0 = pc * 16;
                int32x4_t a0 = vinit, a1 = vinit, a2 = vinit, a3 = vinit;
                int k = 0;
                for (; k + 4 <= ysize; k += 4) {
                    const int32x4_t wv = vld1q_s32(w32 + k);
                    const uint8_t* base =
                        plane + static_cast<size_t>(ymin + k) * static_cast<size_t>(dst_w) + x0;
                    const uint8x16_t p0 = vld1q_u8(base);
                    const uint8x16_t p1 = vld1q_u8(base + dst_w);
                    const uint8x16_t p2 = vld1q_u8(base + 2 * dst_w);
                    const uint8x16_t p3 = vld1q_u8(base + 3 * dst_w);

                    const uint16x8_t l0 = vmovl_u8(vget_low_u8(p0));
                    const uint16x8_t h0 = vmovl_high_u8(p0);
                    a0 = vmlaq_laneq_s32(a0, vreinterpretq_s32_u32(vmovl_u16(vget_low_u16(l0))), wv, 0);
                    a1 = vmlaq_laneq_s32(a1, vreinterpretq_s32_u32(vmovl_high_u16(l0)), wv, 0);
                    a2 = vmlaq_laneq_s32(a2, vreinterpretq_s32_u32(vmovl_u16(vget_low_u16(h0))), wv, 0);
                    a3 = vmlaq_laneq_s32(a3, vreinterpretq_s32_u32(vmovl_high_u16(h0)), wv, 0);

                    const uint16x8_t l1 = vmovl_u8(vget_low_u8(p1));
                    const uint16x8_t h1 = vmovl_high_u8(p1);
                    a0 = vmlaq_laneq_s32(a0, vreinterpretq_s32_u32(vmovl_u16(vget_low_u16(l1))), wv, 1);
                    a1 = vmlaq_laneq_s32(a1, vreinterpretq_s32_u32(vmovl_high_u16(l1)), wv, 1);
                    a2 = vmlaq_laneq_s32(a2, vreinterpretq_s32_u32(vmovl_u16(vget_low_u16(h1))), wv, 1);
                    a3 = vmlaq_laneq_s32(a3, vreinterpretq_s32_u32(vmovl_high_u16(h1)), wv, 1);

                    const uint16x8_t l2 = vmovl_u8(vget_low_u8(p2));
                    const uint16x8_t h2 = vmovl_high_u8(p2);
                    a0 = vmlaq_laneq_s32(a0, vreinterpretq_s32_u32(vmovl_u16(vget_low_u16(l2))), wv, 2);
                    a1 = vmlaq_laneq_s32(a1, vreinterpretq_s32_u32(vmovl_high_u16(l2)), wv, 2);
                    a2 = vmlaq_laneq_s32(a2, vreinterpretq_s32_u32(vmovl_u16(vget_low_u16(h2))), wv, 2);
                    a3 = vmlaq_laneq_s32(a3, vreinterpretq_s32_u32(vmovl_high_u16(h2)), wv, 2);

                    const uint16x8_t l3 = vmovl_u8(vget_low_u8(p3));
                    const uint16x8_t h3 = vmovl_high_u8(p3);
                    a0 = vmlaq_laneq_s32(a0, vreinterpretq_s32_u32(vmovl_u16(vget_low_u16(l3))), wv, 3);
                    a1 = vmlaq_laneq_s32(a1, vreinterpretq_s32_u32(vmovl_high_u16(l3)), wv, 3);
                    a2 = vmlaq_laneq_s32(a2, vreinterpretq_s32_u32(vmovl_u16(vget_low_u16(h3))), wv, 3);
                    a3 = vmlaq_laneq_s32(a3, vreinterpretq_s32_u32(vmovl_high_u16(h3)), wv, 3);
                }
                for (; k < ysize; ++k) {
                    const int32_t wk = w32[k];
                    const uint8x16_t p = vld1q_u8(
                        plane + static_cast<size_t>(ymin + k) * static_cast<size_t>(dst_w) + x0);
                    const uint16x8_t lo = vmovl_u8(vget_low_u8(p));
                    const uint16x8_t hi = vmovl_high_u8(p);
                    a0 = vmlaq_n_s32(a0, vreinterpretq_s32_u32(vmovl_u16(vget_low_u16(lo))), wk);
                    a1 = vmlaq_n_s32(a1, vreinterpretq_s32_u32(vmovl_high_u16(lo)), wk);
                    a2 = vmlaq_n_s32(a2, vreinterpretq_s32_u32(vmovl_u16(vget_low_u16(hi))), wk);
                    a3 = vmlaq_n_s32(a3, vreinterpretq_s32_u32(vmovl_high_u16(hi)), wk);
                }

                const uint16x4_t q0 = vqmovun_s32(vshlq_s32(a0, vneg_pb));
                const uint16x4_t q1 = vqmovun_s32(vshlq_s32(a1, vneg_pb));
                const uint16x4_t q2 = vqmovun_s32(vshlq_s32(a2, vneg_pb));
                const uint16x4_t q3 = vqmovun_s32(vshlq_s32(a3, vneg_pb));
                const uint16x8_t u01 = vminq_u16(vcombine_u16(q0, q1), v255);
                const uint16x8_t u23 = vminq_u16(vcombine_u16(q2, q3), v255);

                const int patch_idx = 4 * (mr * merge_cols + (pc >> 1)) + (a << 1) + (pc & 1);
                const size_t out_off =
                    static_cast<size_t>(patch_idx) * 1536u + static_cast<size_t>(c) * 512u +
                    static_cast<size_t>(py) * 16u;
                if (dst_fp16) {
                    const float32x4_t f0 =
                        vfmaq_f32(vm1, vcvtq_f32_u32(vmovl_u16(vget_low_u16(u01))), vinv);
                    const float32x4_t f1 =
                        vfmaq_f32(vm1, vcvtq_f32_u32(vmovl_high_u16(u01)), vinv);
                    const float32x4_t f2 =
                        vfmaq_f32(vm1, vcvtq_f32_u32(vmovl_u16(vget_low_u16(u23))), vinv);
                    const float32x4_t f3 =
                        vfmaq_f32(vm1, vcvtq_f32_u32(vmovl_high_u16(u23)), vinv);
                    const uint16x8_t hh0 =
                        vreinterpretq_u16_f16(vcvt_high_f16_f32(vcvt_f16_f32(f0), f1));
                    const uint16x8_t hh1 =
                        vreinterpretq_u16_f16(vcvt_high_f16_f32(vcvt_f16_f32(f2), f3));
                    uint16_t* d0 = dst_fp16 + out_off;
                    uint16_t* d1 = d0 + 256;
                    vst1q_u16(d0, hh0);
                    vst1q_u16(d0 + 8, hh1);
                    vst1q_u16(d1, hh0);
                    vst1q_u16(d1 + 8, hh1);
                } else {
                    const float32x4_t f0 = vdivq_f32(
                        vsubq_f32(vcvtq_f32_u32(vmovl_u16(vget_low_u16(u01))), v1275), v1275);
                    const float32x4_t f1 = vdivq_f32(
                        vsubq_f32(vcvtq_f32_u32(vmovl_high_u16(u01)), v1275), v1275);
                    const float32x4_t f2 = vdivq_f32(
                        vsubq_f32(vcvtq_f32_u32(vmovl_u16(vget_low_u16(u23))), v1275), v1275);
                    const float32x4_t f3 = vdivq_f32(
                        vsubq_f32(vcvtq_f32_u32(vmovl_high_u16(u23)), v1275), v1275);
                    float* d0 = dst_fp32 + out_off;
                    float* d1 = d0 + 256;
                    vst1q_f32(d0 + 0, f0);
                    vst1q_f32(d0 + 4, f1);
                    vst1q_f32(d0 + 8, f2);
                    vst1q_f32(d0 + 12, f3);
                    vst1q_f32(d1 + 0, f0);
                    vst1q_f32(d1 + 4, f1);
                    vst1q_f32(d1 + 8, f2);
                    vst1q_f32(d1 + 12, f3);
                }
            }
        }
    }
#else
    // Scalar fallback.
    alignas(16) uint8_t row_pix[16];
    for (int c = 0; c < 3; ++c) {
        const uint8_t* plane = src_planar + static_cast<size_t>(c) * plane_stride;
        for (int py = 0; py < 16; ++py) {
            const int yy = y0 + py;
            const int ymin = v_tbl.bounds[yy * 2 + 0];
            const int ysize = v_tbl.bounds[yy * 2 + 1];
            const int32_t* w32 =
                v_tbl.weights_i32.data() + static_cast<size_t>(yy) * static_cast<size_t>(kpad);
            for (int pc = 0; pc < patch_cols; ++pc) {
                const int x0 = pc * 16;
                for (int px = 0; px < 16; ++px) {
                    int32_t ss = init;
                    for (int k = 0; k < ysize; ++k) {
                        ss += static_cast<int32_t>(
                                  plane[static_cast<size_t>(ymin + k) * static_cast<size_t>(dst_w) +
                                        x0 + px]) *
                              w32[k];
                    }
                    row_pix[px] = clip8_s32(ss >> pb);
                }
                const int patch_idx = 4 * (mr * merge_cols + (pc >> 1)) + (a << 1) + (pc & 1);
                const size_t out_off =
                    static_cast<size_t>(patch_idx) * 1536u + static_cast<size_t>(c) * 512u +
                    static_cast<size_t>(py) * 16u;
                if (dst_fp16) {
                    store_patch_row16_fp16_from_u8(row_pix, dst_fp16 + out_off);
                } else {
                    store_patch_row16_fp32_from_u8(row_pix, dst_fp32 + out_off);
                }
            }
        }
    }
#endif
}

// Interleave 3 planar rows -> HWC RGB row (for resize_bicubic_u8_hwc).
static inline void interleave_row_rgb(
    const uint8_t* __restrict__ r_in,
    const uint8_t* __restrict__ g_in,
    const uint8_t* __restrict__ b_in,
    int width,
    uint8_t* __restrict__ dst_rgb) noexcept {
    int x = 0;
#if WALL_QWEN35_HAS_NEON
    for (; x + 16 <= width; x += 16) {
        uint8x16x3_t rgb;
        rgb.val[0] = vld1q_u8(r_in + x);
        rgb.val[1] = vld1q_u8(g_in + x);
        rgb.val[2] = vld1q_u8(b_in + x);
        vst3q_u8(dst_rgb + x * 3, rgb);
    }
#endif
    for (; x < width; ++x) {
        dst_rgb[x * 3 + 0] = r_in[x];
        dst_rgb[x * 3 + 1] = g_in[x];
        dst_rgb[x * 3 + 2] = b_in[x];
    }
}

}  // namespace detail

// ============================================================================
// Public API
// ============================================================================

inline void warmup_default_tables(int num_threads = 0) {
    auto& cache = detail::FilterTableCache::instance();
    // Standard yicheng / ces-v1010 Stage-1 (Pillow) & Stage-2 (Torchvision) geometries:
    // face_view: 1280x720 -> 224x128 -> 352x224
    // wrist_views: 640x480 -> 224x160 -> 320x224
    cache.get(1280, 224, BicubicQuantMode::PillowInt32);
    cache.get(720, 128, BicubicQuantMode::PillowInt32);
    cache.get(640, 224, BicubicQuantMode::PillowInt32);
    cache.get(480, 160, BicubicQuantMode::PillowInt32);
    cache.get(224, 352, BicubicQuantMode::TorchInt16);
    cache.get(128, 224, BicubicQuantMode::TorchInt16);
    cache.get(224, 320, BicubicQuantMode::TorchInt16);
    cache.get(160, 224, BicubicQuantMode::TorchInt16);
    (void)detail::get_fp16_lut();
    (void)detail::get_fp32_lut();
    // Pre-size reusable scratch buffers for 3 standard cameras (1.13 MB + 0.44 MB).
    constexpr size_t kDefaultS1Bytes = 3u * (720u * 224u + 2u * 480u * 224u);
    constexpr size_t kDefaultS2Bytes = 3u * (128u * 352u + 2u * 160u * 320u);
    if (num_threads >= 0) {
        detail::WorkerPool::instance().execute(
            num_threads, kDefaultS1Bytes, kDefaultS2Bytes,
            [](detail::WorkerPool::ScratchArena&, int, int) {});
    }
}

// Single-stage bit-exact bicubic resize (HWC RGB/RGBX uint8 -> HWC RGB uint8).
inline void resize_bicubic_u8_hwc(
    const uint8_t* src,
    int src_w,
    int src_h,
    int src_row_stride,
    int src_pixel_stride,
    uint8_t* dst,
    int dst_w,
    int dst_h,
    BicubicQuantMode mode = BicubicQuantMode::PillowInt32,
    int num_threads = 0) {
    if (!src || !dst || src_w <= 0 || src_h <= 0 || dst_w <= 0 || dst_h <= 0) {
        throw std::invalid_argument("wall_qwen35_neon::resize_bicubic_u8_hwc: invalid arguments");
    }
    if (src_pixel_stride != 3 && src_pixel_stride != 4) {
        throw std::invalid_argument("wall_qwen35_neon: src_pixel_stride must be 3 or 4");
    }
    const int row_stride = (src_row_stride > 0) ? src_row_stride : (src_w * src_pixel_stride);

    auto& cache = detail::FilterTableCache::instance();
    auto h_tbl = cache.get(src_w, dst_w, mode);
    auto v_tbl = cache.get(src_h, dst_h, mode);

    const size_t h_plane_stride = static_cast<size_t>(src_h) * static_cast<size_t>(dst_w);
    const size_t h_buf_bytes = 3u * h_plane_stride;
    const int h_chunk = 16;
    const int v_chunk = 8;
    const int num_h_tasks = (src_h + h_chunk - 1) / h_chunk;
    const int num_v_tasks = (dst_h + v_chunk - 1) / v_chunk;

    std::atomic<int> next_h{0};
    std::atomic<int> next_v{0};
    detail::SpinBarrier bar_hv;

    detail::WorkerPool::instance().execute(
        num_threads, h_buf_bytes, 0,
        [&](detail::WorkerPool::ScratchArena& arena, int, int total_threads) {
            uint8_t* h_buf = arena.stage1_h_buf.data();

            // Phase 1: Horizontal (HWC -> planar [3, src_h, dst_w])
            while (true) {
                const int idx = next_h.fetch_add(1, std::memory_order_relaxed);
                if (idx >= num_h_tasks) break;
                const int y0 = idx * h_chunk;
                const int y1 = std::min(y0 + h_chunk, src_h);
                detail::run_stage1_h_strip(
                    src, nullptr, src_w, src_h, row_stride, src_pixel_stride, h_buf, y0, y1, *h_tbl);
            }

            bar_hv.arrive_and_wait(total_threads);

            // Phase 2: Vertical + interleave to HWC RGB
            const uint8_t* p0 = h_buf;
            const uint8_t* p1 = h_buf + h_plane_stride;
            const uint8_t* p2 = h_buf + 2 * h_plane_stride;
            alignas(64) uint8_t stack_rgb[3 * 2048];
            std::vector<uint8_t> heap_rgb;
            uint8_t* rbuf = stack_rgb;
            if (3 * dst_w > static_cast<int>(sizeof(stack_rgb))) {
                heap_rgb.resize(static_cast<size_t>(3 * dst_w));
                rbuf = heap_rgb.data();
            }
            uint8_t* r_row = rbuf;
            uint8_t* g_row = rbuf + dst_w;
            uint8_t* b_row = rbuf + 2 * dst_w;

            while (true) {
                const int idx = next_v.fetch_add(1, std::memory_order_relaxed);
                if (idx >= num_v_tasks) break;
                const int y0 = idx * v_chunk;
                const int y1 = std::min(y0 + v_chunk, dst_h);
                for (int yy = y0; yy < y1; ++yy) {
                    detail::resample_v_planar_row(p0, dst_w, yy, r_row, *v_tbl);
                    detail::resample_v_planar_row(p1, dst_w, yy, g_row, *v_tbl);
                    detail::resample_v_planar_row(p2, dst_w, yy, b_row, *v_tbl);
                    detail::interleave_row_rgb(
                        r_row, g_row, b_row, dst_w,
                        dst + static_cast<size_t>(yy) * static_cast<size_t>(dst_w) * 3u);
                }
            }
        });
}

// Fused batch two-stage (or single-stage when mid==dst) bit-exact bicubic resize
// + normalization + temporal duplication + merge-block FP16/FP32 patch packing.
inline void resize_two_stage_pack_fp16_batch(
    const CameraSpec* cameras,
    int num_cameras,
    int num_threads = 0) {
    if (num_cameras <= 0) return;
    if (!cameras) {
        throw std::invalid_argument("wall_qwen35_neon: cameras pointer is null");
    }

    struct PreparedCam {
        CameraSpec spec;
        int row_stride = 0;
        bool two_stage = true;
        size_t s1h_offset = 0;
        size_t s2h_offset = 0;
        std::shared_ptr<const detail::FilterTable> h1;
        std::shared_ptr<const detail::FilterTable> v1;
        std::shared_ptr<const detail::FilterTable> h2;
        std::shared_ptr<const detail::FilterTable> v2;
    };

    auto& cache = detail::FilterTableCache::instance();
    std::vector<PreparedCam> cams(static_cast<size_t>(num_cameras));
    size_t total_s1h_bytes = 0;
    size_t total_s2h_bytes = 0;
    bool any_two_stage = false;

    for (int i = 0; i < num_cameras; ++i) {
        const CameraSpec& c = cameras[i];
        if ((!c.src_rgb && !c.src_row_ptrs) || (!c.dst_fp16 && !c.dst_fp32)) {
            throw std::invalid_argument("wall_qwen35_neon: null source or destination pointer");
        }
        if (c.src_w <= 0 || c.src_h <= 0 || c.mid_w <= 0 || c.mid_h <= 0 ||
            c.dst_w <= 0 || c.dst_h <= 0) {
            throw std::invalid_argument("wall_qwen35_neon: image dimensions must be positive");
        }
        if ((c.dst_w % 32) != 0 || (c.dst_h % 32) != 0) {
            throw std::invalid_argument("wall_qwen35_neon: dst_w and dst_h must be divisible by 32");
        }
        if (c.src_pixel_stride != 3 && c.src_pixel_stride != 4) {
            throw std::invalid_argument("wall_qwen35_neon: src_pixel_stride must be 3 or 4");
        }

        PreparedCam& pc = cams[static_cast<size_t>(i)];
        pc.spec = c;
        pc.row_stride = (c.src_row_stride > 0) ? c.src_row_stride : (c.src_w * c.src_pixel_stride);
        pc.two_stage = (c.mid_w != c.dst_w) || (c.mid_h != c.dst_h);
        if (pc.two_stage) any_two_stage = true;

        pc.h1 = cache.get(c.src_w, c.mid_w, c.stage1_mode);
        pc.v1 = cache.get(c.src_h, c.mid_h, c.stage1_mode);
        if (pc.two_stage) {
            pc.h2 = cache.get(c.mid_w, c.dst_w, c.stage2_mode);
            pc.v2 = cache.get(c.mid_h, c.dst_h, c.stage2_mode);
        }

        // 64-byte aligned scratch offsets per camera to avoid false sharing across cameras.
        pc.s1h_offset = (total_s1h_bytes + 63u) & ~size_t{63u};
        total_s1h_bytes = pc.s1h_offset +
            static_cast<size_t>(3) * static_cast<size_t>(c.src_h) * static_cast<size_t>(c.mid_w);

        if (pc.two_stage) {
            pc.s2h_offset = (total_s2h_bytes + 63u) & ~size_t{63u};
            total_s2h_bytes = pc.s2h_offset +
                static_cast<size_t>(3) * static_cast<size_t>(c.mid_h) * static_cast<size_t>(c.dst_w);
        }
    }

    // Build flat, fine-grained work item tables across all cameras for optimal load balancing.
    struct RowTask {
        int cam_idx;
        int y0;
        int y1;
    };
    struct PatchRowTask {
        int cam_idx;
        int pr;
    };

    std::vector<RowTask> phase1_tasks;
    std::vector<RowTask> phase2_tasks;
    std::vector<PatchRowTask> phase3_tasks;
    phase1_tasks.reserve(256);
    phase2_tasks.reserve(128);
    phase3_tasks.reserve(64);

    constexpr int kPhase1Chunk = 8;   // Multiple of 4 rows for 4-row NEON/SDOT batching
    constexpr int kPhase2Chunk = 4;   // Multiple of 4 rows for 4-row fused Stage1-V + Stage2-H

    for (int i = 0; i < num_cameras; ++i) {
        const auto& c = cams[static_cast<size_t>(i)].spec;
        for (int y = 0; y < c.src_h; y += kPhase1Chunk) {
            phase1_tasks.push_back({i, y, std::min(y + kPhase1Chunk, c.src_h)});
        }
        if (cams[static_cast<size_t>(i)].two_stage) {
            for (int y = 0; y < c.mid_h; y += kPhase2Chunk) {
                phase2_tasks.push_back({i, y, std::min(y + kPhase2Chunk, c.mid_h)});
            }
        }
        const int patch_rows = c.dst_h / 16;
        for (int pr = 0; pr < patch_rows; ++pr) {
            phase3_tasks.push_back({i, pr});
        }
    }

    const int n_p1 = static_cast<int>(phase1_tasks.size());
    const int n_p2 = static_cast<int>(phase2_tasks.size());
    const int n_p3 = static_cast<int>(phase3_tasks.size());

    std::atomic<int> next_p1{0};
    std::atomic<int> next_p2{0};
    std::atomic<int> next_p3{0};
    detail::SpinBarrier bar1;
    detail::SpinBarrier bar2;

    detail::WorkerPool::instance().execute(
        num_threads, total_s1h_bytes, total_s2h_bytes,
        [&](detail::WorkerPool::ScratchArena& arena, int, int total_threads) {
            uint8_t* const s1h_base = arena.stage1_h_buf.data();
            uint8_t* const s2h_base = arena.stage2_h_buf.data();

            // Phase 1: Stage-1 H (all cameras, dynamic work stealing)
            while (true) {
                const int idx = next_p1.fetch_add(1, std::memory_order_relaxed);
                if (idx >= n_p1) break;
                const RowTask t = phase1_tasks[static_cast<size_t>(idx)];
                const PreparedCam& pc = cams[static_cast<size_t>(t.cam_idx)];
                detail::run_stage1_h_strip(
                    pc.spec.src_rgb, pc.spec.src_row_ptrs, pc.spec.src_w, pc.spec.src_h, pc.row_stride,
                    pc.spec.src_pixel_stride, s1h_base + pc.s1h_offset,
                    t.y0, t.y1, *pc.h1);
            }

            bar1.arrive_and_wait(total_threads);

            // Phase 2: Fused Stage-1 V + Stage-2 H (for two-stage cameras only)
            if (any_two_stage) {
                while (true) {
                    const int idx = next_p2.fetch_add(1, std::memory_order_relaxed);
                    if (idx >= n_p2) break;
                    const RowTask t = phase2_tasks[static_cast<size_t>(idx)];
                    const PreparedCam& pc = cams[static_cast<size_t>(t.cam_idx)];
                    detail::run_fused_stage1v_stage2h_strip(
                        s1h_base + pc.s1h_offset, pc.spec.src_h,
                        pc.spec.mid_w, pc.spec.mid_h,
                        s2h_base + pc.s2h_offset, pc.spec.dst_w,
                        t.y0, t.y1, *pc.v1, *pc.h2);
                }

                bar2.arrive_and_wait(total_threads);
            }

            // Phase 3: Fused Final-V + Normalize + Temporal Dup + Merge-Block FP16/FP32 Pack
            while (true) {
                const int idx = next_p3.fetch_add(1, std::memory_order_relaxed);
                if (idx >= n_p3) break;
                const PatchRowTask t = phase3_tasks[static_cast<size_t>(idx)];
                const PreparedCam& pc = cams[static_cast<size_t>(t.cam_idx)];
                if (pc.two_stage) {
                    detail::run_fused_v_pack_patch_row(
                        s2h_base + pc.s2h_offset, pc.spec.mid_h, pc.spec.dst_w,
                        t.pr, pc.spec.dst_fp16, pc.spec.dst_fp32, *pc.v2);
                } else {
                    detail::run_fused_v_pack_patch_row(
                        s1h_base + pc.s1h_offset, pc.spec.src_h, pc.spec.dst_w,
                        t.pr, pc.spec.dst_fp16, pc.spec.dst_fp32, *pc.v1);
                }
            }
        });
}

inline void resize_two_stage_pack_fp16(const CameraSpec& cam, int num_threads = 0) {
    resize_two_stage_pack_fp16_batch(&cam, 1, num_threads);
}

}  // namespace wall_qwen35_neon

