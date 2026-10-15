#include "rpu_inflight.h"

#include <chrono>
#include <mutex>
#include <string>
#include <utility>
#include <vector>

#include <c10/util/Exception.h>

#include "rhino_launch_queue.h"

namespace rpu_inflight {

std::atomic<bool> g_active{false};

namespace {

std::mutex g_mutex;
::rhino_lkn::Queue_t* g_queue = nullptr;
std::string g_label;
std::vector<std::pair<void (*)(void*), void*>> g_deferred_frees;
Stats g_stats;
thread_local bool t_deferred_requested = false;

}  // namespace

void begin(::rhino_lkn::Queue_t* queue, const char* label) {
    TORCH_CHECK(queue != nullptr, "rpu_inflight::begin: null queue");
    std::lock_guard<std::mutex> lock(g_mutex);
    TORCH_CHECK(!g_active.load(std::memory_order_relaxed),
                "rpu_inflight::begin: batch '", g_label,
                "' is still in flight; submissions must wait first");
    g_queue = queue;
    g_label = label != nullptr ? label : "";
    ++g_stats.deferred_batches;
    g_active.store(true, std::memory_order_release);
}

void wait_slow() {
    std::vector<std::pair<void (*)(void*), void*>> frees;
    {
        std::lock_guard<std::mutex> lock(g_mutex);
        if (!g_active.load(std::memory_order_relaxed)) return;
        const auto start = std::chrono::steady_clock::now();
        g_queue->finish();
        g_stats.wait_ns += static_cast<uint64_t>(
            std::chrono::duration_cast<std::chrono::nanoseconds>(
                std::chrono::steady_clock::now() - start).count());
        ++g_stats.completed_waits;
        g_queue = nullptr;
        g_label.clear();
        frees.swap(g_deferred_frees);
        g_active.store(false, std::memory_order_release);
    }
    for (const auto& [free_fn, ptr] : frees) free_fn(ptr);
}

void free_or_defer(void (*free_fn)(void*), void* ptr) {
    if (g_active.load(std::memory_order_acquire)) {
        std::lock_guard<std::mutex> lock(g_mutex);
        if (g_active.load(std::memory_order_relaxed)) {
            g_deferred_frees.emplace_back(free_fn, ptr);
            ++g_stats.deferred_frees;
            return;
        }
    }
    free_fn(ptr);
}

bool owns(const ::rhino_lkn::Queue_t* queue) noexcept {
    std::lock_guard<std::mutex> lock(g_mutex);
    return queue != nullptr && g_active.load(std::memory_order_relaxed) &&
           g_queue == queue;
}

bool deferred_completion_requested() noexcept { return t_deferred_requested; }

void set_deferred_completion_requested(bool requested) noexcept {
    t_deferred_requested = requested;
}

Stats stats() noexcept {
    std::lock_guard<std::mutex> lock(g_mutex);
    return g_stats;
}

}  // namespace rpu_inflight
