#pragma once
// Opt-in deferred completion for one retained Graph batch.
//
// The launch SDK forbids concurrent submission to one device: a submission must
// complete before the next one starts. A deferred batch is enqueued without
// waiting so the host can prepare the next Graph while the device runs it.
// Every SDK submission path, every host read of device results (RPU->CPU copy,
// zero-copy view) and runtime teardown call rpu_inflight::wait() first, and
// device-memory frees are deferred until the batch completes so a new
// allocation never aliases memory the batch still reads or writes.
//
// Host writes into RPU memory do not wait. Only callers that open a
// deferred_completion scope start a deferred batch, and such a caller must
// write only buffers the in-flight batch does not access until its next
// submission (which waits). Without that scope, Graph execution is unchanged.

#include <atomic>
#include <cstdint>

namespace rhino_lkn {
class Queue_t;
}

namespace rpu_inflight {

extern std::atomic<bool> g_active;

// Record `queue` as the single in-flight batch. Requires no batch in flight.
void begin(::rhino_lkn::Queue_t* queue, const char* label);

void wait_slow();

// Complete the in-flight batch, if any, then release deferred frees.
inline void wait() {
    if (g_active.load(std::memory_order_acquire)) wait_slow();
}

// Run free_fn(ptr) now, or after the in-flight batch completes.
void free_or_defer(void (*free_fn)(void*), void* ptr);

bool owns(const ::rhino_lkn::Queue_t* queue) noexcept;

// Thread-local request consumed by RpuKernelGraph::end() for REPLAY.
bool deferred_completion_requested() noexcept;
void set_deferred_completion_requested(bool requested) noexcept;

struct Stats {
    uint64_t deferred_batches = 0;  // batches enqueued without waiting
    uint64_t completed_waits = 0;   // waits that completed an in-flight batch
    uint64_t deferred_frees = 0;    // frees postponed until completion
    uint64_t wait_ns = 0;           // host time blocked in those waits
};
Stats stats() noexcept;

}  // namespace rpu_inflight
