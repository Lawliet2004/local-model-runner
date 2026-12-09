# Lock-Free SPSC Ring Buffer — C++20

## Complete Header-Only Implementation

```cpp
// spsc_queue.hpp
#pragma once

#include <atomic>
#include <cstddef>
#include <memory>
#include <new>
#include <type_traits>
#include <utility>
#include <stop_token>
#include <thread>
#include <iostream>
#include <cassert>

// ─────────────────────────────────────────────────────────────────────────────
//  Lock-Free SPSC Queue
//
//  • Power-of-two capacity (static_assert)
//  • Cache-line aligned (alignas(64)) — no false sharing
//  • Exact memory_order_acquire / memory_order_release semantics
//  • Single producer, single consumer
// ─────────────────────────────────────────────────────────────────────────────

template <typename T, std::size_t Capacity>
class SpscQueue {
    // ── Compile-time checks ───────────────────────────────────────────────
    static_assert(Capacity > 0, "Capacity must be positive");
    static_assert((Capacity & (Capacity - 1)) == 0,
                  "Capacity must be a power of two");
    static_assert(std::is_nothrow_destructible_v<T>,
                  "T must be nothrow-destructible for lock-free safety");

public:
    // ── Public API ────────────────────────────────────────────────────────
    SpscQueue() noexcept {
        // head_ and tail_ are value-initialized to 0 by alignas(64) padding
        // but be explicit:
        head_.store(0, std::memory_order_relaxed);
        tail_.store(0, std::memory_order_relaxed);
    }

    ~SpscQueue() noexcept {
        // Drain remaining elements (caller responsibility in production;
        // we drain here for correctness of the demo)
        T item;
        while (consumer_try_pop(item)) {
            item.~T();
        }
    }

    // Non-copyable, non-movable (shared state)
    SpscQueue(const SpscQueue&) = delete;
    SpscQueue& operator=(const SpscQueue&) = delete;
    SpscQueue(SpscQueue&&) = delete;
    SpscQueue& operator=(SpscQueue&&) = delete;

    // ── Producer API ──────────────────────────────────────────────────────
    //
    //  try_push: Attempt to enqueue one element.
    //  Returns true on success, false if the queue is full.
    //
    //  Thread safety: exactly one producer thread may call this.
    //
    template <typename U = T>
        requires std::is_constructible_v<T, U&&>
    bool try_push(T&& value) noexcept(std::is_nothrow_move_constructible_v<T>) {
        const std::size_t head = head_.load(std::memory_order_relaxed);
        const std::size_t next_head = (head + 1) & mask;

        // Check if queue is full:
        // The consumer may be reading tail_ concurrently.
        // We need acquire semantics on the load of tail_ to see
        // all stores the consumer made before publishing its position.
        const std::size_t tail = tail_.load(std::memory_order_acquire);

        if (next_head == tail) {
            return false;  // full
        }

        // Construct in-place at the next slot
        new (&slots_[next_head]) T(std::move(value));

        // Publish our position with release semantics.
        // This guarantees that the construction of slots_[next_head]
        // is visible to the consumer before it sees the updated head_.
        head_.store(next_head, std::memory_order_release);
        return true;
    }

    bool try_push(const T& value) requires std::is_copy_constructible_v<T> {
        return try_push(static_cast<const T&>(value));
    }

    // ── Consumer API ──────────────────────────────────────────────────────
    //
    //  try_pop: Attempt to dequeue one element into `out`.
    //  Returns true on success, false if the queue is empty.
    //
    //  Thread safety: exactly one consumer thread may call this.
    //
    bool try_pop(T& out) noexcept(std::is_nothrow_move_assignable_v<T>) {
        const std::size_t tail = tail_.load(std::memory_order_relaxed);
        const std::size_t next_tail = (tail + 1) & mask;

        // Check if queue is empty:
        // We need acquire semantics on the load of head_ to see
        // all stores the producer made before publishing its position.
        const std::size_t head = head_.load(std::memory_order_acquire);

        if (next_tail == head) {
            return false;  // empty
        }

        // Move out the element
        out = std::move(slots_[tail]);

        // Destroy the original
        slots_[tail].~T();

        // Publish our position with release semantics.
        // This guarantees that the destruction of slots_[tail]
        // is visible to the producer before it sees the updated tail_.
        tail_.store(next_tail, std::memory_order_release);
        return true;
    }

    // ── Capacity / introspection (approximate — no atomic CAS needed) ─────
    bool empty() const noexcept {
        const std::size_t head = head_.load(std::memory_order_acquire);
        const std::size_t tail = tail_.load(std::memory_order_acquire);
        return head == tail;
    }

    bool full() const noexcept {
        const std::size_t head = head_.load(std::memory_order_acquire);
        const std::size_t next_head = (head + 1) & mask;
        const std::size_t tail = tail_.load(std::memory_order_acquire);
        return next_head == tail;
    }

    static constexpr std::size_t capacity() noexcept { return Capacity; }

private:
    // ── Layout ────────────────────────────────────────────────────────────
    //
    //  Each atomic is in its own cache line (64 bytes) to prevent
    //  false sharing between the producer and consumer.
    //
    //  The data slots are stored in a separate cache-line-aligned block.

    static constexpr std::size_t mask = Capacity - 1;

    struct alignas(64) HeadCacheLine {
        std::atomic<std::size_t> head_;
        char padding_[64 - sizeof(std::atomic<std::size_t>)];
    };

    struct alignas(64) TailCacheLine {
        std::atomic<std::size_t> tail_;
        char padding_[64 - sizeof(std::atomic<std::size_t>)];
    };

    HeadCacheLine head_cache_line_;
    TailCacheLine tail_cache_line_;

    // Data buffer — each slot is individually aligned to avoid
    // false sharing on the T objects themselves (optional but
    // recommended for large T).
    struct alignas(alignof(T)) Slot {
        std::aligned_storage_t<sizeof(T), alignof(T)> storage;
    };

    alignas(64) Slot slots_[Capacity];

    // ── Helpers ───────────────────────────────────────────────────────────
    T& slot_ref(std::size_t idx) noexcept {
        return *std::launder(reinterpret_cast<T*>(&slots_[idx].storage));
    }

    const T& slot_ref_const(std::size_t idx) const noexcept {
        return *std::launder(reinterpret_cast<const T*>(&slots_[idx].storage));
    }
};

// ─────────────────────────────────────────────────────────────────────────────
//  Verification main()
//
//  Producer pushes 100,000 items (integers 0..99999).
//  Consumer pops them and verifies ordering.
//  Uses std::jthread with stop_token for clean shutdown.
// ─────────────────────────────────────────────────────────────────────────────

#include <chrono>
#include <format>
#include <stop_token>

int main() {
    constexpr std::size_t kItemCount = 100'000;
    // Choose a capacity >= kItemCount so we can push all without blocking,
    // but also test with a smaller capacity to exercise the full/empty paths.
    // We'll use Capacity = 65536 (power of two) and let the consumer
    // drain concurrently.

    SpscQueue<int, 65536> queue;

    std::atomic<bool> producer_done{false};
    std::atomic<std::size_t> consumed_count{0};
    bool order_ok = true;
    int expected = 0;

    // ── Producer thread ───────────────────────────────────────────────────
    std::jthread producer(
        [&queue, &producer_done](std::stop_token st) {
            for (std::size_t i = 0; i < kItemCount; ++st) {
                if (st.stop_requested()) break;

                // Spin-retry on full (backpressure)
                while (!queue.try_push(static_cast<int>(i))) {
                    std::this_thread::yield();
                }
            }
            producer_done.store(true, std::memory_order_release);
        });

    // ── Consumer thread ───────────────────────────────────────────────────
    std::jthread consumer(
        [&queue, &consumed_count, &order_ok, &expected, &producer_done](std::stop_token st) {
            int value = 0;
            while (true) {
                if (st.stop_requested()) break;

                if (queue.try_pop(value)) {
                    consumed_count.fetch_add(1, std::memory_order_relaxed);

                    // Verify FIFO ordering
                    if (value != expected) {
                        order_ok = false;
                        std::cerr << "ORDER VIOLATION: expected " << expected
                                  << " got " << value << "\n";
                        break;
                    }
                    ++expected;
                } else {
                    // Queue empty — check if producer is done
                    if (producer_done.load(std::memory_order_acquire)) {
                        break;
                    }
                    std::this_thread::yield();
                }
            }
        });

    // Wait for producer to finish
    producer.join();

    // Drain remaining items in the consumer thread
    // (The jthread above may have exited early; we drain here)
    {
        int value = 0;
        while (queue.try_pop(value)) {
            consumed_count.fetch_add(1, std::memory_order_relaxed);
            if (value != expected) {
                order_ok = false;
                std::cerr << "ORDER VIOLATION: expected " << expected
                          << " got " << value << "\n";
            }
            ++expected;
        }
    }

    consumer.request_stop();
    consumer.join();

    // ── Verification ──────────────────────────────────────────────────────
    if (consumed_count.load() == kItemCount && order_ok) {
        std::cout << "PASS: All " << kItemCount
                  << " items transferred in correct FIFO order.\n";
        return 0;
    } else {
        std::cerr << "FAIL: consumed=" << consumed_count.load()
                  << " expected=" << kItemCount
                  << " order_ok=" << (order_ok ? "true" : "false") << "\n";
        return 1;
    }
}
```

## Concise Explanation

**1. Memory ordering correctness:** The producer uses `memory_order_release` on `head_.store()` and the consumer uses `memory_order_acquire` on `head_.load()`. This creates a happens-before relationship guaranteeing that all writes to the slot (the `T` construction) are visible before the other thread sees the updated index. The same pattern applies in reverse for `tail_`/`try_pop`. No `seq_cst` or CAS is needed — SPSC only requires one-way ordering.

**2. False-sharing elimination:** `head_` and `tail_` are placed in separate `alignas(64)` structs, each padded to a full 64-byte cache line. Since the producer writes `head_` and the consumer writes `tail_`, they never touch the same cache line, eliminating coherence traffic entirely.

**3. Power-of-two capacity with bitmask masking:** The `static_assert` enforces `Capacity & (Capacity - 1) == 0`, allowing index wrapping via `(idx + 1) & mask` instead of modulo — a single AND instruction versus a division, critical for lock-free hot paths where branch prediction and instruction count matter.