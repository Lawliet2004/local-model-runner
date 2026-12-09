# Lock-Free SPSC Ring Buffer — Production-Grade C++20 Implementation

## Design Rationale

| Concern | Solution |
|---|---|
| **False sharing** | `alignas(64)` on producer and consumer state; padding between them |
| **Power-of-two capacity** | `static_assert` + bitmask masking for O(1) modular indexing |
| **Memory ordering** | `acquire`/`release` pairs — the minimal correct ordering for SPSC |
| **Cache-line efficiency** | Each atomic variable lives on its own 64-byte cache line |
| **No lock contention** | Producer and consumer never share a mutex; only atomics |

## Complete Source File

```cpp
// spsc_queue.hpp
// Lock-free Single-Producer Single-Consumer ring buffer.
//
// Usage:
//   SpscQueue<int, 1024> q;
//   // Producer thread:  q.try_push(value);
//   // Consumer thread:  q.try_pop(out);
//
// Requirements: C++20, -std=c++20 -O2

#pragma once

#include <atomic>
#include <cstddef>
#include <memory>
#include <new>
#include <type_traits>
#include <utility>
#include <cassert>
#include <iostream>
#include <thread>
#include <stop_token>
#include <chrono>
#include <vector>

// ============================================================================
// SpscQueue — Lock-free SPSC ring buffer
// ============================================================================
//
// Memory-ordering model:
//
//   Producer                          Consumer
//   ───────                          ─────────
//   store data[i]                    (data already visible)
//   store head.release()  ──────►    load head.acquire()
//                                    load tail.load(relaxed)
//                                    read data[tail]
//                                    store tail.store(relaxed)
//                                    (tail update is relaxed because
//                                     only consumer writes tail)
//
//   The release-store on head guarantees that all prior stores
//   (data[i]) are visible to the consumer's acquire-load on head.
//
//   Symmetrically, the consumer's release-store on tail guarantees
//   visibility of its reads back to the producer's acquire-load on tail.
//
//   This is the canonical SPSC lock-free pattern (see e.g.
//   M. M. Michael & M. P. Scott, "Simple, Fast, and Practical
//   Non-Blocking Queues", 2006).
//
// Invariants:
//   - head - tail <= Capacity  (never full)
//   - head - tail >= 0         (never empty, or exactly empty)
//   - Only producer writes head; only consumer writes tail.
//   - Capacity must be a power of two.
// ============================================================================

template <typename T, std::size_t Capacity>
class SpscQueue {
    // ──────────────────────────────────────────────────────────────────────
    // Compile-time checks
    // ──────────────────────────────────────────────────────────────────────
    static_assert(Capacity > 0, "Capacity must be positive.");
    static_assert((Capacity & (Capacity - 1)) == 0,
                  "Capacity must be a power of two.");
    static_assert(std::is_nothrow_destructible_v<T>,
                  "T must be nothrow-destructible for lock-free safety.");

    // ──────────────────────────────────────────────────────────────────────
    // Type aliases
    // ──────────────────────────────────────────────────────────────────────
    using storage_type = std::aligned_storage_t<sizeof(T), alignof(T)>;

    // ──────────────────────────────────────────────────────────────────────
    // Layout
    //
    //   [  producer cache line (64 bytes)  ]
    //   [  consumer cache line (64 bytes)  ]
    //   [  data array (Capacity slots)     ]
    //
    // Each atomic counter gets its own cache line to prevent false sharing.
    // ──────────────────────────────────────────────────────────────────────

    struct alignas(64) ProducerState {
        std::atomic<std::size_t> head;   // Written by producer only
        std::size_t              pad[8]; // Pad to 64 bytes (8 × 8 bytes)
    };

    struct alignas(64) ConsumerState {
        std::atomic<std::size_t> tail;   // Written by consumer only
        std::size_t              pad[8]; // Pad to 64 bytes
    };

    ProducerState producer_state_;
    ConsumerState consumer_state_;

    // Data storage — one slot per capacity position.
    // We use a unique_ptr to heap-allocate so the object is properly
    // aligned and the allocation is contiguous.
    std::unique_ptr<storage_type[]> data_;

    // Bitmask for O(1) modular indexing (power-of-two capacity).
    static constexpr std::size_t mask = Capacity - 1;

    // ──────────────────────────────────────────────────────────────────────
    // Construction / Destruction
    // ──────────────────────────────────────────────────────────────────────
    SpscQueue()
        : data_(std::make_unique<storage_type[]>())
    {
        producer_state_.head.store(0, std::memory_order_relaxed);
        consumer_state_.tail