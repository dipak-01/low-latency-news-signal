#pragma once

#include <atomic>
#include <cstddef>
#include <cstdint>
#include <stdexcept>
#include <vector>

namespace news_signal {

inline constexpr std::size_t kCacheLineSize = 64;

/**
 * Fixed-capacity, wait-free Single-Producer Single-Consumer (SPSC) ring buffer.
 * - Power-of-two capacity for bitwise-AND index masking.
 * - Producer tail and consumer head sit on separate 64-byte cache lines to avoid
 *   false sharing across cores.
 * - Uses acquire/release memory ordering (no seq_cst fences on hot path).
 */
template <typename T>
class SpscRingBuffer {
public:
    explicit SpscRingBuffer(std::size_t capacity_pow2)
        : mask_(capacity_pow2 - 1), buffer_(capacity_pow2) {
        // Capacity must be a power of 2 >= 2.
        if (capacity_pow2 < 2 || (capacity_pow2 & mask_) != 0) {
            throw std::invalid_argument("capacity must be a power of 2 >= 2");
        }
    }

    bool try_push(const T& item) noexcept {
        const std::size_t tail = tail_.load(std::memory_order_relaxed);
        const std::size_t next_tail = (tail + 1) & mask_;
        if (next_tail == cached_head_) {
            cached_head_ = head_.load(std::memory_order_acquire);
            if (next_tail == cached_head_) {
                return false;  // Full
            }
        }
        buffer_[tail] = item;
        tail_.store(next_tail, std::memory_order_release);
        return true;
    }

    bool try_pop(T& out) noexcept {
        const std::size_t head = head_.load(std::memory_order_relaxed);
        if (head == cached_tail_) {
            cached_tail_ = tail_.load(std::memory_order_acquire);
            if (head == cached_tail_) {
                return false;  // Empty
            }
        }
        out = buffer_[head];
        head_.store((head + 1) & mask_, std::memory_order_release);
        return true;
    }

    std::size_t capacity() const noexcept { return mask_ + 1; }

private:
    const std::size_t mask_;
    std::vector<T> buffer_;

    alignas(kCacheLineSize) std::atomic<std::size_t> tail_{0};
    std::size_t cached_head_{0};  // Producer-private cache of consumer head

    alignas(kCacheLineSize) std::atomic<std::size_t> head_{0};
    std::size_t cached_tail_{0};  // Consumer-private cache of producer tail
};

}  // namespace news_signal
