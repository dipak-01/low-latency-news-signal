#include "feed_ingest.hpp"
#include "spsc_ring_buffer.hpp"

#include <cassert>
#include <cstdint>
#include <iostream>
#include <thread>

int main() {
    news_signal::SpscRingBuffer<uint64_t> rb(1024);

    // Basic push/pop & full/empty checks
    for (uint64_t i = 0; i < 1023; ++i) {
        assert(rb.try_push(i));
    }
    assert(!rb.try_push(9999));  // Capacity - 1 usable slots

    for (uint64_t i = 0; i < 1023; ++i) {
        uint64_t val = 0;
        assert(rb.try_pop(val));
        assert(val == i);
    }
    uint64_t dummy = 0;
    assert(!rb.try_pop(dummy));

    // Concurrent SPSC stress test (500k items)
    constexpr uint64_t N = 500'000;
    news_signal::SpscRingBuffer<uint64_t> spsc(4096);

    std::thread producer([&]() {
        for (uint64_t i = 1; i <= N; ++i) {
            while (!spsc.try_push(i)) {
            }
        }
    });

    std::thread consumer([&]() {
        uint64_t expected = 1;
        uint64_t val = 0;
        while (expected <= N) {
            if (spsc.try_pop(val)) {
                assert(val == expected);
                ++expected;
            }
        }
    });

    producer.join();
    consumer.join();
    std::cout << "test_ring_buffer PASSED (" << N << " concurrent SPSC items)\n";
    return 0;
}
