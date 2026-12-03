#include "feed_ingest.hpp"
#include "spsc_ring_buffer.hpp"

#include <algorithm>
#include <chrono>
#include <cstdint>
#include <iomanip>
#include <iostream>
#include <thread>
#include <vector>

static inline int64_t steady_now_ns() noexcept {
    return std::chrono::duration_cast<std::chrono::nanoseconds>(
               std::chrono::steady_clock::now().time_since_epoch())
        .count();
}

int main() {
    constexpr std::size_t N = 200'000;
    news_signal::SpscRingBuffer<news_signal::WireNewsSlot> rb(4096);
    std::vector<double> latencies_ns;
    latencies_ns.reserve(N);

    std::thread producer([&]() {
        for (std::size_t i = 0; i < N; ++i) {
            news_signal::WireNewsSlot slot{};
            slot.seq = i;
            slot.ingest_timestamp_ns = steady_now_ns();
            while (!rb.try_push(slot)) {
            }
        }
    });

    std::thread consumer([&]() {
        news_signal::WireNewsSlot slot{};
        std::size_t count = 0;
        while (count < N) {
            if (rb.try_pop(slot)) {
                const int64_t pop_ns = steady_now_ns();
                latencies_ns.push_back(static_cast<double>(pop_ns - slot.ingest_timestamp_ns));
                ++count;
            }
        }
    });

    producer.join();
    consumer.join();

    std::sort(latencies_ns.begin(), latencies_ns.end());
    auto pct = [&](double p) -> double {
        const std::size_t idx = static_cast<std::size_t>((p / 100.0) * (latencies_ns.size() - 1));
        return latencies_ns[idx];
    };

    std::cout << std::fixed << std::setprecision(1)
              << "C++ SPSC Ring Buffer Benchmark (N=" << N << "):\n"
              << "  p50   = " << pct(50.0) << " ns (" << pct(50.0) / 1000.0 << " us)\n"
              << "  p99   = " << pct(99.0) << " ns (" << pct(99.0) / 1000.0 << " us)\n"
              << "  p99.9 = " << pct(99.9) << " ns (" << pct(99.9) / 1000.0 << " us)\n";
    return 0;
}
