#include "feed_ingest.hpp"
#include "spsc_ring_buffer.hpp"

#include <chrono>
#include <cstring>

using Ring = news_signal::SpscRingBuffer<news_signal::WireNewsSlot>;

static inline int64_t steady_now_ns() noexcept {
    return std::chrono::duration_cast<std::chrono::nanoseconds>(
               std::chrono::steady_clock::now().time_since_epoch())
        .count();
}

extern "C" {

void* rb_create(size_t capacity_pow2) {
    try {
        return new Ring(capacity_pow2);
    } catch (...) {
        return nullptr;
    }
}

void rb_destroy(void* handle) {
    delete static_cast<Ring*>(handle);
}

int rb_push(void* handle, uint64_t seq, int64_t feed_ts_ns, uint32_t event_idx, const char* headline) {
    if (!handle || !headline) return -1;
    auto* rb = static_cast<Ring*>(handle);
    news_signal::WireNewsSlot slot{};
    slot.seq = seq;
    slot.feed_timestamp_ns = feed_ts_ns;
    slot.ingest_timestamp_ns = steady_now_ns();
    slot.event_idx = event_idx;
    const size_t len = std::strlen(headline);
    const size_t copy_len = len < sizeof(slot.headline) - 1 ? len : sizeof(slot.headline) - 1;
    std::memcpy(slot.headline, headline, copy_len);
    slot.headline[copy_len] = '\0';
    slot.headline_len = static_cast<uint32_t>(copy_len);
    return rb->try_push(slot) ? 1 : 0;
}

int rb_pop(
    void* handle,
    uint64_t* out_seq,
    int64_t* out_feed_ts_ns,
    int64_t* out_ingest_ts_ns,
    int64_t* out_pop_ts_ns,
    uint32_t* out_event_idx,
    char* out_headline,
    size_t out_headline_cap
) {
    if (!handle) return -1;
    auto* rb = static_cast<Ring*>(handle);
    news_signal::WireNewsSlot slot{};
    if (!rb->try_pop(slot)) return 0;
    const int64_t pop_ns = steady_now_ns();
    if (out_seq) *out_seq = slot.seq;
    if (out_feed_ts_ns) *out_feed_ts_ns = slot.feed_timestamp_ns;
    if (out_ingest_ts_ns) *out_ingest_ts_ns = slot.ingest_timestamp_ns;
    if (out_pop_ts_ns) *out_pop_ts_ns = pop_ns;
    if (out_event_idx) *out_event_idx = slot.event_idx;
    if (out_headline && out_headline_cap > 0) {
        const size_t n = slot.headline_len < out_headline_cap - 1 ? slot.headline_len : out_headline_cap - 1;
        std::memcpy(out_headline, slot.headline, n);
        out_headline[n] = '\0';
    }
    return 1;
}

}  // extern "C"
