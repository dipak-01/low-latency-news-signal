#pragma once

#include <cstdint>

namespace news_signal {

struct alignas(64) WireNewsSlot {
    uint64_t seq;
    int64_t feed_timestamp_ns;
    int64_t ingest_timestamp_ns;
    uint32_t event_idx;
    uint32_t headline_len;
    char headline[256];
};

}  // namespace news_signal
