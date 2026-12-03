# Knowledge Dump: Low-Latency AI + Trading Systems

## 1. Why Lock-Free SPSC Matters (and Where It Stops Mattering)
- A wait-free SPSC ring buffer eliminates kernel mutexes (`futex`), condition variables, and heap allocations between the feed-ingest thread and the strategy thread.
- In pure C++, our `SpscRingBuffer<WireNewsSlot>` achieves **360 ns p50** (and 65.4 µs p99 under OS scheduler jitter).
- Once Python `ctypes` is in the loop, crossing FFI + GIL + object allocation costs ~2.3 µs—still 40,000x faster than a 95 ms LLM call, meaning **LLM inference dominates the critical path** for ambiguous headlines, while the fast path stays ~20 µs end-to-end.

## 2. LLM Latency Anatomy in Trading
- **Prefill (TTFT):** Scales with prompt length. Keeping a fixed `SYSTEM_PREFIX` enables **KV-cache prefix reuse**, cutting simulated prefill from 180 ms to 18 ms (and improving net PnL by +$1,189 in our ablation).
- **Decode:** Autoregressive token generation (~6–30 ms/token). Using single-letter JSON keys (`t`, `e`, `d`, `c`) and **early-exit streaming** saves 5–15 tokens per call.
- **Tail Latency & Deadlines:** P99/P99.9 spikes (GC, batching, network, `<think>` loops) will blow up alpha if unbounded. A hard `deadline_ms` + Tier-1 fallback bounds worst-case latency.

## 3. The Delay-Decay Curve
- News alpha is **perishable**: informed participants and market makers reprice the L1 book within tens to hundreds of milliseconds.
- With a 350 ms half-life and ~7 bps round-trip transaction costs (5 bps spread + impact + commission), our delay-decay curve shows:
  - `+0 ms` → +18.00 bps/trade
  - `+250 ms` → +8.18 bps/trade
  - `+500 ms` → +1.69 bps/trade
  - `+1000 ms` → -4.80 bps/trade (edge completely gone; paying spread for nothing)
- **Conclusion:** Sub-100 ms two-tier inference is worth real money; multi-second LLM inference is negative-EV unless trading slower, lower-frequency catalysts.
