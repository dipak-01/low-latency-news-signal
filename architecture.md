# System Architecture

## 1. High-Level Data Flow

```text
+-------------------+     +-----------------------+     +------------------------+
| Replayed Feed     | --> | C++/Python Ingest     | --> | C++20 SPSC Ring Buffer |
| (JSONL, strict ts)|     | (steady_clock_ns)     |     | (lock-free, 64B align) |
+-------------------+     +-----------------------+     +------------------------+
                                                                    |
                                                                    v
+-------------------+     +-----------------------+     +------------------------+
| Paper Fill Sim    | <-- | Risk Manager          | <-- | Tier-1 Fast Classifier |
| (L1 book, costs)  |     | (limits, cooldown)    |     | (< 30 us, ambiguity)   |
+-------------------+     +-----------------------+     +------------------------+
                                    ^                               |
                                    |                    [if needs_llm == True]
                                    |                               v
                                    |                   +------------------------+
                                    +------------------ | Tier-2 Streaming LLM   |
                                      (or fallback)     | (schema, KV cache,     |
                                                        |  early-exit, deadline) |
                                                        +------------------------+
```

## 2. Separation of Hot Path vs. Slow Path

1. **Hot Path (Microseconds):**
   - `MarketTick` updates go directly to `PaperFillSimulator.on_tick()` to keep the L1 quote book (`bid`, `ask`, `mid`) current and trigger any pending orders whose `ready_time_ns <= tick.timestamp_ns`.
   - `NewsEvent` items are pushed into the C++20 `SpscRingBuffer<WireNewsSlot>` (`libring_buffer_c.so` via `ctypes`), popped on the consumer side, and scored by `FastHeadlineClassifier`.
   - Clear headlines (e.g., unambiguous earnings beats/misses, guidance raises/cuts) bypass the LLM entirely (~15 µs filter latency).

2. **Slow Path (Milliseconds to Seconds):**
   - Ambiguous or contrastive headlines (`but`, `yet`, `though`, `despite`, low confidence, or unknown ticker) are escalated to `StreamingLLMExtractor`.
   - The LLM uses a fixed `SYSTEM_PREFIX` for KV-cache reuse, a compact 4-field JSON schema (`t`, `e`, `d`, `c`), an incremental regex parser that closes the stream as soon as all 4 fields arrive (**early exit**), and a hard **deadline** (`deadline_ms`) that falls back to Tier-1 or skips the trade.

## 3. Clock Domains & No-Lookahead Invariant

Two distinct clocks exist in the harness:
- **Simulated Market Clock (`timestamp_ns`):** Strictly non-decreasing timestamps from the replayed feed. Orders are never filled before `event.timestamp_ns + measured_processing_latency_ns + extra_delay_ns`.
- **Monotonic Wall Clock (`steady_clock` / `perf_counter_ns`):** Measures real per-stage execution durations (`ingest_us`, `ring_us`, `filter_us`, `risk_us`, `sim_us`).

Mixing these two clocks caused a subtle bug during development (negative `risk_us` when `llm_done_ns` was a simulated future timestamp), which was resolved by bracketing each stage with its own monotonic start/end delta.
