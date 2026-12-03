# Engineering & Trading Decisions Log

## Decision 1: C++20 SPSC Ring Buffer with C ABI + `ctypes`
- **Context:** Python `queue.Queue` uses a mutex and condition variable, adding lock contention and GC/GIL overhead.
- **Choice:** Implement a wait-free Single-Producer Single-Consumer (`SpscRingBuffer`) in C++20 with `alignas(64)` cache-line padding, `std::atomic` acquire/release ordering, and producer/consumer-private cached indices, exposed via a minimal `extern "C"` ABI (`libring_buffer_c.so`) and `ctypes`.
- **Trade-off:** Crossing the Python `ctypes` boundary still costs ~2.3 µs (vs. 360 ns in pure C++), which is negligible compared to LLM latency (tens of ms) while keeping the orchestration and backtest cleanly in Python.

## Decision 2: Two-Tier Inference Routing
- **Context:** Running an LLM on every headline (`tier2_only`) achieves 99% direction accuracy but pays ~95 ms p50 latency on *every* event, eroding alpha on obvious headlines (`$3,702` net PnL vs. `$6,404` for `two_tier`).
- **Choice:** Route clear headlines through `FastHeadlineClassifier` (~15 µs) and escalate only contrastive/low-confidence headlines to the LLM.
- **Result:** Achieves the same 99% accuracy as `tier2_only` while capturing full low-latency alpha on clear events.

## Decision 3: Compact Schema (`t`, `e`, `d`, `c`) + Early-Exit Streaming
- **Context:** Verbose JSON keys (`"ticker"`, `"event_type"`, `"direction"`, `"confidence"`) and trailing prose/closing braces waste decode tokens.
- **Choice:** Force compact single-letter keys and run `IncrementalJsonExtractor` on each streamed chunk, aborting the HTTP stream the moment all 4 fields match.

## Decision 4: Dual LLM Backend (`calibrated_sim` + Live `ollama`)
- **Context:** Local CPU inference with `deepseek-r1:1.5b` takes >2,000 ms due to `<think>` reasoning tokens and CPU memory bandwidth, making 100-event sweeps slow and non-deterministic.
- **Choice:** Support both a live Ollama streaming backend and a deterministic `calibrated_sim` backend (modeling cold 180 ms vs. warm 18 ms prefix-cached prefill + 6 ms/token decode + 5% tail spikes). This makes ablations reproducible in <1 s while still validating real HTTP streaming against Ollama.

## Decision 5: Fixed-Horizon Exit in `PaperFillSimulator`
- **Context:** Evaluating news alpha requires isolating the signal's directional edge over a consistent post-event window.
- **Choice:** Flatten each entry after a fixed `holding_horizon_ns` (1.5 s) at the opposite side of the L1 book, paying spread, linear market impact, and commission on both legs.
