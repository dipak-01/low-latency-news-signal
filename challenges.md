# Challenges & Debugging Log

## 1. GCC 16 Strict Header & Interference-Size Warnings
- **Symptom:** Initial C++20 build failed with `error: 'invalid_argument' is not a member of 'std'` and warned on `std::hardware_destructive_interference_size` (`-Winterference-size`).
- **Fix:** Added `#include <stdexcept>` explicitly in `spsc_ring_buffer.hpp` and pinned `kCacheLineSize = 64` so ABI alignment is deterministic across compiler versions and `-mtune` flags.

## 2. Negative `risk_us` Latency from Clock-Domain Mixing
- **Symptom:** First experiment run reported `risk_us p50 = -84,973.6 us`!
- **Root Cause:** In `calibrated_sim` mode (`sim_sleep=False`), `ts.llm_done_ns` was computed as `t_start + sim_elapsed_ns` (ahead of wall clock), while `ts.risk_done_ns` used `now_ns()`. Subtracting `llm_done_ns` from `risk_done_ns` produced a negative delta.
- **Fix:** Bracketed `self.risk.evaluate(...)` with dedicated `t_risk_start = now_ns()` and `ts.risk_done_ns = now_ns()`, recording the true wall-clock duration (`risk_us p50 = 3.3 us`).

## 3. Reasoning LLM (`deepseek-r1:1.5b`) Latency on CPU
- **Symptom:** Live Ollama probe hit the 2,000 ms (and even 8,000 ms) deadline on all samples (`ttft ~ 2002 ms`).
- **Root Cause:** `deepseek-r1:1.5b` emits internal `<think>` reasoning tokens before JSON output and runs on CPU without GPU acceleration. Even with JSON schema constraints, TTFT + thinking exceeds sub-second trading budgets.
- **Takeaway:** In production, Tier-2 requires either a non-reasoning small instruct model on GPU (e.g., 1B–3B quantized FP8/AWQ on vLLM/TensorRT-LLM) or a strict deadline fallback to Tier-1 so tail spikes never stall the trading loop.

## 4. Training-Cutoff & Lookahead Contamination
- **Symptom:** Evaluating an LLM on historical public headlines (e.g., 2023–2025 earnings) risks measuring *memorization* rather than *extraction*.
- **Mitigation:** Separated `in_sample` and `out_of_sample` (post-cutoff) splits with unseen phrasing templates, and enforced strict `ready_time_ns = event.timestamp_ns + measured_latency_ns` in the simulator so no order can ever fill on a tick prior to signal completion.
