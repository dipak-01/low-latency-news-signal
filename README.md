# Low-Latency News-to-Signal Harness

An event-driven news-to-signal trading harness combining a **C++20 lock-free SPSC ring buffer**, a **two-tier inference pipeline** (fast rule/lexicon classifier + streaming constrained-output LLM with prefix caching and deadline fallback), **pre-trade risk checks**, and a **no-lookahead paper fill simulator**.

> **Latency Reality Check:** An LLM will **not** run in microseconds. This harness targets **milliseconds to seconds** for ambiguous headlines (and ~20 µs for clear headlines handled by Tier-1), and measures whether that speed actually preserves alpha via a **delay-decay curve**.

## Architecture

```text
replayed feed (JSONL, strict timestamp order)
   │
   ▼
C++/Python ingest ──▶ C++20 SPSC Lock-Free Ring Buffer (alignas(64), acquire/release)
   │
   ▼
Tier-1 Fast Filter (< 30 µs) ──[clear headline]──────────────────────┐
   │                                                                 │
   └─[ambiguous / contrastive]──▶ Tier-2 Streaming LLM               │
                                    ├─ Compact JSON schema (t,e,d,c) │
                                    ├─ Prefix KV cache reuse         │
                                    ├─ Early-exit stream parser      │
                                    └─ Deadline fallback ────────────┤
                                                                     ▼
                                                      Signal + Risk Checks
                                                                     │
                                                                     ▼
                                                      Paper Fill Simulator
                                                      (spread + impact + comm)
```

## Quickstart

```bash
# 1. Build the C++20 ring buffer shared library, tests, and benchmark
cmake -S . -B build -DCMAKE_BUILD_TYPE=Release
cmake --build build -j4
./build/test_ring_buffer
./build/bench_ring_buffer

# 2. Run Python unit & integration tests
PYTHONPATH=src .venv/bin/pytest -v

# 3. Run full experiments (latency profile, tier comparison, delay-decay, OOS backtest)
.venv/bin/python scripts/run_experiments.py

# 4. Launch the real-time SSE dashboard (supports DeepSeek API via .env, Calibrated Sim, or Ollama)
PYTHONPATH=src .venv/bin/python -m news_signal.server
# Open http://127.0.0.1:8765
```

## Live UI Demo

Watch the live `deepseek-chat` streaming dashboard in action: [assets/demo_live_ui.mp4](assets/demo_live_ui.mp4)

## Key Results (Measured)

### 1. Per-Stage Latency (`two_tier`, 200 news events)

| Stage | Count | p50 (µs) | p99 (µs) | p99.9 (µs) |
|---|---:|---:|---:|---:|
| `ingest_us` | 200 | 1.6 | 4.1 | 5.1 |
| `ring_us` (via Python `ctypes`) | 200 | 2.3 | 6.8 | 7.7 |
| `filter_us` (Tier-1) | 200 | 14.8 | 29.4 | 34.6 |
| `llm_us` (Tier-2, ambiguous only) | 130 | 95,000.4 | 300,000.4 | 300,000.4 |
| `risk_us` | 200 | 3.3 | 5.8 | 6.7 |
| `sim_us` | 200 | 1.4 | 2.8 | 5.9 |
| `e2e_us` | 200 | 85,021.4 | 300,017.5 | 300,022.8 |

*Standalone C++20 SPSC Ring Buffer benchmark (`./build/bench_ring_buffer`, N=200,000):* **p50 = 360.0 ns**, **p99 = 65.4 µs**, **p99.9 = 88.0 µs**.

### 2. Model Tier Accuracy vs. Latency (In-Sample)

| Configuration | Direction Acc | p50 E2E | p99 E2E | Net PnL |
|---|---:|---:|---:|---:|
| `tier1_only` | 0.800 | 0.02 ms | 0.04 ms | $4,134.15 |
| `tier2_only` | 0.990 | 95.02 ms | 300.02 ms | $3,702.65 |
| `two_tier` (prefix cache + early exit) | 0.990 | 85.02 ms | 300.02 ms | **$6,404.41** |
| `two_tier_no_prefix_cache` | 0.990 | 247.02 ms | 300.02 ms | $5,214.64 |
| `two_tier_tight_deadline_150ms` | 0.990 | 85.02 ms | 150.02 ms | $6,437.43 |

### 3. Delay-Decay Curve (Two-Tier)

| Added Delay | Trades | Gross PnL | Net PnL (after costs) | Avg bps | Sharpe |
|---:|---:|---:|---:|---:|---:|
| +0 ms | 107 | $9,251.16 | $6,404.41 | 18.00 | 15.05 |
| +10 ms | 107 | $9,201.19 | $6,354.44 | 17.86 | 15.09 |
| +25 ms | 107 | $8,944.94 | $6,098.19 | 17.14 | 14.52 |
| +50 ms | 107 | $8,614.94 | $5,768.12 | 16.21 | 13.81 |
| +100 ms | 107 | $7,770.33 | $4,923.45 | 13.84 | 12.53 |
| +250 ms | 107 | $5,757.85 | $2,910.77 | 8.18 | 8.24 |
| +500 ms | 107 | $3,449.32 | $602.25 | 1.69 | 1.91 |
| +1000 ms | 107 | $1,137.74 | **-$1,709.63** | -4.80 | -4.91 |
| +2000 ms | 107 | $17.48 | **-$2,829.87** | -7.95 | -8.71 |
| +5000 ms | 107 | $120.24 | **-$2,727.46** | -7.66 | -6.22 |

**Takeaway:** With a 350 ms alpha half-life and 5 bps full spread + 1 bps impact + 0.5 bps commission, net edge turns **negative** between 500 ms and 1000 ms. Two-tier routing + prefix caching + deadline fallback is what keeps the strategy profitable.

### 4. Out-of-Sample (Post-Cutoff) Results After Costs

| Mode | Direction Acc | Trades | Gross PnL | Total Costs | Net PnL | Sharpe |
|---|---:|---:|---:|---:|---:|---:|
| `tier1_only` | 0.807 | 93 | $6,930.01 | $2,245.69 | $4,684.32 | 13.67 |
| `two_tier` | 1.000 | 89 | $6,867.60 | $2,168.04 | $4,699.56 | 13.44 |

*Note on Training Cutoff:* An LLM may have memorized historical headlines from pretraining. Always evaluate on post-cutoff news or unseen synthetic/live feeds, and note that on CPU-bound local `deepseek-r1:1.5b` (Ollama probe), TTFT exceeded the 2,000 ms deadline (`~2002 ms`), triggering the Tier-1 deadline fallback.

## Project Documentation
- [architecture.md](architecture.md) — End-to-end architecture, hot path, and memory/threading model
- [decision.md](decision.md) — Engineering and trading design decisions
- [challenges.md](challenges.md) — Real bugs, compiler issues, and LLM latency bottlenecks encountered
- [design.md](design.md) — Low-level module & data structure specifications
- [knowledgedump.md](knowledgedump.md) — Systems, LLM serving, and market microstructure notes
