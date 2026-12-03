# Low-Level Component Design

## 1. C++20 SPSC Ring Buffer (`cpp/include/spsc_ring_buffer.hpp`)
- **Capacity:** Power of two (`capacity_pow2`), index wrapping via bitwise `& (capacity - 1)`.
- **Cache-Line Isolation:** `tail_` and `cached_head_` live on one 64-byte cache line; `head_` and `cached_tail_` live on a separate 64-byte cache line (`alignas(64)`).
- **Memory Ordering:**
  - `try_push`: reads `tail_` (`relaxed`), checks `cached_head_`, refreshes `head_` (`acquire`) only when seemingly full, writes slot, publishes `tail_` (`release`).
  - `try_pop`: reads `head_` (`relaxed`), checks `cached_tail_`, refreshes `tail_` (`acquire`) only when seemingly empty, reads slot, publishes `head_` (`release`).
- **Wire Slot (`WireNewsSlot`):** 64-byte aligned struct containing `seq`, `feed_timestamp_ns`, `ingest_timestamp_ns`, `event_idx`, `headline_len`, and fixed `char headline[256]` (zero heap allocations on the hot path).

## 2. Tier-1 Fast Classifier (`src/news_signal/classifier.py`)
- Regex ticker extraction + keyword event-type matching + lexicon sentiment scoring (`_POS_WORDS`, `_NEG_WORDS`).
- Contrastive conjunction detector (`but`, `yet`, `though`, `despite`, `however`, `not`, `walks back`, `sources say`, `debate`, `whether`) caps confidence at `0.52` and sets `needs_llm = True`.

## 3. Tier-2 Streaming LLM (`src/news_signal/llm_extractor.py`)
- **Schema:** `{"t": string, "e": enum, "d": -1|0|1, "c": number}`.
- **Early Exit:** `IncrementalJsonExtractor.feed(chunk)` runs compiled regexes per field; as soon as all 4 fields are captured, the stream closes without waiting for trailing tokens.
- **Prefix Cache:** `SYSTEM_PREFIX` is hashed (`sha256[:16]`) and kept immutable; Ollama uses `keep_alive="10m"`.
- **Deadline Fallback:** Any stream exceeding `deadline_ms` aborts and returns either `InferenceTier.DEADLINE_FALLBACK` (using Tier-1's prediction) or `InferenceTier.SKIPPED`.

## 4. Paper Fill Simulator (`src/news_signal/simulator.py`)
- Min-heap (`heapq`) of `_PendingOrder` keyed by `(ready_time_ns, seq)`.
- On each `MarketTick`: updates `quotes[ticker]`, pops all orders with `ready_time_ns <= tick.timestamp_ns`.
- Costs: half-spread (`ask - mid` or `mid - bid`) + linear impact (`impact_bps_per_100_shares * qty / 100`) + commission (`commission_bps`).
- Automatically schedules a horizon exit order at `exec_time_ns + holding_horizon_ns`.
