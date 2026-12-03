"""End-to-end news-to-signal pipeline harness."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Iterable, Literal

from .classifier import FastHeadlineClassifier
from .feed import FeedItem
from .llm_extractor import LLMConfig, StreamingLLMExtractor
from .ring_buffer import LockFreeRingBuffer
from .risk import RiskConfig, RiskManager
from .simulator import PaperFillSimulator, SimConfig
from .timing import LatencyTracker, now_ns
from .types import ExtractedEvent, InferenceTier, MarketTick, NewsEvent, StageTimestamps


@dataclass(slots=True)
class PipelineConfig:
    mode: Literal["tier1_only", "tier2_only", "two_tier"] = "two_tier"
    escalation_threshold: float = 0.75
    extra_delay_ms: float = 0.0
    llm: LLMConfig | None = None
    risk: RiskConfig | None = None
    sim: SimConfig | None = None


@dataclass(slots=True)
class PipelineResult:
    sim_metrics: dict[str, float | int]
    latency_summary: dict[str, dict[str, float | int]]
    accuracy: dict[str, float | int]
    tier_counts: dict[str, int]
    prefix_cache_hits: int
    early_exits: int
    deadline_misses: int


class NewsToSignalPipeline:
    """Runs `feed -> ring buffer -> fast filter -> LLM/fallback -> risk -> simulator`."""

    def __init__(self, config: PipelineConfig | None = None) -> None:
        self.config = config or PipelineConfig()
        self.ring = LockFreeRingBuffer(capacity_pow2=4096)
        self.classifier = FastHeadlineClassifier(escalation_threshold=self.config.escalation_threshold)
        self.llm = StreamingLLMExtractor(self.config.llm or LLMConfig())
        self.risk = RiskManager(self.config.risk or RiskConfig())
        self.sim = PaperFillSimulator(self.config.sim or SimConfig())
        self.tracker = LatencyTracker()

    def run(self, feed: Iterable[FeedItem]) -> PipelineResult:
        seq = 0
        correct_dir = 0
        correct_ticker = 0
        total_eval = 0
        tier_counts: dict[str, int] = {t.value: 0 for t in InferenceTier}
        prefix_cache_hits = 0
        early_exits = 0
        deadline_misses = 0
        last_ts_ns = 0

        for item in feed:
            last_ts_ns = max(last_ts_ns, item.timestamp_ns)
            if isinstance(item, MarketTick):
                self.sim.on_tick(item)
                continue

            # NewsEvent hot path
            seq += 1
            t_feed = now_ns()
            self.ring.push(seq=seq, feed_ts_ns=item.timestamp_ns, event_idx=seq, headline=item.headline)
            slot = self.ring.pop()
            assert slot is not None

            ts = StageTimestamps(
                feed_emit_ns=t_feed,
                ingest_ns=slot.ingest_ts_ns,
                ring_pop_ns=slot.pop_ts_ns,
            )

            # Tier-1 Fast Filter
            clf_res = self.classifier.classify(item)
            ts.filter_done_ns = now_ns()

            extracted: ExtractedEvent
            use_llm = (
                self.config.mode == "tier2_only"
                or (self.config.mode == "two_tier" and clf_res.needs_llm)
            )
            if use_llm:
                extracted, first_tok_ns, llm_done_ns = self.llm.extract(item, clf_res.extracted)
                ts.llm_first_token_ns = first_tok_ns
                ts.llm_done_ns = llm_done_ns
                # Use simulated LLM latency if calibrated_sim didn't sleep
                llm_dur_ns = max(0, llm_done_ns - ts.filter_done_ns)
            else:
                extracted = clf_res.extracted
                llm_dur_ns = 0

            tier_counts[extracted.tier.value] = tier_counts.get(extracted.tier.value, 0) + 1
            if extracted.prefix_cache_hit:
                prefix_cache_hits += 1
            if extracted.early_exited:
                early_exits += 1
            if extracted.deadline_missed:
                deadline_misses += 1

            # Evaluation against ground truth (post-hoc only, never seen by pipeline)
            if item.true_direction is not None and item.true_ticker is not None:
                total_eval += 1
                if extracted.direction == item.true_direction:
                    correct_dir += 1
                if extracted.ticker == item.true_ticker:
                    correct_ticker += 1

            # Risk check & Signal timestamping (strictly t_event + measured latency)
            proc_ns = (ts.filter_done_ns - ts.ring_pop_ns) + (ts.ring_pop_ns - ts.ingest_ns) + llm_dur_ns
            signal_time_ns = item.timestamp_ns + proc_ns
            t_risk_start = now_ns()
            sig = self.risk.evaluate(extracted, signal_time_ns=signal_time_ns)
            ts.risk_done_ns = now_ns()
            risk_dur_ns = ts.risk_done_ns - t_risk_start

            if sig.approved:
                extra_ns = int(self.config.extra_delay_ms * 1_000_000)
                measured_ms = (proc_ns + extra_ns) / 1_000_000.0
                self.sim.submit_signal(sig, ts, measured_latency_ms=measured_ms, extra_delay_ns=extra_ns)
            ts.sim_fill_ns = now_ns()

            # Record per-stage latencies
            stage_map = ts.stage_latencies_us()
            stage_map["risk_us"] = risk_dur_ns / 1_000.0
            # Ensure llm_us reflects simulated ms when sim_sleep=False
            if use_llm and llm_dur_ns > 0:
                stage_map["llm_us"] = llm_dur_ns / 1_000.0
                stage_map["e2e_us"] = (proc_ns + risk_dur_ns + (ts.sim_fill_ns - ts.risk_done_ns)) / 1_000.0
            self.tracker.record_many(stage_map)

        self.sim.flush(last_ts_ns)
        self.ring.close()

        return PipelineResult(
            sim_metrics=self.sim.metrics(),
            latency_summary=self.tracker.summary(),
            accuracy={
                "evaluated": total_eval,
                "direction_acc": round(correct_dir / total_eval, 4) if total_eval else 0.0,
                "ticker_acc": round(correct_ticker / total_eval, 4) if total_eval else 0.0,
            },
            tier_counts=tier_counts,
            prefix_cache_hits=prefix_cache_hits,
            early_exits=early_exits,
            deadline_misses=deadline_misses,
        )
