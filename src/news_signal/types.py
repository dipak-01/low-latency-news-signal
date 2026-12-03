"""Core data structures for the news-to-signal pipeline."""

from __future__ import annotations

from dataclasses import dataclass, field
from enum import Enum
from typing import Optional


class EventType(str, Enum):
    EARNINGS = "earnings"
    GUIDANCE = "guidance"
    MERGER_ACQ = "m_and_a"
    REGULATORY = "regulatory"
    PRODUCT = "product"
    MACRO = "macro"
    NOISE = "noise"


class Direction(int, Enum):
    SHORT = -1
    NEUTRAL = 0
    LONG = 1


class InferenceTier(str, Enum):
    FAST_CLASSIFIER = "fast_classifier"
    LLM_STREAMING = "llm_streaming"
    DEADLINE_FALLBACK = "deadline_fallback"
    SKIPPED = "skipped"


@dataclass(slots=True)
class StageTimestamps:
    """Monotonic nanosecond timestamps recorded at each pipeline stage."""

    feed_emit_ns: int = 0
    ingest_ns: int = 0
    ring_pop_ns: int = 0
    filter_done_ns: int = 0
    llm_first_token_ns: int = 0
    llm_done_ns: int = 0
    risk_done_ns: int = 0
    sim_fill_ns: int = 0

    def stage_latencies_us(self) -> dict[str, float]:
        """Return per-stage and end-to-end latencies in microseconds."""
        out: dict[str, float] = {}
        if self.ingest_ns and self.feed_emit_ns:
            out["ingest_us"] = (self.ingest_ns - self.feed_emit_ns) / 1_000.0
        if self.ring_pop_ns and self.ingest_ns:
            out["ring_us"] = (self.ring_pop_ns - self.ingest_ns) / 1_000.0
        if self.filter_done_ns and self.ring_pop_ns:
            out["filter_us"] = (self.filter_done_ns - self.ring_pop_ns) / 1_000.0
        if self.llm_done_ns and self.filter_done_ns:
            out["llm_us"] = (self.llm_done_ns - self.filter_done_ns) / 1_000.0
        if self.risk_done_ns:
            prev = self.llm_done_ns or self.filter_done_ns
            if prev:
                out["risk_us"] = (self.risk_done_ns - prev) / 1_000.0
        if self.sim_fill_ns and self.risk_done_ns:
            out["sim_us"] = (self.sim_fill_ns - self.risk_done_ns) / 1_000.0
        if self.sim_fill_ns and self.ingest_ns:
            out["e2e_us"] = (self.sim_fill_ns - self.ingest_ns) / 1_000.0
        return out


@dataclass(slots=True)
class MarketTick:
    """Simulated L1 market quote."""

    timestamp_ns: int  # simulated market clock in nanoseconds
    ticker: str
    bid: float
    ask: float
    mid: float
    volume: int = 1000


@dataclass(slots=True)
class NewsEvent:
    """Incoming headline event from the replayed feed."""

    event_id: str
    timestamp_ns: int  # simulated market clock in nanoseconds
    source: str
    headline: str
    # Ground-truth labels for evaluation only (never visible to pipeline)
    true_ticker: Optional[str] = None
    true_event_type: Optional[EventType] = None
    true_direction: Optional[Direction] = None
    is_ambiguous: bool = False
    split: str = "in_sample"  # "in_sample" or "out_of_sample"


@dataclass(slots=True)
class ExtractedEvent:
    """Structured event extracted by Tier-1 classifier or Tier-2 LLM."""

    event_id: str
    ticker: str
    event_type: EventType
    direction: Direction
    confidence: float
    tier: InferenceTier
    early_exited: bool = False
    prefix_cache_hit: bool = False
    deadline_missed: bool = False
    raw_output: str = ""


@dataclass(slots=True)
class Signal:
    """Validated trading signal after risk checks."""

    event_id: str
    ticker: str
    direction: Direction
    target_qty: int
    confidence: float
    tier: InferenceTier
    signal_time_ns: int  # simulated market time when signal is ready (t_event + latency)
    approved: bool = True
    reject_reason: str = ""


@dataclass(slots=True)
class Fill:
    """Paper execution fill."""

    event_id: str
    ticker: str
    direction: Direction
    qty: int
    fill_price: float
    mid_at_signal: float
    commission: float
    slippage_cost: float
    fill_time_ns: int
    latency_ms: float
    realized_pnl: float = 0.0
    timestamps: StageTimestamps = field(default_factory=StageTimestamps)
