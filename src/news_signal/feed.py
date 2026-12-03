"""Event-driven market data and news feed generator & JSONL replayer."""

from __future__ import annotations

import json
from dataclasses import asdict
from pathlib import Path
from typing import Iterator, Union

import numpy as np

from .types import Direction, EventType, MarketTick, NewsEvent

FeedItem = Union[MarketTick, NewsEvent]

TICKERS = ["AAPL", "MSFT", "NVDA", "AMZN", "META", "GOOGL", "TSLA", "JPM"]

# Clear templates (Tier-1 fast classifier can resolve with high confidence)
CLEAR_TEMPLATES: list[tuple[EventType, Direction, str, bool]] = [
    (EventType.EARNINGS, Direction.LONG, "{ticker} reports Q4 EPS beat, revenue surges {pct}% YoY", False),
    (EventType.EARNINGS, Direction.SHORT, "{ticker} misses Q3 earnings estimates, revenue drops {pct}%", False),
    (EventType.GUIDANCE, Direction.LONG, "{ticker} raises full-year guidance above consensus", False),
    (EventType.GUIDANCE, Direction.SHORT, "{ticker} cuts full-year revenue outlook amid weak demand", False),
    (EventType.REGULATORY, Direction.LONG, "FDA grants full approval for {ticker} flagship therapy", False),
    (EventType.REGULATORY, Direction.SHORT, "DOJ files antitrust lawsuit against {ticker}", False),
    (EventType.PRODUCT, Direction.LONG, "{ticker} unveils next-gen AI chip with 2x performance", False),
    (EventType.NOISE, Direction.NEUTRAL, "{ticker} announces routine annual shareholder meeting date", False),
]

# Ambiguous / nuanced templates (negations, mixed beat/cut, rumors -> require Tier-2 LLM)
AMBIGUOUS_TEMPLATES: list[tuple[EventType, Direction, str, bool]] = [
    (EventType.GUIDANCE, Direction.SHORT, "{ticker} tops Q2 EPS by 4% but slashes Q3 margin outlook", True),
    (EventType.EARNINGS, Direction.LONG, "Despite macro headwinds, {ticker} operating income beats street", True),
    (EventType.REGULATORY, Direction.SHORT, "{ticker} avoids immediate ban, yet faces $2B EU fine", True),
    (EventType.MERGER_ACQ, Direction.LONG, "Sources say {ticker} in advanced talks to acquire rival at discount", True),
    (EventType.PRODUCT, Direction.SHORT, "{ticker} flagship launch not delayed, though yield issues persist", True),
    (EventType.GUIDANCE, Direction.LONG, "{ticker} CFO walks back earlier cautious remarks on cloud growth", True),
    (EventType.NOISE, Direction.NEUTRAL, "Analysts debate whether {ticker} rally has already priced in AI", True),
]

# Out-of-sample post-cutoff templates (unseen phrasing & tickers)
OOS_TEMPLATES: list[tuple[EventType, Direction, str, bool]] = [
    (EventType.EARNINGS, Direction.LONG, "{ticker} posts record quarterly free cash flow, beating street", False),
    (EventType.EARNINGS, Direction.SHORT, "{ticker} warns of inventory write-down after soft quarter", False),
    (EventType.GUIDANCE, Direction.SHORT, "{ticker} beats top-line estimates yet trims FY27 capex and margin target", True),
    (EventType.REGULATORY, Direction.LONG, "Regulators clear {ticker} strategic partnership without conditions", True),
    (EventType.REGULATORY, Direction.SHORT, "{ticker} faces probe over data-center power contracts, shares slip", True),
    (EventType.PRODUCT, Direction.LONG, "{ticker} secures multi-year hyperscaler supply deal", False),
    (EventType.NOISE, Direction.NEUTRAL, "{ticker} publishes annual sustainability and ESG report", False),
]


def generate_synthetic_feed(
    num_events: int = 200,
    seed: int = 42,
    split: str = "in_sample",
    tick_interval_ms: int = 50,
    news_interval_ms: int = 2_000,
    alpha_bps: float = 28.0,
    alpha_half_life_ms: float = 350.0,
) -> list[FeedItem]:
    """Generate an interleaved, strictly time-ordered market + news feed.

    Price reacts to news with an exponential decay impulse starting at
    `t_news + 15ms` (simulating fast market participants absorbing the news)
    so that lower-latency signal extraction captures more of the move.
    """
    rng = np.random.default_rng(seed)
    base_prices = {t: float(rng.uniform(80.0, 450.0)) for t in TICKERS}
    prices = dict(base_prices)

    total_duration_ms = (num_events + 5) * news_interval_ms
    num_ticks = total_duration_ms // tick_interval_ms

    # Schedule news events
    templates = OOS_TEMPLATES if split == "out_of_sample" else (CLEAR_TEMPLATES + AMBIGUOUS_TEMPLATES)
    news_items: list[NewsEvent] = []
    # Map (ticker, t_news_ns) -> (direction, shock_bps)
    shocks: list[tuple[int, str, int, float]] = []

    for i in range(num_events):
        t_ms = (i + 1) * news_interval_ms + int(rng.integers(-200, 200))
        t_ns = t_ms * 1_000_000
        ticker = str(rng.choice(TICKERS))
        ev_type, direction, tmpl, is_ambig = templates[int(rng.integers(0, len(templates)))]
        pct = int(rng.integers(6, 28))
        headline = tmpl.format(ticker=ticker, pct=pct)
        ev = NewsEvent(
            event_id=f"{split[:3]}_{i:04d}",
            timestamp_ns=t_ns,
            source="reuters_sim" if i % 2 == 0 else "bloomberg_sim",
            headline=headline,
            true_ticker=ticker,
            true_event_type=ev_type,
            true_direction=direction,
            is_ambiguous=is_ambig,
            split=split,
        )
        news_items.append(ev)
        if direction != Direction.NEUTRAL:
            # Realistic noisy alpha: some events have stronger/weaker drift
            mag_bps = float(alpha_bps * rng.uniform(0.5, 1.5))
            shocks.append((t_ns, ticker, int(direction.value), mag_bps))

    # Generate market ticks with diffusion + exponential news impact
    ticks: list[MarketTick] = []
    tau_ns = alpha_half_life_ms * 1_000_000.0 / np.log(2.0)
    applied_shock: dict[int, float] = {}

    for step in range(num_ticks):
        t_ns = step * tick_interval_ms * 1_000_000
        for ticker in TICKERS:
            # Small Gaussian noise per tick (~1.5 bps)
            noise_ret = float(rng.normal(0.0, 0.00015))
            prices[ticker] *= 1.0 + noise_ret

            # Apply incremental news impulse
            for idx, (s_ns, s_ticker, s_dir, s_bps) in enumerate(shocks):
                if s_ticker != ticker or t_ns < s_ns + 15_000_000:
                    continue
                elapsed = t_ns - (s_ns + 15_000_000)
                cum_frac = 1.0 - float(np.exp(-elapsed / tau_ns))
                prev_frac = applied_shock.get(idx, 0.0)
                delta_frac = cum_frac - prev_frac
                if delta_frac > 1e-6:
                    prices[ticker] *= 1.0 + s_dir * (s_bps * 1e-4) * delta_frac
                    applied_shock[idx] = cum_frac

            mid = round(prices[ticker], 4)
            half_spread = mid * 0.00025  # 2.5 bps half-spread (5 bps full spread)
            ticks.append(
                MarketTick(
                    timestamp_ns=t_ns,
                    ticker=ticker,
                    bid=round(mid - half_spread, 4),
                    ask=round(mid + half_spread, 4),
                    mid=mid,
                    volume=int(rng.integers(200, 5000)),
                )
            )

    # Merge and sort strictly by timestamp_ns (ticks before news on exact tie)
    feed: list[FeedItem] = ticks + news_items  # type: ignore[operator]
    feed.sort(key=lambda item: (item.timestamp_ns, 0 if isinstance(item, MarketTick) else 1))
    return feed


def save_feed_jsonl(feed: list[FeedItem], path: Path) -> None:
    """Persist a feed to JSONL for deterministic replay."""
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as f:
        for item in feed:
            if isinstance(item, MarketTick):
                rec = {"kind": "tick", **asdict(item)}
            else:
                d = asdict(item)
                if d["true_event_type"] is not None:
                    d["true_event_type"] = item.true_event_type.value  # type: ignore[union-attr]
                if d["true_direction"] is not None:
                    d["true_direction"] = int(item.true_direction.value)  # type: ignore[union-attr]
                rec = {"kind": "news", **d}
            f.write(json.dumps(rec) + "\n")


def iter_feed_jsonl(path: Path) -> Iterator[FeedItem]:
    """Stream feed items in strict chronological order from JSONL."""
    with path.open("r", encoding="utf-8") as f:
        for line in f:
            rec = json.loads(line)
            kind = rec.pop("kind")
            if kind == "tick":
                yield MarketTick(**rec)
            else:
                if rec.get("true_event_type") is not None:
                    rec["true_event_type"] = EventType(rec["true_event_type"])
                if rec.get("true_direction") is not None:
                    rec["true_direction"] = Direction(rec["true_direction"])
                yield NewsEvent(**rec)
