"""Tests for feed generation, replay ordering, and nanosecond timing."""

from pathlib import Path

from news_signal.feed import generate_synthetic_feed, iter_feed_jsonl, save_feed_jsonl
from news_signal.timing import LatencyTracker, now_ns
from news_signal.types import MarketTick, NewsEvent


def test_feed_chronological_and_no_lookahead(tmp_path: Path) -> None:
    feed = generate_synthetic_feed(num_events=20, seed=7, split="in_sample")
    assert any(isinstance(x, MarketTick) for x in feed)
    assert sum(1 for x in feed if isinstance(x, NewsEvent)) == 20

    # Strict non-decreasing timestamps
    timestamps = [x.timestamp_ns for x in feed]
    assert timestamps == sorted(timestamps)

    out_path = tmp_path / "feed.jsonl"
    save_feed_jsonl(feed, out_path)
    replayed = list(iter_feed_jsonl(out_path))
    assert len(replayed) == len(feed)
    assert [x.timestamp_ns for x in replayed] == timestamps


def test_latency_tracker_percentiles() -> None:
    t0 = now_ns()
    tracker = LatencyTracker()
    for i in range(1, 1001):
        tracker.record("ingest_us", float(i))
    stats = tracker.stats("ingest_us")
    assert stats.count == 1000
    assert 499.0 <= stats.p50_us <= 501.0
    assert 989.0 <= stats.p99_us <= 991.0
    assert 998.0 <= stats.p999_us <= 1000.0
    assert now_ns() >= t0
