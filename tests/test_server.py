"""Tests for the real-time SSE stream generator."""

from news_signal.server import run_live_stream


def test_live_stream_emits_news_market_and_complete() -> None:
    events = list(run_live_stream({"backend": "calibrated_sim", "num_events": "6", "speed": "100", "mode": "two_tier"}))
    types = {e["type"] for e in events}
    assert "news_event" in types
    assert "market_snapshot" in types
    assert events[-1]["type"] == "complete"
    news_events = [e for e in events if e["type"] == "news_event"]
    assert len(news_events) == 6
