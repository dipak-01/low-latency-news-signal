"""Tests for Tier-1 classifier, risk manager, and paper fill simulator."""

from news_signal.classifier import FastHeadlineClassifier
from news_signal.risk import RiskConfig, RiskManager
from news_signal.simulator import PaperFillSimulator, SimConfig
from news_signal.types import Direction, EventType, MarketTick, NewsEvent, StageTimestamps


def test_classifier_routes_clear_vs_ambiguous() -> None:
    clf = FastHeadlineClassifier(escalation_threshold=0.75)

    clear = NewsEvent(
        event_id="1",
        timestamp_ns=1_000_000,
        source="sim",
        headline="NVDA reports Q4 EPS beat, revenue surges 22% YoY",
    )
    res_clear = clf.classify(clear)
    assert not res_clear.needs_llm
    assert res_clear.extracted.ticker == "NVDA"
    assert res_clear.extracted.direction == Direction.LONG
    assert res_clear.extracted.event_type == EventType.EARNINGS

    ambig = NewsEvent(
        event_id="2",
        timestamp_ns=2_000_000,
        source="sim",
        headline="NVDA tops Q2 EPS by 4% but slashes Q3 margin outlook",
    )
    res_ambig = clf.classify(ambig)
    assert res_ambig.needs_llm


def test_risk_and_simulator_no_lookahead() -> None:
    clf = FastHeadlineClassifier()
    risk = RiskManager(RiskConfig(base_qty=100, cooldown_ns=100_000_000))
    sim = PaperFillSimulator(SimConfig(holding_horizon_ns=500_000_000))

    sim.on_tick(MarketTick(timestamp_ns=1_000_000_000, ticker="AAPL", bid=199.95, ask=200.05, mid=200.0))
    ev = NewsEvent("e1", 1_000_000_000, "sim", "AAPL raises full-year guidance above consensus")
    ext = clf.classify(ev).extracted
    sig = risk.evaluate(ext, signal_time_ns=1_005_000_000)
    assert sig.approved

    sim.submit_signal(sig, StageTimestamps(), measured_latency_ms=5.0)
    # Before ready_time_ns (1_005_000_000), no fill should happen
    sim.on_tick(MarketTick(timestamp_ns=1_004_000_000, ticker="AAPL", bid=200.0, ask=200.1, mid=200.05))
    assert len(sim.fills) == 0

    # At ready_time_ns, entry fills
    sim.on_tick(MarketTick(timestamp_ns=1_005_000_000, ticker="AAPL", bid=200.0, ask=200.1, mid=200.05))
    assert len(sim.fills) == 1

    # At horizon exit (1_505_000_000), price moved up -> positive net PnL
    sim.on_tick(MarketTick(timestamp_ns=1_600_000_000, ticker="AAPL", bid=201.0, ask=201.1, mid=201.05))
    m = sim.metrics()
    assert m["trades"] == 1
    assert m["net_pnl"] > 0
