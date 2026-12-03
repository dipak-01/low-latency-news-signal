"""End-to-end integration tests for the news-to-signal pipeline."""

from news_signal.feed import generate_synthetic_feed
from news_signal.pipeline import NewsToSignalPipeline, PipelineConfig


def test_two_tier_beats_tier1_accuracy_and_decays_with_delay() -> None:
    feed = generate_synthetic_feed(num_events=60, seed=123, split="in_sample")

    res_t1 = NewsToSignalPipeline(PipelineConfig(mode="tier1_only")).run(feed)
    res_two = NewsToSignalPipeline(PipelineConfig(mode="two_tier")).run(feed)
    res_delayed = NewsToSignalPipeline(PipelineConfig(mode="two_tier", extra_delay_ms=2500.0)).run(feed)

    assert res_two.accuracy["direction_acc"] >= res_t1.accuracy["direction_acc"]
    assert res_two.sim_metrics["trades"] > 0
    # Adding 2.5s delay should reduce net PnL compared to low-latency two-tier
    assert res_two.sim_metrics["net_pnl"] > res_delayed.sim_metrics["net_pnl"]
