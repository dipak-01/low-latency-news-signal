"""Tests for streaming LLM extractor: early exit, prefix cache, and deadline fallback."""

from news_signal.classifier import FastHeadlineClassifier
from news_signal.llm_extractor import IncrementalJsonExtractor, LLMConfig, StreamingLLMExtractor
from news_signal.types import Direction, InferenceTier, NewsEvent


def test_incremental_json_early_exit() -> None:
    parser = IncrementalJsonExtractor()
    assert not parser.feed('{"t":"NVDA",')
    assert not parser.feed('"e":"guidance",')
    assert not parser.feed('"d":-1,')
    assert parser.feed('"c":0.88}   trailing')
    ext = parser.build("e1", prefix_cache_hit=True, early_exited=True)
    assert ext.ticker == "NVDA"
    assert ext.direction == Direction.SHORT
    assert ext.confidence == 0.88
    assert ext.early_exited
    assert ext.prefix_cache_hit


def test_prefix_cache_and_deadline_fallback() -> None:
    clf = FastHeadlineClassifier()
    ev1 = NewsEvent("ev_01", 1_000_000, "sim", "NVDA tops Q2 EPS by 4% but slashes Q3 margin outlook")
    ev2 = NewsEvent("ev_02", 2_000_000, "sim", "AAPL avoids immediate ban, yet faces $2B EU fine")

    llm = StreamingLLMExtractor(LLMConfig(backend="calibrated_sim", deadline_ms=300.0))
    t1 = clf.classify(ev1).extracted
    ext1, _, _ = llm.extract(ev1, t1)
    assert not ext1.prefix_cache_hit  # cold start
    assert ext1.direction == Direction.SHORT

    t2 = clf.classify(ev2).extracted
    ext2, _, _ = llm.extract(ev2, t2)
    assert ext2.prefix_cache_hit  # warm KV cache
    assert ext2.direction == Direction.SHORT

    # Tight deadline forces fallback
    tight_llm = StreamingLLMExtractor(LLMConfig(backend="calibrated_sim", deadline_ms=5.0, fallback_mode="skip"))
    ext_skip, _, _ = tight_llm.extract(ev2, t2)
    assert ext_skip.deadline_missed
    assert ext_skip.tier == InferenceTier.SKIPPED
