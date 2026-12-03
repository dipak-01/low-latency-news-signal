"""Run latency, tier accuracy, delay-decay, and out-of-sample backtest experiments."""

from __future__ import annotations

import json
import sys
import urllib.request
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from news_signal.classifier import FastHeadlineClassifier
from news_signal.feed import generate_synthetic_feed, iter_feed_jsonl, save_feed_jsonl
from news_signal.llm_extractor import LLMConfig, StreamingLLMExtractor
from news_signal.pipeline import NewsToSignalPipeline, PipelineConfig
from news_signal.timing import now_ns
from news_signal.types import NewsEvent


def probe_live_ollama(events: list[NewsEvent], limit: int = 3) -> dict | None:
    """Probe local Ollama deepseek-r1:1.5b if running, measuring cold vs warm prefix cache."""
    try:
        urllib.request.urlopen("http://127.0.0.1:11434/api/tags", timeout=1.0)
    except Exception:
        return None

    clf = FastHeadlineClassifier()
    llm = StreamingLLMExtractor(
        LLMConfig(
            backend="ollama",
            model="deepseek-r1:1.5b",
            deadline_ms=2000.0,
            fallback_mode="classifier",
            enable_prefix_cache=True,
            enable_early_exit=True,
        )
    )
    records = []
    for i, ev in enumerate(events[:limit]):
        t1 = clf.classify(ev).extracted
        t0 = now_ns()
        ext, first_tok_ns, done_ns = llm.extract(ev, t1)
        total_ms = (done_ns - t0) / 1_000_000.0
        ttft_ms = ((first_tok_ns - t0) / 1_000_000.0) if first_tok_ns else total_ms
        records.append(
            {
                "idx": i,
                "headline": ev.headline,
                "prefix_cache_hit": ext.prefix_cache_hit,
                "early_exited": ext.early_exited,
                "deadline_missed": ext.deadline_missed,
                "ttft_ms": round(ttft_ms, 2),
                "total_ms": round(total_ms, 2),
                "pred_dir": int(ext.direction.value),
                "true_dir": int(ev.true_direction.value) if ev.true_direction else None,
            }
        )
    return {"model": "deepseek-r1:1.5b", "samples": records}


def main() -> None:
    data_dir = ROOT / "data"
    in_path = data_dir / "in_sample_feed.jsonl"
    oos_path = data_dir / "out_of_sample_feed.jsonl"

    print("Generating in-sample & out-of-sample (post-cutoff) feeds...")
    in_feed = generate_synthetic_feed(num_events=200, seed=42, split="in_sample")
    oos_feed = generate_synthetic_feed(num_events=150, seed=999, split="out_of_sample")
    save_feed_jsonl(in_feed, in_path)
    save_feed_jsonl(oos_feed, oos_path)

    in_items = list(iter_feed_jsonl(in_path))
    oos_items = list(iter_feed_jsonl(oos_path))

    # 1 & 2. Tier Accuracy vs Latency (In-Sample)
    configs = {
        "tier1_only": PipelineConfig(mode="tier1_only"),
        "tier2_only": PipelineConfig(mode="tier2_only", llm=LLMConfig(deadline_ms=300.0)),
        "two_tier": PipelineConfig(mode="two_tier", llm=LLMConfig(deadline_ms=300.0)),
        "two_tier_no_prefix_cache": PipelineConfig(
            mode="two_tier",
            llm=LLMConfig(deadline_ms=300.0, enable_prefix_cache=False),
        ),
        "two_tier_tight_deadline_150ms": PipelineConfig(
            mode="two_tier",
            llm=LLMConfig(deadline_ms=150.0, fallback_mode="classifier"),
        ),
    }

    tier_results = {}
    for name, cfg in configs.items():
        res = NewsToSignalPipeline(cfg).run(in_items)
        tier_results[name] = {
            "accuracy": res.accuracy,
            "sim_metrics": res.sim_metrics,
            "latency_summary": res.latency_summary,
            "tier_counts": res.tier_counts,
            "prefix_cache_hits": res.prefix_cache_hits,
            "early_exits": res.early_exits,
            "deadline_misses": res.deadline_misses,
        }

    # 3. Delay-Decay Curve (In-Sample, Two-Tier)
    delays_ms = [0, 10, 25, 50, 100, 250, 500, 1000, 2000, 5000]
    delay_decay = []
    for d in delays_ms:
        res = NewsToSignalPipeline(
            PipelineConfig(mode="two_tier", extra_delay_ms=float(d), llm=LLMConfig(deadline_ms=300.0))
        ).run(in_items)
        delay_decay.append({"extra_delay_ms": d, **res.sim_metrics})

    # 4. Out-of-Sample Results After Costs
    oos_results = {}
    for mode in ("tier1_only", "two_tier"):
        res = NewsToSignalPipeline(
            PipelineConfig(mode=mode, llm=LLMConfig(deadline_ms=300.0))  # type: ignore[arg-type]
        ).run(oos_items)
        oos_results[mode] = {
            "accuracy": res.accuracy,
            "sim_metrics": res.sim_metrics,
            "latency_summary": res.latency_summary,
            "tier_counts": res.tier_counts,
        }

    # 5. Live Ollama probe (post-cutoff/OOS sample)
    oos_news = [x for x in oos_items if isinstance(x, NewsEvent)]
    ollama_probe = probe_live_ollama(oos_news, limit=6)

    report = {
        "in_sample_tiers": tier_results,
        "delay_decay_curve": delay_decay,
        "out_of_sample": oos_results,
        "live_ollama_probe": ollama_probe,
    }

    out_report = ROOT / "reports" / "results.json"
    out_report.parent.mkdir(parents=True, exist_ok=True)
    out_report.write_text(json.dumps(report, indent=2), encoding="utf-8")

    # Print clean summary tables
    print("\n=== Per-Stage Latency (two_tier, microseconds) ===")
    for stage, st in tier_results["two_tier"]["latency_summary"].items():
        print(f"  {stage:12s} | n={st['count']:3d} | p50={st['p50_us']:9.1f} us | p99={st['p99_us']:9.1f} us | p99.9={st['p999_us']:9.1f} us")

    print("\n=== Model Tier Accuracy vs Latency (In-Sample) ===")
    for name, r in tier_results.items():
        e2e = r["latency_summary"].get("e2e_us", {})
        print(
            f"  {name:30s} | dir_acc={r['accuracy']['direction_acc']:.3f} | "
            f"p50_e2e={e2e.get('p50_us', 0)/1000:.2f} ms | p99_e2e={e2e.get('p99_us', 0)/1000:.2f} ms | "
            f"net_pnl={r['sim_metrics']['net_pnl']:8.2f}"
        )

    print("\n=== Delay-Decay Curve (Two-Tier) ===")
    for row in delay_decay:
        print(
            f"  +{row['extra_delay_ms']:4d} ms | trades={row['trades']:3d} | "
            f"gross={row['gross_pnl']:8.2f} | net={row['net_pnl']:8.2f} | "
            f"avg_bps={row['avg_bps']:6.2f} | sharpe={row['sharpe']:5.2f}"
        )

    print("\n=== Out-of-Sample Results After Costs ===")
    for mode, r in oos_results.items():
        m = r["sim_metrics"]
        print(
            f"  {mode:12s} | dir_acc={r['accuracy']['direction_acc']:.3f} | "
            f"trades={m['trades']:3d} | gross={m['gross_pnl']:8.2f} | "
            f"costs={m['total_costs']:7.2f} | net={m['net_pnl']:8.2f} | sharpe={m['sharpe']:5.2f}"
        )

    if ollama_probe:
        print(f"\n=== Live Ollama Probe ({ollama_probe['model']}) ===")
        for s in ollama_probe["samples"]:
            print(
                f"  [{s['idx']}] cache_hit={str(s['prefix_cache_hit']):5s} | "
                f"early_exit={str(s['early_exited']):5s} | "
                f"ttft={s['ttft_ms']:7.1f} ms | total={s['total_ms']:7.1f} ms | "
                f"pred={s['pred_dir']} true={s['true_dir']}"
            )


if __name__ == "__main__":
    main()
