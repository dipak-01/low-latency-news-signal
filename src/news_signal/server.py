"""Real-time SSE server streaming live news-to-signal pipeline execution to the UI."""

from __future__ import annotations

import json
import threading
import time
from http import HTTPStatus
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import Any
from urllib.parse import parse_qs, urlparse

from .classifier import FastHeadlineClassifier
from .feed import generate_synthetic_feed
from .llm_extractor import LLMConfig, StreamingLLMExtractor
from .ring_buffer import LockFreeRingBuffer
from .risk import RiskConfig, RiskManager
from .simulator import PaperFillSimulator, SimConfig
from .timing import LatencyTracker, now_ns
from .types import Direction, MarketTick, NewsEvent, StageTimestamps

UI_DIR = Path(__file__).resolve().parents[2] / "ui"


def run_live_stream(params: dict[str, Any]):
    """Generator yielding real-time SSE event dicts as feed items are processed."""
    mode = params.get("mode", "two_tier")
    backend = params.get("backend", "deepseek_api")
    extra_delay_ms = float(params.get("extra_delay_ms", 0.0))
    default_deadline = 1500.0 if backend == "deepseek_api" else 300.0
    deadline_ms = float(params.get("deadline_ms", default_deadline))
    enable_cache = params.get("enable_cache", "true").lower() == "true"
    playback_speed = max(0.5, float(params.get("speed", 4.0)))
    split = params.get("split", "in_sample")
    num_events = int(params.get("num_events", 40 if backend == "deepseek_api" else 80))

    feed = generate_synthetic_feed(
        num_events=num_events,
        seed=42 if split == "in_sample" else 999,
        split=split,
        news_interval_ms=800,
    )

    ring = LockFreeRingBuffer(capacity_pow2=4096)
    clf = FastHeadlineClassifier(escalation_threshold=0.75)
    model_name = "deepseek-r1:1.5b" if backend == "ollama" else "deepseek-chat"
    llm = StreamingLLMExtractor(
        LLMConfig(
            backend=backend,  # type: ignore[arg-type]
            model=model_name,
            deadline_ms=deadline_ms,
            enable_prefix_cache=enable_cache,
            enable_early_exit=True,
        )
    )
    risk = RiskManager(RiskConfig())
    sim = PaperFillSimulator(SimConfig())
    tracker = LatencyTracker()

    seq = 0
    correct_dir = 0
    total_eval = 0
    tier_counts = {"fast_classifier": 0, "llm_streaming": 0, "deadline_fallback": 0, "skipped": 0}
    cache_hits = 0
    llm_calls = 0
    last_sim_ts = 0
    last_emit_wall = time.monotonic()

    try:
        for item in feed:
            if isinstance(item, MarketTick):
                sim.on_tick(item)
                # Periodically emit quote + closed PnL updates (~every 200ms sim time)
                if item.timestamp_ns - last_sim_ts >= 200_000_000:
                    last_sim_ts = item.timestamp_ns
                    quotes = {t: {"mid": q.mid, "bid": q.bid, "ask": q.ask} for t, q in sim.quotes.items()}
                    yield {
                        "type": "market_snapshot",
                        "sim_time_ms": round(item.timestamp_ns / 1_000_000.0, 1),
                        "quotes": quotes,
                        "metrics": sim.metrics(),
                        "closed_pnls": sim.closed_pnls[-60:],
                    }
                continue

            # Throttle wall-clock playback for human-readable real-time streaming
            target_sleep = (0.45 / playback_speed)
            elapsed_wall = time.monotonic() - last_emit_wall
            if elapsed_wall < target_sleep:
                time.sleep(target_sleep - elapsed_wall)
            last_emit_wall = time.monotonic()

            seq += 1
            t_feed = now_ns()
            ring.push(seq=seq, feed_ts_ns=item.timestamp_ns, event_idx=seq, headline=item.headline)
            slot = ring.pop()
            assert slot is not None

            ts = StageTimestamps(feed_emit_ns=t_feed, ingest_ns=slot.ingest_ts_ns, ring_pop_ns=slot.pop_ts_ns)
            clf_res = clf.classify(item)
            ts.filter_done_ns = now_ns()

            use_llm = mode == "tier2_only" or (mode == "two_tier" and clf_res.needs_llm)
            if use_llm:
                extracted, first_tok_ns, llm_done_ns = llm.extract(item, clf_res.extracted)
                ts.llm_first_token_ns = first_tok_ns
                ts.llm_done_ns = llm_done_ns
                llm_dur_ns = max(0, llm_done_ns - ts.filter_done_ns)
                llm_calls += 1
                if extracted.prefix_cache_hit:
                    cache_hits += 1
            else:
                extracted = clf_res.extracted
                llm_dur_ns = 0

            tier_counts[extracted.tier.value] = tier_counts.get(extracted.tier.value, 0) + 1

            if item.true_direction is not None:
                total_eval += 1
                if extracted.direction == item.true_direction:
                    correct_dir += 1

            proc_ns = (ts.filter_done_ns - ts.ring_pop_ns) + (ts.ring_pop_ns - ts.ingest_ns) + llm_dur_ns
            t_risk_start = now_ns()
            sig = risk.evaluate(extracted, signal_time_ns=item.timestamp_ns + proc_ns)
            ts.risk_done_ns = now_ns()
            risk_dur_ns = ts.risk_done_ns - t_risk_start

            if sig.approved:
                extra_ns = int(extra_delay_ms * 1_000_000)
                measured_ms = (proc_ns + extra_ns) / 1_000_000.0
                sim.submit_signal(sig, ts, measured_latency_ms=measured_ms, extra_delay_ns=extra_ns)
            ts.sim_fill_ns = now_ns()

            stage_map = ts.stage_latencies_us()
            stage_map["risk_us"] = risk_dur_ns / 1_000.0
            if use_llm and llm_dur_ns > 0:
                stage_map["llm_us"] = llm_dur_ns / 1_000.0
                stage_map["e2e_us"] = (proc_ns + risk_dur_ns + (ts.sim_fill_ns - ts.risk_done_ns)) / 1_000.0
            tracker.record_many(stage_map)

            yield {
                "type": "news_event",
                "seq": seq,
                "total_events": num_events,
                "sim_time_ms": round(item.timestamp_ns / 1_000_000.0, 1),
                "headline": item.headline,
                "source": item.source,
                "ticker": extracted.ticker,
                "event_type": extracted.event_type.value,
                "direction": int(extracted.direction.value),
                "true_direction": int(item.true_direction.value) if item.true_direction else 0,
                "confidence": extracted.confidence,
                "tier": extracted.tier.value,
                "early_exited": extracted.early_exited,
                "prefix_cache_hit": extracted.prefix_cache_hit,
                "deadline_missed": extracted.deadline_missed,
                "approved": sig.approved,
                "reject_reason": sig.reject_reason,
                "e2e_ms": round((stage_map.get("e2e_us", 0.0) / 1000.0) + extra_delay_ms, 3),
                "ring_us": round(stage_map.get("ring_us", 0.0), 2),
                "filter_us": round(stage_map.get("filter_us", 0.0), 2),
                "llm_ms": round(stage_map.get("llm_us", 0.0) / 1000.0, 2),
                "accuracy": round(correct_dir / total_eval, 4) if total_eval else 0.0,
                "tier_counts": dict(tier_counts),
                "cache_hit_rate": round(cache_hits / llm_calls, 3) if llm_calls else 0.0,
                "latency_summary": tracker.summary(),
                "metrics": sim.metrics(),
            }

        sim.flush(last_sim_ts + 2_000_000_000)
        yield {"type": "complete", "metrics": sim.metrics(), "latency_summary": tracker.summary()}
    finally:
        ring.close()


class DashboardHandler(BaseHTTPRequestHandler):
    """Serves static UI and /stream SSE endpoint."""

    def log_message(self, format: str, *args: Any) -> None:
        return  # Keep stdout clean

    def do_GET(self) -> None:
        parsed = urlparse(self.path)
        if parsed.path == "/" or parsed.path == "/index.html":
            html_path = UI_DIR / "index.html"
            if not html_path.exists():
                self.send_error(HTTPStatus.NOT_FOUND, "ui/index.html not found")
                return
            body = html_path.read_bytes()
            self.send_response(HTTPStatus.OK)
            self.send_header("Content-Type", "text/html; charset=utf-8")
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)
            return

        if parsed.path == "/stream":
            qs = parse_qs(parsed.query)
            params = {k: v[0] for k, v in qs.items() if v}
            self.send_response(HTTPStatus.OK)
            self.send_header("Content-Type", "text/event-stream")
            self.send_header("Cache-Control", "no-cache")
            self.send_header("Connection", "keep-alive")
            self.end_headers()
            try:
                for payload in run_live_stream(params):
                    msg = f"data: {json.dumps(payload)}\n\n".encode("utf-8")
                    self.wfile.write(msg)
                    self.wfile.flush()
            except (BrokenPipeError, ConnectionResetError):
                return
            return

        self.send_error(HTTPStatus.NOT_FOUND, "Not Found")


def serve(host: str = "127.0.0.1", port: int = 8765) -> None:
    server = ThreadingHTTPServer((host, port), DashboardHandler)
    print(f"News-to-Signal Live UI running at http://{host}:{port}")
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        pass
    finally:
        server.server_close()


if __name__ == "__main__":
    serve()
