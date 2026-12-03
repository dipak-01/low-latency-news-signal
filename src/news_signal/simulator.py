"""Event-driven paper fill simulator with spread, slippage, and commission."""

from __future__ import annotations

import heapq
from dataclasses import dataclass

import numpy as np

from .types import Direction, Fill, MarketTick, Signal, StageTimestamps


@dataclass(slots=True)
class SimConfig:
    commission_bps: float = 0.5
    impact_bps_per_100_shares: float = 1.0
    holding_horizon_ns: int = 1_500_000_000  # 1.5s fixed horizon exit for clean alpha attribution


@dataclass(slots=True, order=True)
class _PendingOrder:
    ready_time_ns: int
    seq: int
    signal: Signal
    timestamps: StageTimestamps
    measured_latency_ms: float
    is_exit: bool = False
    entry_fill: Fill | None = None


class PaperFillSimulator:
    """Simulates L1 fills without lookahead: orders execute at or after ready_time_ns."""

    def __init__(self, config: SimConfig | None = None) -> None:
        self.config = config or SimConfig()
        self.quotes: dict[str, MarketTick] = {}
        self._pending: list[_PendingOrder] = []
        self._seq: int = 0
        self.fills: list[Fill] = []
        self.closed_pnls: list[float] = []
        self.gross_pnls: list[float] = []
        self.total_costs: float = 0.0

    def on_tick(self, tick: MarketTick) -> None:
        """Update L1 quote and execute any pending orders whose ready_time_ns <= tick.timestamp_ns."""
        self.quotes[tick.ticker] = tick
        while self._pending and self._pending[0].ready_time_ns <= tick.timestamp_ns:
            order = heapq.heappop(self._pending)
            self._execute(order, tick.timestamp_ns)

    def submit_signal(
        self,
        signal: Signal,
        timestamps: StageTimestamps,
        measured_latency_ms: float,
        extra_delay_ns: int = 0,
    ) -> None:
        """Schedule an approved signal for execution at signal_time_ns + extra_delay_ns."""
        if not signal.approved or signal.target_qty <= 0:
            return
        self._seq += 1
        heapq.heappush(
            self._pending,
            _PendingOrder(
                ready_time_ns=signal.signal_time_ns + extra_delay_ns,
                seq=self._seq,
                signal=signal,
                timestamps=timestamps,
                measured_latency_ms=measured_latency_ms,
                is_exit=False,
            ),
        )

    def flush(self, final_time_ns: int) -> None:
        """Execute remaining pending orders at the end of the feed."""
        while self._pending:
            order = heapq.heappop(self._pending)
            self._execute(order, max(final_time_ns, order.ready_time_ns))

    def _execute(self, order: _PendingOrder, exec_time_ns: int) -> None:
        sig = order.signal
        quote = self.quotes.get(sig.ticker)
        if quote is None:
            return

        impact_frac = (self.config.impact_bps_per_100_shares * (sig.target_qty / 100.0)) * 1e-4
        if not order.is_exit:
            base_px = quote.ask if sig.direction == Direction.LONG else quote.bid
            slip = base_px * impact_frac
            fill_px = base_px + slip if sig.direction == Direction.LONG else base_px - slip
            notional = fill_px * sig.target_qty
            comm = notional * (self.config.commission_bps * 1e-4)
            spread_cost = abs(fill_px - quote.mid) * sig.target_qty

            fill = Fill(
                event_id=sig.event_id,
                ticker=sig.ticker,
                direction=sig.direction,
                qty=sig.target_qty,
                fill_price=round(fill_px, 4),
                mid_at_signal=quote.mid,
                commission=round(comm, 4),
                slippage_cost=round(spread_cost, 4),
                fill_time_ns=exec_time_ns,
                latency_ms=round(order.measured_latency_ms, 4),
                timestamps=order.timestamps,
            )
            self.fills.append(fill)

            # Schedule horizon exit (reverse direction)
            self._seq += 1
            exit_sig = Signal(
                event_id=sig.event_id,
                ticker=sig.ticker,
                direction=Direction.SHORT if sig.direction == Direction.LONG else Direction.LONG,
                target_qty=sig.target_qty,
                confidence=sig.confidence,
                tier=sig.tier,
                signal_time_ns=exec_time_ns + self.config.holding_horizon_ns,
                approved=True,
            )
            heapq.heappush(
                self._pending,
                _PendingOrder(
                    ready_time_ns=exit_sig.signal_time_ns,
                    seq=self._seq,
                    signal=exit_sig,
                    timestamps=order.timestamps,
                    measured_latency_ms=order.measured_latency_ms,
                    is_exit=True,
                    entry_fill=fill,
                ),
            )
        else:
            entry = order.entry_fill
            if entry is None:
                return
            # Exit at opposite side of book
            exit_px = quote.bid if entry.direction == Direction.LONG else quote.ask
            slip = exit_px * impact_frac
            exit_px = exit_px - slip if entry.direction == Direction.LONG else exit_px + slip
            exit_comm = exit_px * entry.qty * (self.config.commission_bps * 1e-4)

            gross = int(entry.direction.value) * (quote.mid - entry.mid_at_signal) * entry.qty
            net = int(entry.direction.value) * (exit_px - entry.fill_price) * entry.qty - entry.commission - exit_comm
            entry.realized_pnl = round(net, 4)
            self.gross_pnls.append(gross)
            self.closed_pnls.append(net)
            self.total_costs += (gross - net)

    def metrics(self) -> dict[str, float | int]:
        n = len(self.closed_pnls)
        if n == 0:
            return {
                "trades": 0,
                "gross_pnl": 0.0,
                "net_pnl": 0.0,
                "total_costs": 0.0,
                "win_rate": 0.0,
                "sharpe": 0.0,
                "avg_bps": 0.0,
            }
        arr = np.asarray(self.closed_pnls, dtype=np.float64)
        gross_sum = float(np.sum(self.gross_pnls))
        net_sum = float(np.sum(arr))
        std = float(np.std(arr))
        sharpe = float((np.mean(arr) / std) * np.sqrt(n)) if std > 1e-9 else 0.0
        notionals = [f.fill_price * f.qty for f in self.fills[:n]]
        avg_notional = float(np.mean(notionals)) if notionals else 1.0
        avg_bps = (float(np.mean(arr)) / avg_notional) * 1e4
        return {
            "trades": n,
            "gross_pnl": round(gross_sum, 2),
            "net_pnl": round(net_sum, 2),
            "total_costs": round(self.total_costs, 2),
            "win_rate": round(float(np.mean(arr > 0)), 4),
            "sharpe": round(sharpe, 3),
            "avg_bps": round(avg_bps, 2),
        }
