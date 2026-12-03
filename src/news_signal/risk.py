"""Signal generation and pre-trade risk checks."""

from __future__ import annotations

from dataclasses import dataclass

from .types import Direction, ExtractedEvent, Signal


@dataclass(slots=True)
class RiskConfig:
    min_confidence: float = 0.60
    base_qty: int = 100
    max_abs_position: int = 300
    max_gross_exposure_qty: int = 1500
    cooldown_ns: int = 500_000_000  # 500ms per ticker


class RiskManager:
    """Enforces position limits, confidence gates, and per-ticker cooldowns."""

    def __init__(self, config: RiskConfig | None = None) -> None:
        self.config = config or RiskConfig()
        self.positions: dict[str, int] = {}
        self.last_trade_ns: dict[str, int] = {}

    def evaluate(
        self,
        extracted: ExtractedEvent,
        signal_time_ns: int,
    ) -> Signal:
        if extracted.ticker == "UNKNOWN":
            return self._reject(extracted, signal_time_ns, "unknown_ticker")

        if extracted.direction == Direction.NEUTRAL:
            return self._reject(extracted, signal_time_ns, "neutral_direction")

        if extracted.confidence < self.config.min_confidence:
            return self._reject(extracted, signal_time_ns, "low_confidence")

        last_ns = self.last_trade_ns.get(extracted.ticker)
        if last_ns is not None and (signal_time_ns - last_ns) < self.config.cooldown_ns:
            return self._reject(extracted, signal_time_ns, "cooldown_active")

        cur_pos = self.positions.get(extracted.ticker, 0)
        signed_qty = int(extracted.direction.value) * self.config.base_qty
        new_pos = cur_pos + signed_qty
        if abs(new_pos) > self.config.max_abs_position:
            return self._reject(extracted, signal_time_ns, "max_ticker_position")

        gross_qty = sum(abs(p) for p in self.positions.values()) - abs(cur_pos) + abs(new_pos)
        if gross_qty > self.config.max_gross_exposure_qty:
            return self._reject(extracted, signal_time_ns, "max_gross_exposure")

        self.positions[extracted.ticker] = new_pos
        self.last_trade_ns[extracted.ticker] = signal_time_ns

        return Signal(
            event_id=extracted.event_id,
            ticker=extracted.ticker,
            direction=extracted.direction,
            target_qty=self.config.base_qty,
            confidence=extracted.confidence,
            tier=extracted.tier,
            signal_time_ns=signal_time_ns,
            approved=True,
        )

    def release_position(self, ticker: str, delta_qty: int) -> None:
        """Called when a timed horizon exit flattens a trade."""
        self.positions[ticker] = self.positions.get(ticker, 0) + delta_qty

    @staticmethod
    def _reject(extracted: ExtractedEvent, signal_time_ns: int, reason: str) -> Signal:
        return Signal(
            event_id=extracted.event_id,
            ticker=extracted.ticker,
            direction=extracted.direction,
            target_qty=0,
            confidence=extracted.confidence,
            tier=extracted.tier,
            signal_time_ns=signal_time_ns,
            approved=False,
            reject_reason=reason,
        )
