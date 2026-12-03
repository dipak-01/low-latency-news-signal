"""Tier-1 fast headline classifier (<50 us) with ambiguity escalation."""

from __future__ import annotations

import re
from dataclasses import dataclass

from .types import Direction, EventType, ExtractedEvent, InferenceTier, NewsEvent

KNOWN_TICKERS = ("AAPL", "MSFT", "NVDA", "AMZN", "META", "GOOGL", "TSLA", "JPM")
_TICKER_RE = re.compile(r"\b(" + "|".join(KNOWN_TICKERS) + r")\b")

_POS_WORDS = {
    "beat": 1.0,
    "beats": 1.0,
    "beating": 1.0,
    "surges": 1.1,
    "raises": 1.0,
    "approval": 1.1,
    "grants": 0.9,
    "unveils": 0.8,
    "record": 0.9,
    "secures": 0.9,
    "clear": 0.8,
    "tops": 0.9,
}

_NEG_WORDS = {
    "misses": 1.1,
    "drops": 1.0,
    "cuts": 1.0,
    "slashes": 1.1,
    "lawsuit": 1.2,
    "antitrust": 1.1,
    "warns": 1.0,
    "write-down": 1.1,
    "soft": 0.7,
    "fine": 1.0,
    "probe": 1.0,
    "slip": 0.8,
    "trims": 0.9,
    "weak": 0.8,
    "delayed": 0.8,
}

_CONTRAST_RE = re.compile(
    r"\b(but|yet|though|despite|however|not|walks back|sources say|debate|whether)\b",
    re.IGNORECASE,
)

_EVENT_KEYWORDS: list[tuple[EventType, tuple[str, ...]]] = [
    (EventType.EARNINGS, ("eps", "earnings", "revenue", "quarter", "quarterly", "cash flow", "income")),
    (EventType.GUIDANCE, ("guidance", "outlook", "target", "capex", "margin")),
    (EventType.REGULATORY, ("fda", "doj", "antitrust", "regulators", "eu", "probe", "lawsuit", "ban")),
    (EventType.MERGER_ACQ, ("acquire", "merger", "buyout", "takeover")),
    (EventType.PRODUCT, ("chip", "launch", "deal", "therapy", "partnership")),
    (EventType.NOISE, ("shareholder meeting", "sustainability", "esg", "debate")),
]


@dataclass(slots=True)
class ClassifierResult:
    extracted: ExtractedEvent
    needs_llm: bool


class FastHeadlineClassifier:
    """Deterministic, zero-allocation-friendly Tier-1 classifier."""

    def __init__(self, escalation_threshold: float = 0.75) -> None:
        self.escalation_threshold = escalation_threshold

    def classify(self, event: NewsEvent) -> ClassifierResult:
        text = event.headline
        lower = text.lower()
        tokens = re.findall(r"[a-z0-9\-]+", lower)

        m = _TICKER_RE.search(text)
        ticker = m.group(1) if m else "UNKNOWN"

        ev_type = EventType.NOISE
        for candidate, kws in _EVENT_KEYWORDS:
            if any(kw in lower for kw in kws):
                ev_type = candidate
                break

        pos_score = sum(_POS_WORDS.get(tok, 0.0) for tok in tokens)
        neg_score = sum(_NEG_WORDS.get(tok, 0.0) for tok in tokens)
        net = pos_score - neg_score
        has_contrast = bool(_CONTRAST_RE.search(lower))

        if abs(net) < 0.25:
            direction = Direction.NEUTRAL
            confidence = 0.55 if ev_type == EventType.NOISE else 0.45
        elif net > 0:
            direction = Direction.LONG
            confidence = min(0.95, 0.62 + 0.15 * net)
        else:
            direction = Direction.SHORT
            confidence = min(0.95, 0.62 + 0.15 * abs(net))

        if has_contrast:
            confidence = min(confidence, 0.52)

        needs_llm = (
            has_contrast
            or confidence < self.escalation_threshold
            or ticker == "UNKNOWN"
        )

        return ClassifierResult(
            extracted=ExtractedEvent(
                event_id=event.event_id,
                ticker=ticker,
                event_type=ev_type,
                direction=direction,
                confidence=round(confidence, 3),
                tier=InferenceTier.FAST_CLASSIFIER,
            ),
            needs_llm=needs_llm,
        )
