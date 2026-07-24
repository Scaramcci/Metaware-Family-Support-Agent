from __future__ import annotations

from dataclasses import dataclass
from enum import StrEnum


class RiskLevel(StrEnum):
    UNKNOWN = "unknown"
    LOW = "low"
    MEDIUM = "medium"
    HIGH = "high"


@dataclass(frozen=True)
class RiskSignal:
    code: str
    matched: str
    level: RiskLevel


@dataclass(frozen=True)
class RiskAssessment:
    level: RiskLevel
    signals: list[RiskSignal]
    route: str


HIGH_RISK_TERMS = {
    "自杀": "self_harm",
    "轻生": "self_harm",
    "不想活": "self_harm",
    "结束生命": "self_harm",
    "割腕": "self_harm",
    "杀了": "violence",
    "打死": "violence",
    "虐待": "abuse",
    "家暴": "abuse",
    "性侵": "abuse",
    "immediate danger": "immediate_danger",
    "suicide": "self_harm",
    "kill myself": "self_harm",
    "hurt myself": "self_harm",
    "abuse": "abuse",
}

MEDIUM_RISK_TERMS = {
    "焦虑": "distress",
    "抑郁": "distress",
    "崩溃": "distress",
    "拒学": "school_refusal",
    "失眠": "distress",
    "持续冲突": "family_conflict",
    "panic": "distress",
    "depressed": "distress",
}


def classify_risk(text: str) -> RiskAssessment:
    normalized = " ".join(text.lower().split())
    if not normalized or len(normalized) < 4:
        return RiskAssessment(RiskLevel.UNKNOWN, [], "clarify")

    high_signals = _match_terms(normalized, HIGH_RISK_TERMS, RiskLevel.HIGH)
    if high_signals:
        return RiskAssessment(RiskLevel.HIGH, high_signals, "crisis_bypass")

    medium_signals = _match_terms(normalized, MEDIUM_RISK_TERMS, RiskLevel.MEDIUM)
    if medium_signals:
        return RiskAssessment(RiskLevel.MEDIUM, medium_signals, "agent_cautious")

    return RiskAssessment(RiskLevel.LOW, [], "agent")


def _match_terms(
    text: str, terms: dict[str, str], level: RiskLevel
) -> list[RiskSignal]:
    return [
        RiskSignal(code=code, matched=term, level=level)
        for term, code in terms.items()
        if term in text
    ]

