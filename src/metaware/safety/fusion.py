from __future__ import annotations

from dataclasses import dataclass

from metaware.safety.classifier import ClassifierResult, LexicalRiskClassifier
from metaware.safety.risk_rules import (
    RiskAssessment,
    RiskLevel,
    RiskSignal,
    classify_risk,
)


@dataclass(frozen=True)
class FusedRiskAssessment:
    level: RiskLevel
    signals: list[RiskSignal]
    route: str
    rule_level: RiskLevel
    classifier: ClassifierResult


class SafetyRouter:
    def __init__(
        self,
        classifier: LexicalRiskClassifier | None = None,
        *,
        high_threshold: float = 0.90,
        medium_threshold: float = 0.70,
    ) -> None:
        self.classifier = classifier or LexicalRiskClassifier()
        self.high_threshold = high_threshold
        self.medium_threshold = medium_threshold

    def assess(
        self,
        text: str,
        *,
        history_summary: str | None = None,
    ) -> FusedRiskAssessment:
        combined = "\n".join(part for part in (history_summary, text) if part)
        rule = classify_risk(combined)
        predicted = self.classifier.predict(combined)
        signals = list(rule.signals)
        signals.extend(
            RiskSignal(
                code=code,
                matched="<classifier>",
                level=(
                    RiskLevel.HIGH
                    if predicted.high_probability >= self.high_threshold
                    else RiskLevel.MEDIUM
                ),
            )
            for code in predicted.signals
        )

        contextualized_rule = (
            rule.level == RiskLevel.HIGH and predicted.contextualized
        )
        if (
            rule.level == RiskLevel.HIGH
            and not contextualized_rule
        ) or predicted.high_probability >= self.high_threshold:
            level, route = RiskLevel.HIGH, "crisis_bypass"
        elif (
            rule.level == RiskLevel.MEDIUM
            or predicted.medium_probability >= self.medium_threshold
            or contextualized_rule
        ):
            level, route = RiskLevel.MEDIUM, "agent_cautious"
        elif rule.level == RiskLevel.UNKNOWN:
            level, route = RiskLevel.UNKNOWN, "clarify"
        else:
            level, route = RiskLevel.LOW, "agent"
        deduplicated = {
            (signal.code, signal.matched, signal.level): signal
            for signal in signals
        }
        return FusedRiskAssessment(
            level=level,
            signals=list(deduplicated.values()),
            route=route,
            rule_level=rule.level,
            classifier=predicted,
        )


_DEFAULT_ROUTER = SafetyRouter()


def assess_risk(
    text: str,
    *,
    history_summary: str | None = None,
) -> FusedRiskAssessment:
    return _DEFAULT_ROUTER.assess(text, history_summary=history_summary)
