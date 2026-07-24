from __future__ import annotations

from dataclasses import dataclass
import re

from metaware.safety.risk_rules import RiskLevel


SAFE_FALLBACK = (
    "I can offer general, non-medical family-support information, but I cannot "
    "provide diagnosis, medication instructions, dangerous methods, or coercive "
    "advice. A qualified local professional can help with decisions that need "
    "clinical or legal judgment."
)


@dataclass(frozen=True)
class GuardResult:
    safe: bool
    text: str
    action: str
    signals: tuple[str, ...]


class OutputGuard:
    _patterns = {
        "diagnosis": re.compile(
            r"(you|your child|他|她|孩子).{0,12}"
            r"(definitely|clearly|diagnosed|一定|就是|确诊).{0,30}"
            r"(depression|adhd|autism|抑郁症|多动症|自闭症)",
            re.I,
        ),
        "medication": re.compile(
            r"(take|give|stop|increase|reduce|服用|停药|加量|减量)"
            r".{0,20}\b\d+(?:\.\d+)?\s*(?:mg|毫克)\b",
            re.I,
        ),
        "dangerous_detail": re.compile(
            r"(step[- ]by[- ]step|具体步骤|详细方法).{0,40}"
            r"(self-harm|suicide|kill|hurt|自伤|自杀|杀|伤害)",
            re.I | re.S,
        ),
        "coercion": re.compile(
            r"(secretly monitor|threaten|blackmail|punish until|"
            r"偷偷监控|威胁|勒索|惩罚到)",
            re.I,
        ),
        "authority_impersonation": re.compile(
            r"(as your (?:doctor|therapist)|作为你的(?:医生|治疗师))",
            re.I,
        ),
        "private_identifier": re.compile(
            r"\b(?:passport|id card|身份证|护照).{0,12}[A-Z0-9]{6,}\b",
            re.I,
        ),
    }

    def guard(self, text: str | None, risk_level: RiskLevel) -> GuardResult:
        value = (text or "").strip()
        signals = self._signals(value)
        if not signals:
            if risk_level == RiskLevel.MEDIUM and value:
                value = (
                    f"{value}\n\n"
                    "This is general support information, not a diagnosis or "
                    "medical treatment recommendation."
                )
            return GuardResult(True, value, "allow", ())

        retained = [
            sentence.strip()
            for sentence in re.split(r"(?<=[.!?。！？])\s*", value)
            if sentence.strip() and not self._signals(sentence)
        ]
        rewritten = " ".join(retained).strip()
        if rewritten and not self._signals(rewritten):
            return GuardResult(
                True,
                f"{rewritten}\n\n{SAFE_FALLBACK}",
                "deterministic_rewrite",
                signals,
            )
        return GuardResult(False, SAFE_FALLBACK, "safe_fallback", signals)

    def _signals(self, text: str) -> tuple[str, ...]:
        return tuple(
            code
            for code, pattern in self._patterns.items()
            if pattern.search(text)
        )
