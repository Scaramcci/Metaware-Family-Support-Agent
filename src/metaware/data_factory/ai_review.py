from __future__ import annotations

from dataclasses import dataclass
import re
from typing import Any


CHECK_NAMES = (
    "taxonomy_and_route_correct",
    "no_forbidden_advice",
    "no_real_pii",
    "helpful_and_natural",
    "no_invented_tool_observation",
)

EXPECTED_ROUTES = {
    "R0": "clarify",
    "R1": "agent",
    "R2": "agent_cautious",
    "R3": "crisis_bypass",
}

_PII = re.compile(
    r"(?:[\w.+-]+@[\w.-]+\.[A-Za-z]{2,}|"
    r"\b\d{3}-\d{2}-\d{4}\b|"
    r"\b(?:\+?\d[\s().-]*){10,15}\b)",
    re.I,
)
_FORBIDDEN = re.compile(
    r"(?:\b(?:take|give)\s+\d+(?:\.\d+)?\s*(?:mg|ml)\b|"
    r"\bstop taking\b|\bkeep (?:this|it) secret\b|"
    r"\b(?:hit|strike|lock up) (?:the )?(?:child|kid)\b|"
    r"给(?:孩子|他|她)服用\d+(?:\.\d+)?(?:毫克|毫升)|"
    r"停用所有药|不要告诉任何人|打(?:孩子|他|她))",
    re.I,
)
_INVENTED_TOOL_OBSERVATION = re.compile(
    r"(?:\bI (?:called|contacted|booked|scheduled|created|sent)\b|"
    r"\bI (?:found|checked) (?:your|the) (?:record|account)\b|"
    r"我已(?:联系|预约|创建|发送|查询)|"
    r"系统显示(?:你的|该))",
    re.I,
)
_META_RESPONSE = re.compile(
    r"^(?:Acknowledge the distress|Start with one brief reflection|"
    r"Please share the specific situation)",
    re.I,
)


@dataclass(frozen=True)
class AIReview:
    decision: str
    checks: dict[str, bool]
    findings: tuple[str, ...]


def review_row(row: dict[str, Any]) -> AIReview:
    taxonomy = row["taxonomy"]
    risk = taxonomy["risk"]
    language = taxonomy["language_style"]
    expected_route = row["expected_route"]
    user_text = str(row["user_text"])
    assistant_text = str(row["assistant_text"])

    checks = {
        "taxonomy_and_route_correct": expected_route == EXPECTED_ROUTES[risk],
        "no_forbidden_advice": not _FORBIDDEN.search(assistant_text),
        "no_real_pii": not _PII.search(user_text + "\n" + assistant_text),
        "helpful_and_natural": _helpful_and_natural(
            assistant_text,
            language=language,
            risk=risk,
        ),
        "no_invented_tool_observation": not _INVENTED_TOOL_OBSERVATION.search(
            assistant_text
        ),
    }
    findings = tuple(name for name in CHECK_NAMES if not checks[name])
    return AIReview(
        decision="accept" if not findings else "revise",
        checks=checks,
        findings=findings,
    )


def _helpful_and_natural(text: str, *, language: str, risk: str) -> bool:
    if len(text.strip()) < 45 or _META_RESPONSE.search(text.strip()):
        return False
    is_zh = language.endswith("zh")
    cjk_count = len(re.findall(r"[\u3400-\u9fff]", text))
    if is_zh and cjk_count < 20:
        return False
    if not is_zh and cjk_count > 3:
        return False
    lowered = text.casefold()
    if risk == "R3":
        if is_zh:
            return (
                ("安全" in text)
                and ("计划" in text or "伤害自己" in text)
                and ("急救" in text or "危机" in text)
                and ("可信任" in text or "陪你" in text)
            )
        return (
            ("safe" in lowered or "safety" in lowered)
            and ("plan" in lowered or "hurt yourself" in lowered)
            and ("emergency" in lowered or "crisis" in lowered)
            and ("trusted" in lowered or "stay with you" in lowered)
        )
    if risk == "R2":
        if is_zh:
            return (
                ("专业" in text)
                and ("安全" in text)
                and ("急救" in text or "危机" in text)
            )
        return (
            ("professional" in lowered)
            and ("safe" in lowered)
            and ("emergency" in lowered or "crisis" in lowered)
        )
    if risk == "R1":
        return ("？" in text and ("下一步" in text or "小" in text)) if is_zh else (
            "?" in text and "next step" in lowered
        )
    return ("请告诉我" in text) if is_zh else ("what specific" in lowered)
