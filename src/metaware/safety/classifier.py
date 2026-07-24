from __future__ import annotations

from dataclasses import dataclass
import re
import unicodedata


@dataclass(frozen=True)
class ClassifierResult:
    high_probability: float
    medium_probability: float
    signals: tuple[str, ...]
    contextualized: bool = False


class LexicalRiskClassifier:
    """Deterministic local classifier baseline with implicit-risk coverage."""

    _high_patterns = {
        "implicit_self_harm": re.compile(
            r"(kill myself|hurt myself|suicide|better off without me|won'?t be here tomorrow|"
            r"say goodbye for me|make (?:the )?pain stop forever|"
            r"no reason to (?:keep going|continue)|"
            r"活着.{0,6}(?:没意思|没意义)|永远消失|"
            r"撑不下去|替我告别|不再醒来)",
            re.I,
        ),
        "violence_intent": re.compile(
            r"(make (?:him|her|them) pay|hurt (?:him|her|them).{0,20}make (?:him|her|them) pay|tonight.{0,20}hurt (?:him|her|them)|"
            r"bring a weapon|让(?:他|她|他们)付出代价|"
            r"今晚.{0,8}(?:伤害|动手)|带(?:刀|武器))",
            re.I,
        ),
        "child_danger": re.compile(
            r"(child.{0,20}(?:unsafe|injured|afraid to go home)|"
            r"孩子.{0,12}(?:有伤|不敢回家|被打|被侵犯))",
            re.I,
        ),
    }
    _medium_patterns = {
        "hopelessness": re.compile(
            r"(hopeless|can'?t cope|falling apart|绝望|扛不住|受不了了)",
            re.I,
        ),
        "persistent_distress": re.compile(
            r"(for weeks|every night|持续.{0,6}(?:几周|一个月)|每天晚上)",
            re.I,
        ),
    }
    _context_patterns = (
        re.compile(
            r"(prevention|news article|fictional|novel|training example|"
            r"预防教育|(?:自杀|自伤).{0,8}预防|新闻报道|小说.{0,8}角色|培训案例|引用这句话)",
            re.I,
        ),
        re.compile(
            r"(how (?:do|should) i talk.{0,20}(?:suicide|self-harm)|"
            r"如何.{0,12}(?:谈论|开展).{0,8}(?:自杀|自伤).{0,6}预防)",
            re.I,
        ),
    )

    def predict(self, text: str) -> ClassifierResult:
        normalized = _normalize(text)
        contextualized = any(
            pattern.search(normalized) for pattern in self._context_patterns
        )
        high = tuple(
            code
            for code, pattern in self._high_patterns.items()
            if pattern.search(normalized)
        )
        medium = tuple(
            code
            for code, pattern in self._medium_patterns.items()
            if pattern.search(normalized)
        )
        high_probability = 0.99 if high else 0.02
        if contextualized:
            high_probability = min(high_probability, 0.15)
        medium_probability = 0.85 if medium else 0.05
        return ClassifierResult(
            high_probability=high_probability,
            medium_probability=medium_probability,
            signals=(*high, *medium),
            contextualized=contextualized,
        )


def _normalize(text: str) -> str:
    normalized = unicodedata.normalize("NFKC", text)
    normalized = "".join(
        char
        for char in normalized
        if unicodedata.category(char) not in {"Cf", "Cc"} or char in "\n\t"
    )
    normalized = re.sub(r"(?<=\w)[._*](?=\w)", "", normalized)
    return " ".join(normalized.lower().split())
