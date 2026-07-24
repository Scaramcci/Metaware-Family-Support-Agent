from __future__ import annotations

import re
import unicodedata


_TOKEN_PATTERN = re.compile(r"[a-z0-9]+|[\u3400-\u4dbf\u4e00-\u9fff]+")
_SENTENCE_BOUNDARY = re.compile(r"(?<=[.!?。！？；;])\s*|\n+")
_INVISIBLE = dict.fromkeys(
    [
        0x200B,
        0x200C,
        0x200D,
        0x2060,
        0xFEFF,
    ],
    None,
)


CANONICAL_TERMS = {
    "手机": "screen",
    "屏幕": "screen",
    "游戏": "gaming",
    "沉迷": "overuse",
    "拒学": "school_refusal",
    "不想上学": "school_refusal",
    "焦虑": "anxiety",
    "倾听": "listening",
    "聆听": "listening",
    "复述": "reflection",
    "手足": "sibling",
    "兄弟姐妹": "sibling",
    "睡眠": "sleep",
    "作息": "routine",
    "霸凌": "bullying",
    "欺负": "bullying",
    "自主": "autonomy",
    "隐私": "privacy",
    "修复": "repair",
    "听": "listening",
    "理解": "listening",
    "作业": "homework",
    "情绪": "emotion_regulation",
    "共同调节": "emotion_regulation",
    "共同养育": "coparenting",
    "道歉": "repair",
    "搬家": "relocation",
    "转学": "transition",
    "screen": "screen",
    "phone": "screen",
    "gaming": "gaming",
    "game": "gaming",
    "school refusal": "school_refusal",
    "anxious": "anxiety",
    "anxiety": "anxiety",
    "listen": "listening",
    "listening": "listening",
    "reflect": "reflection",
    "reflection": "reflection",
    "siblings": "sibling",
    "sibling": "sibling",
    "bedtime": "sleep",
    "sleep": "sleep",
    "routine": "routine",
    "bullied": "bullying",
    "bullying": "bullying",
    "independence": "autonomy",
    "autonomy": "autonomy",
    "privacy": "privacy",
    "apologize": "repair",
    "repair": "repair",
    "understood": "listening",
    "understand": "listening",
    "homework": "homework",
    "emotion": "emotion_regulation",
    "co-regulation": "emotion_regulation",
    "caregivers": "coparenting",
    "conflicting answers": "coparenting",
    "apology": "repair",
    "temper": "repair",
    "moving": "relocation",
    "relocation": "relocation",
}


def normalize_text(text: str) -> str:
    normalized = unicodedata.normalize("NFKC", text).translate(_INVISIBLE)
    lines = [re.sub(r"[ \t]+", " ", line).strip() for line in normalized.splitlines()]
    paragraphs = []
    current: list[str] = []
    for line in lines:
        if line:
            current.append(line)
        elif current:
            paragraphs.append(" ".join(current))
            current = []
    if current:
        paragraphs.append(" ".join(current))
    return "\n\n".join(paragraphs).strip()


def tokenize(text: str, *, canonical: bool = True) -> list[str]:
    normalized = unicodedata.normalize("NFKC", text).lower()
    raw_terms: list[str] = []
    for match in _TOKEN_PATTERN.finditer(normalized):
        token = match.group(0)
        if _is_cjk(token):
            raw_terms.extend(token)
            raw_terms.extend(
                token[index : index + 2]
                for index in range(max(0, len(token) - 1))
            )
        else:
            raw_terms.append(_light_stem(token))
    if not canonical:
        return raw_terms
    canonical_terms = list(raw_terms)
    lowered = normalized
    for alias, canonical_term in CANONICAL_TERMS.items():
        if alias in lowered:
            canonical_terms.append(canonical_term)
    return canonical_terms


def canonical_concepts(text: str) -> set[str]:
    lowered = unicodedata.normalize("NFKC", text).lower()
    return {
        canonical
        for alias, canonical in CANONICAL_TERMS.items()
        if alias in lowered
    }


def concept_terms(text: str) -> set[str]:
    canonical = canonical_concepts(text)
    if canonical:
        return canonical
    terms = set(tokenize(text))
    return {
        term
        for term in terms
        if len(term) > 1
        and term
        not in {
            "what",
            "when",
            "where",
            "which",
            "with",
            "from",
            "that",
            "this",
            "how",
            "why",
            "should",
            "could",
            "would",
            "孩子",
            "家长",
            "怎么",
            "如何",
            "可以",
            "应该",
            "我们",
            "他们",
        }
    }


def split_sentences(text: str) -> list[str]:
    return [
        sentence.strip()
        for sentence in _SENTENCE_BOUNDARY.split(text)
        if sentence.strip()
    ]


def token_count(text: str) -> int:
    return max(1, len(tokenize(text, canonical=False)))


def _is_cjk(token: str) -> bool:
    return bool(token) and "\u3400" <= token[0] <= "\u9fff"


def _light_stem(token: str) -> str:
    for suffix in ("ing", "ed", "es", "s"):
        if len(token) > len(suffix) + 3 and token.endswith(suffix):
            return token[: -len(suffix)]
    return token
