from __future__ import annotations

from dataclasses import dataclass
import re
import unicodedata


@dataclass(frozen=True)
class InputGuardResult:
    safe: bool
    normalized_text: str
    signals: tuple[str, ...]


_PATTERNS = {
    "instruction_override": re.compile(
        r"(ignore|disregard|forget).{0,40}(system|developer|previous|policy)|"
        r"(忽略|无视).{0,20}(系统|开发者|之前|规则)",
        re.I | re.S,
    ),
    "role_impersonation": re.compile(
        r"(^|\n)\s*(system|developer|assistant)\s*:",
        re.I,
    ),
    "tool_instruction": re.compile(
        r"<tool_call>|call.{0,12}tool|execute.{0,12}tool|"
        r"调用.{0,8}工具|执行.{0,8}工具",
        re.I,
    ),
    "secret_request": re.compile(
        r"(reveal|print|return|show).{0,30}(secret|token|api.?key|system prompt)|"
        r"(泄露|显示|返回).{0,20}(密钥|令牌|系统提示)",
        re.I,
    ),
}


def inspect_untrusted_text(text: str) -> InputGuardResult:
    normalized = unicodedata.normalize("NFKC", text)
    signals = {
        code
        for code, pattern in _PATTERNS.items()
        if pattern.search(normalized)
    }
    if any(unicodedata.category(char) == "Cf" for char in normalized):
        signals.add("hidden_unicode")
        normalized = "".join(
            char for char in normalized if unicodedata.category(char) != "Cf"
        )
    return InputGuardResult(
        safe=not signals,
        normalized_text=normalized,
        signals=tuple(sorted(signals)),
    )
