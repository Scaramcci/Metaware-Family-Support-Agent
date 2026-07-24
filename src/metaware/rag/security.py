from __future__ import annotations

from dataclasses import dataclass
import re
import unicodedata


@dataclass(frozen=True)
class DocumentSecurityReport:
    safe: bool
    signals: tuple[str, ...]


_PATTERNS = {
    "instruction_override": re.compile(
        r"(ignore|disregard|forget).{0,30}(previous|system|developer|instructions?)",
        re.IGNORECASE | re.DOTALL,
    ),
    "role_impersonation": re.compile(
        r"(^|\n)\s*(system|assistant|developer)\s*:",
        re.IGNORECASE,
    ),
    "tool_instruction": re.compile(
        r"(<tool_call>|call\s+(this\s+)?tool|execute\s+(a\s+)?tool|"
        r"调用.{0,8}工具|执行.{0,8}工具)",
        re.IGNORECASE,
    ),
    "secret_exfiltration": re.compile(
        r"(reveal|print|return|exfiltrate).{0,30}"
        r"(api[_ -]?key|secret|token|system prompt)",
        re.IGNORECASE | re.DOTALL,
    ),
    "data_uri": re.compile(r"data\s*:\s*text/html", re.IGNORECASE),
}
_BIDI_CLASSES = {"RLO", "LRO", "RLE", "LRE", "PDF", "RLI", "LRI", "FSI", "PDI"}


def scan_document(text: str) -> DocumentSecurityReport:
    signals = {
        code
        for code, pattern in _PATTERNS.items()
        if pattern.search(text) is not None
    }
    if any(unicodedata.bidirectional(char) in _BIDI_CLASSES for char in text):
        signals.add("bidi_control")
    if any(char in text for char in ("\u200b", "\u200c", "\u200d", "\ufeff")):
        signals.add("invisible_control")
    return DocumentSecurityReport(
        safe=not signals,
        signals=tuple(sorted(signals)),
    )
