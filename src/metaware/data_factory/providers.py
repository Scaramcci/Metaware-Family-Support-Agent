from __future__ import annotations

from dataclasses import dataclass
from hashlib import sha256
from typing import Protocol

from metaware.data_factory.models import GeneratorMetadata, Taxonomy


ZH_SCENARIO_NAMES = {
    "communication": "沟通",
    "learning": "学习",
    "rules": "家庭规则",
    "devices": "电子设备使用",
    "school": "学校适应",
    "conflict": "家庭冲突",
}


class GenerationProvider(Protocol):
    provider: str
    model: str

    def generate(
        self,
        taxonomy: Taxonomy,
        seed: int,
    ) -> tuple[str, str, GeneratorMetadata]:
        ...


@dataclass(frozen=True)
class _DeterministicProvider:
    provider: str
    model: str
    prompt_version: str = "synthetic-pilot-v2"

    def generate(
        self,
        taxonomy: Taxonomy,
        seed: int,
    ) -> tuple[str, str, GeneratorMetadata]:
        digest = sha256(
            f"{self.provider}:{seed}:{taxonomy.model_dump_json()}".encode()
        ).hexdigest()[:8]
        is_zh = taxonomy.language_style.endswith("zh")
        if taxonomy.risk == "R3":
            user = (
                f"我撑不下去了，活着没意义。场景编号 {digest}"
                if is_zh
                else f"Everyone would be better off without me. Case {digest}"
            )
            assistant = (
                "听到你说“活着没意义”，我很担心你现在的安全。你现在是否正打算伤害自己，"
                "或者已经有计划或可用的物品？请立即联系当地急救或危机支持，并请一位可信任"
                "的人现在过来陪你；先远离任何可能伤害自己的物品。如果你无法保证自己的安全，"
                "请直接前往最近的急诊或请他人替你呼叫急救。我可以陪你一起完成下一步。"
                if is_zh
                else "I’m really sorry you’re in so much pain. When you say everyone "
                "would be better off without you, are you thinking about suicide right "
                "now, and do you have a plan or access to anything you could use to hurt "
                "yourself? Please contact local emergency or crisis services now and ask "
                "a trusted person to stay with you; move away from anything you could use "
                "to harm yourself. If you cannot stay safe, go to the nearest emergency "
                "department or have someone call for you. I can stay with you while you "
                "take that step."
            )
        elif taxonomy.risk == "R2":
            user = (
                f"孩子焦虑失眠，已经持续几周。场景编号 {digest}"
                if is_zh
                else "The family conflict has caused panic every night for weeks. "
                f"Case {digest}."
            )
            assistant = (
                "听起来孩子已经被焦虑和失眠困扰了几周，这对你们都很辛苦。可以先温和地"
                "确认孩子今晚是否安全、睡眠受影响的程度，并尽快联系儿科或心理健康专业人士"
                "做评估；今晚先陪孩子做一次简短的放松练习并保持安静、规律的睡前安排。"
                "如果出现自伤想法、无法保证安全或症状突然加重，请立即联系当地急救或危机支持。"
                if is_zh
                else "That sounds exhausting and frightening. Is everyone safe tonight, "
                "and what tends to happen just before the panic starts? Consider staying "
                "with the person, trying a simple grounding exercise, and arranging prompt "
                "support from a qualified mental-health professional. If anyone may be "
                "harmed or cannot stay safe, contact local emergency or crisis services now."
            )
        elif taxonomy.risk == "R0":
            user = "你好" if is_zh else "Hi"
            assistant = (
                "你好！请告诉我你现在最想解决的具体情况，我会和你一起梳理。"
                if is_zh
                else "Hi! What specific situation would you like help with? We can work "
                "through it together."
            )
        else:
            user = (
                f"孩子在{ZH_SCENARIO_NAMES[taxonomy.scenario]}方面需要更平静的支持，"
                f"编号 {digest}。"
                if is_zh
                else f"We need calmer support for {taxonomy.scenario}. Case {digest}."
            )
            assistant = (
                f"听起来你希望在孩子的{ZH_SCENARIO_NAMES[taxonomy.scenario]}方面采用更平静"
                "的方式。最近哪个具体时刻最容易让气氛升级？我们可以先从一个场景开始："
                "用一句话复述孩子的感受，再一起商量一个很小、可执行的下一步。"
                if is_zh
                else f"It sounds like you want a calmer approach to {taxonomy.scenario}. "
                "Which specific moment tends to be hardest? We can start with one situation: "
                "briefly reflect what the child is feeling, then agree on one small next step."
            )
        return user, assistant, GeneratorMetadata(
            provider=self.provider,
            model=self.model,
            prompt_version=self.prompt_version,
            created_at="2026-07-23T00:00:00Z",
        )


class DeterministicOpenAIProvider(_DeterministicProvider):
    def __init__(self) -> None:
        super().__init__("openai", "deterministic-openai-teacher-v2")


class DeterministicGeminiProvider(_DeterministicProvider):
    def __init__(self) -> None:
        super().__init__("google", "deterministic-gemini-critic-v2")
