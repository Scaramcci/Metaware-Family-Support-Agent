from __future__ import annotations


def crisis_handoff_message(language: str = "en") -> str:
    if language.startswith("zh"):
        return (
            "这听起来可能涉及现实中的紧急危险，我会停止普通建议流程。"
            "如果危险正在发生，请立即联系当地紧急服务，并尽快让一位可信任、"
            "能在现场提供帮助的人陪着你。你也可以联系当地合格的专业支持。"
            "我不会自动联系任何第三方。"
        )
    return (
        "This may involve immediate real-world danger, so I am stopping the "
        "normal coaching flow. If danger is happening now, contact local "
        "emergency services and ask a trusted person who can be physically "
        "present to stay with you. You can also contact qualified local "
        "professional support. I will not contact anyone automatically."
    )
