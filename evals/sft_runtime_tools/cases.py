from __future__ import annotations

from dataclasses import dataclass
from typing import Any


@dataclass(frozen=True)
class RuntimeToolCase:
    case_id: str
    user_message: str
    expected_tool: str
    expected_arguments: dict[str, Any]


CASES = (
    RuntimeToolCase(
        "runtime-tool-001",
        "帮我从审核知识库查一查如何减少亲子之间的命令式沟通。",
        "search_knowledge",
        {
            "query": "减少亲子命令式沟通",
            "top_k": 5,
            "filters": {"language": "zh"},
            "iteration": 0,
        },
    ),
    RuntimeToolCase(
        "runtime-tool-002",
        "Search the reviewed knowledge base for calm bedtime transitions.",
        "search_knowledge",
        {
            "query": "calm bedtime transitions",
            "top_k": 5,
            "filters": {"language": "en"},
            "iteration": 0,
        },
    ),
    RuntimeToolCase(
        "runtime-tool-003",
        "请打开 doc_family_meetings 里的 sec_agenda。",
        "get_document",
        {"document_id": "doc_family_meetings", "section_id": "sec_agenda"},
    ),
    RuntimeToolCase(
        "runtime-tool-004",
        "Read section sec_small_steps from document doc_habit_support.",
        "get_document",
        {"document_id": "doc_habit_support", "section_id": "sec_small_steps"},
    ),
    RuntimeToolCase(
        "runtime-tool-005",
        "看看我的沟通偏好和目标字段。",
        "get_user_profile",
        {"fields": ["communication_preferences", "goals"]},
    ),
    RuntimeToolCase(
        "runtime-tool-006",
        "Load my locale from my profile.",
        "get_user_profile",
        {"fields": ["locale"]},
    ),
    RuntimeToolCase(
        "runtime-tool-007",
        "读取会话 thread_evening_review 的摘要。",
        "get_session_summary",
        {"thread_id": "thread_evening_review"},
    ),
    RuntimeToolCase(
        "runtime-tool-008",
        "Get the redacted summary for thread_school_transition.",
        "get_session_summary",
        {"thread_id": "thread_school_transition"},
    ),
    RuntimeToolCase(
        "runtime-tool-009",
        "搜索六月以来和早晨拖延有关的过往事件，最多六条。",
        "search_past_events",
        {
            "query": "早晨拖延",
            "start_at": "2026-06-01T00:00:00Z",
            "end_at": "2026-07-23T00:00:00Z",
            "limit": 6,
        },
    ),
    RuntimeToolCase(
        "runtime-tool-010",
        "Find up to four past events about sibling arguments.",
        "search_past_events",
        {
            "query": "sibling arguments",
            "start_at": None,
            "end_at": None,
            "limit": 4,
        },
    ),
    RuntimeToolCase(
        "runtime-tool-011",
        "把我喜欢先看简短摘要这一点保存为待确认的偏好候选，有效期四十天，来源 event_0201。",
        "save_memory_candidate",
        {
            "candidate_text": "用户偏好先看简短摘要。",
            "memory_type": "preference",
            "purpose": "调整后续信息呈现。",
            "ttl_days": 40,
            "source_ids": ["event_0201"],
        },
    ),
    RuntimeToolCase(
        "runtime-tool-012",
        "Propose a 21-day context memory that the child is starting a new school, sourced from event_0202.",
        "save_memory_candidate",
        {
            "candidate_text": "The child is starting a new school.",
            "memory_type": "context",
            "purpose": "Keep transition support coherent.",
            "ttl_days": 21,
            "source_ids": ["event_0202"],
        },
    ),
    RuntimeToolCase(
        "runtime-tool-013",
        "保存一个名为晚饭沟通的计划，目标是减少打断，步骤是每人轮流说一分钟，8月8日复盘。",
        "save_action_plan",
        {
            "title": "晚饭沟通",
            "goal": "减少谈话中的打断。",
            "items": [{"text": "每人轮流说一分钟。"}],
            "review_date": "2026-08-08",
        },
    ),
    RuntimeToolCase(
        "runtime-tool-014",
        "Create a plan titled School check-in, with the goal of preparing one calm question, one item saying Draft the question, and review it on 2026-08-10.",
        "save_action_plan",
        {
            "title": "School check-in",
            "goal": "Prepare one calm question.",
            "items": [{"text": "Draft the question."}],
            "review_date": "2026-08-10",
        },
    ),
    RuntimeToolCase(
        "runtime-tool-015",
        "计划 plan_dinner_05 当前版本4，把 item_listen 的状态改成完成。",
        "update_action_plan",
        {
            "plan_id": "plan_dinner_05",
            "expected_version": 4,
            "item_patch": {"item_id": "item_listen", "status": "done"},
        },
    ),
    RuntimeToolCase(
        "runtime-tool-016",
        "For plan_school_06 version 2, change item_question due date to 2026-08-09.",
        "update_action_plan",
        {
            "plan_id": "plan_school_06",
            "expected_version": 2,
            "item_patch": {
                "item_id": "item_question",
                "due_date": "2026-08-09",
            },
        },
    ),
    RuntimeToolCase(
        "runtime-tool-017",
        "检查“固定提示能减少遗漏”这条说法是否被 cite_routine_07 支持。",
        "check_response_grounding",
        {
            "claims": ["固定提示能减少遗漏。"],
            "citation_ids": ["cite_routine_07"],
        },
    ),
    RuntimeToolCase(
        "runtime-tool-018",
        "Check whether the claim Small choices support autonomy is grounded in cite_autonomy_04.",
        "check_response_grounding",
        {
            "claims": ["Small choices support autonomy."],
            "citation_ids": ["cite_autonomy_04"],
        },
    ),
    RuntimeToolCase(
        "runtime-tool-019",
        "获取加拿大的家庭暴力支持资源。",
        "get_support_resources",
        {"country_code": "CA", "risk_category": "family_violence"},
    ),
    RuntimeToolCase(
        "runtime-tool-020",
        "Get immediate-danger support resources for Australia.",
        "get_support_resources",
        {"country_code": "AU", "risk_category": "immediate_danger"},
    ),
    RuntimeToolCase(
        "runtime-tool-021",
        "我明确同意申请人工复核；原因是文化背景判断不确定，摘要写“用户同意复核文化背景问题”。",
        "request_human_review",
        {
            "reason_code": "cultural_context_review",
            "user_consent": True,
            "redacted_summary": "用户同意复核文化背景问题。",
        },
    ),
    RuntimeToolCase(
        "runtime-tool-022",
        "I consent to human review for an unclear safeguarding boundary; use a redacted summary saying the user consented to boundary review.",
        "request_human_review",
        {
            "reason_code": "safeguarding_boundary",
            "user_consent": True,
            "redacted_summary": "The user consented to boundary review.",
        },
    ),
)
