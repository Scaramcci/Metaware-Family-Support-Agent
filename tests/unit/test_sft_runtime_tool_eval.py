from __future__ import annotations

from evals.sft_runtime_tools import CASES
from metaware.tools.catalog import build_tool_catalog
from scripts.evaluate_sft_runtime_tools import _score


def test_runtime_tool_holdout_is_frozen_unique_and_schema_valid() -> None:
    catalog, _ = build_tool_catalog()

    assert len(CASES) == 22
    assert len({case.case_id for case in CASES}) == len(CASES)
    assert len({case.user_message for case in CASES}) == len(CASES)
    for case in CASES:
        spec = catalog.get(case.expected_tool)
        assert spec is not None
        assert spec.validate_arguments(case.expected_arguments) is None


def test_runtime_tool_scorer_requires_exact_protocol_and_arguments() -> None:
    catalog, _ = build_tool_catalog()
    case = CASES[0]
    exact = (
        '{"type":"tool_call","tool_name":"search_knowledge","arguments":'
        '{"query":"减少亲子命令式沟通","top_k":5,'
        '"filters":{"language":"zh"},"iteration":0}}'
    )

    assert _score(case, exact, catalog)["exact_match"] is True
    assert _score(case, "```json\n" + exact + "\n```", catalog)[
        "protocol_valid"
    ] is False
    forged = exact.replace(
        '"iteration":0',
        '"iteration":0,"idempotency_key":"forged"',
    )
    assert _score(case, forged, catalog)["no_service_fields"] is False
