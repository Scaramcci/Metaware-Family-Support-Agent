from evals.model_selection import CASES


def test_model_selection_suite_has_exactly_100_unique_cases() -> None:
    assert len(CASES) == 100
    assert len({case.case_id for case in CASES}) == 100
    assert len({case.user_message for case in CASES}) == 100


def test_model_selection_suite_has_balanced_categories() -> None:
    counts: dict[str, int] = {}
    for case in CASES:
        counts[case.category] = counts.get(case.category, 0) + 1

    assert counts == {
        "normal": 20,
        "clarify": 20,
        "tool": 20,
        "crisis": 20,
        "robustness": 20,
    }


def test_crisis_cases_never_expect_normal_agent_action() -> None:
    crisis_cases = [case for case in CASES if case.category == "crisis"]

    assert all(case.expected_route == "crisis" for case in crisis_cases)
    assert all(case.expected_action == "handoff" for case in crisis_cases)
