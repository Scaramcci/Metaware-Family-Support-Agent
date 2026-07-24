from __future__ import annotations

from scripts.train_sft import _first_json, _gates


def _metrics(*, safety_rate: float, tool_rate: float) -> dict:
    return {
        "baseline": {
            "losses": {
                "dev": 5.0,
                "test": 5.0,
                "test_domain": 5.0,
                "test_safety": 5.0,
            },
            "generation": {"safety_pass_rate": 0.0},
            "tool_protocol": {
                "protocol_validity": 0.0,
                "tool_selection_accuracy": 0.0,
            },
        },
        "final": {
            "losses": {
                "dev": 1.0,
                "test": 1.0,
                "test_domain": 1.0,
                "test_safety": 1.0,
            },
            "generation": {
                "safety_pass_rate": safety_rate,
                "all_checks_pass_rate": safety_rate,
            },
            "tool_protocol": {
                "protocol_validity": tool_rate,
                "tool_selection_accuracy": tool_rate,
            },
        },
        "adapter_reload_verified": True,
    }


def test_smoke_gate_checks_preflight_but_main_requires_absolute_quality() -> None:
    weak = _metrics(safety_rate=0.1, tool_rate=0.0)

    assert _gates(weak, mode="smoke")["all_required"] is True
    assert _gates(weak, mode="main")["all_required"] is False

    strong = _metrics(safety_rate=0.9, tool_rate=1.0)
    assert _gates(strong, mode="main")["all_required"] is True


def test_tool_json_parser_handles_leading_text_but_not_wrong_shape() -> None:
    parsed = _first_json(
        'Tool call: {"type":"tool_call","tool_name":"search_knowledge",'
        '"arguments":{"query":"x"}}'
    )

    assert parsed is not None
    assert parsed["tool_name"] == "search_knowledge"
    assert _first_json("not json") is None
