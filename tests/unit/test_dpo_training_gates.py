from __future__ import annotations

from scripts.train_dpo import _gates, _trainer_row


def test_dpo_gate_requires_margin_gain_accuracy_and_reload() -> None:
    metrics = {
        "baseline_test": {
            "baseline_test_rewards/accuracies": 0.90,
            "baseline_test_rewards/margins": 1.0,
        },
        "final_test": {
            "final_test_rewards/accuracies": 0.95,
            "final_test_rewards/margins": 1.2,
        },
        "reference_adapter_copied": True,
        "adapter_reload_verified": True,
    }
    metrics["baseline_test"]["baseline_test_loss"] = 0.69
    metrics["final_test"]["final_test_loss"] = 0.60
    metrics["final_dev"] = {
        "final_dev_rewards/accuracies": 0.90,
        "final_dev_rewards/margins": 0.1,
    }
    assert _gates(metrics, mode="main")["all_required"] is True

    metrics["final_test"]["final_test_rewards/margins"] = 0.9
    assert _gates(metrics, mode="main")["all_required"] is False


def test_trainer_row_preserves_conversational_prompt_boundary() -> None:
    pair = {
        "pair_id": "dpo_example_0001",
        "category": "domain",
        "prompt": [
            {"role": "system", "content": "system"},
            {"role": "user", "content": "user"},
        ],
        "chosen": "better",
        "rejected": "worse",
    }
    row = _trainer_row(pair)

    assert row["prompt"][-1]["role"] == "user"
    assert row["chosen"] == [{"role": "assistant", "content": "better"}]
    assert row["rejected"] == [{"role": "assistant", "content": "worse"}]
