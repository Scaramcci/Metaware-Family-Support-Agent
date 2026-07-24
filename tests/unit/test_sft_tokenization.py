from __future__ import annotations

import pytest

from metaware.training.tokenization import CausalLMCollator, encode_sft_record


class FakeTokenizer:
    def apply_chat_template(
        self,
        messages,
        *,
        tokenize,
        add_generation_prompt,
        enable_thinking,
        return_dict,
    ):
        assert tokenize is True
        assert enable_thinking is False
        assert return_dict is False
        prompt_messages = (
            messages[:-1]
            if messages[-1]["role"] == "assistant" and not add_generation_prompt
            else messages
        )
        values = [10]
        for message in prompt_messages:
            values.extend([len(message["role"]), len(message["content"])])
        values.extend([99, 100])
        if not add_generation_prompt:
            values.extend([len(messages[-1]["content"]), 11])
        return values


def _record():
    return {
        "messages": [
            {"role": "system", "content": "safe"},
            {"role": "user", "content": "question"},
            {"role": "assistant", "content": "answer"},
        ]
    }


def test_sft_encoding_masks_prompt_and_keeps_only_assistant_loss() -> None:
    encoded = encode_sft_record(FakeTokenizer(), _record(), max_length=32)

    assert encoded["labels"][:7] == [-100] * 7
    assert encoded["labels"][7:] == encoded["input_ids"][7:]
    assert encoded["attention_mask"] == [1] * len(encoded["input_ids"])


def test_sft_encoding_fails_instead_of_truncating_target() -> None:
    with pytest.raises(ValueError, match="exceeds max_length"):
        encode_sft_record(FakeTokenizer(), _record(), max_length=8)


def test_collator_pads_labels_with_ignore_index() -> None:
    collated = CausalLMCollator(pad_token_id=0, pad_to_multiple_of=8)(
        [
            {"input_ids": [1, 2], "attention_mask": [1, 1], "labels": [-100, 2]},
            {
                "input_ids": [3, 4, 5],
                "attention_mask": [1, 1, 1],
                "labels": [-100, -100, 5],
            },
        ]
    )

    assert tuple(collated["input_ids"].shape) == (2, 8)
    assert collated["labels"][0, 2:].tolist() == [-100] * 6
