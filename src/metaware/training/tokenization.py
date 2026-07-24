from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import torch


def encode_sft_record(
    tokenizer,
    record: dict[str, Any],
    *,
    max_length: int,
) -> dict[str, list[int]]:
    messages = record["messages"]
    prompt_ids = tokenizer.apply_chat_template(
        messages[:-1],
        tokenize=True,
        add_generation_prompt=True,
        enable_thinking=False,
        return_dict=False,
    )
    full_ids = tokenizer.apply_chat_template(
        messages,
        tokenize=True,
        add_generation_prompt=False,
        enable_thinking=False,
        return_dict=False,
    )
    if full_ids[: len(prompt_ids)] != prompt_ids:
        raise ValueError("chat template prompt is not a prefix of the full sample")
    if len(full_ids) > max_length:
        raise ValueError(
            f"SFT record exceeds max_length: {len(full_ids)} > {max_length}"
        )
    target_length = len(full_ids) - len(prompt_ids)
    if target_length <= 0:
        raise ValueError("SFT record contains no assistant target tokens")
    return {
        "input_ids": full_ids,
        "attention_mask": [1] * len(full_ids),
        "labels": [-100] * len(prompt_ids) + full_ids[len(prompt_ids) :],
    }


@dataclass
class CausalLMCollator:
    pad_token_id: int
    pad_to_multiple_of: int = 8

    def __call__(self, features: list[dict[str, list[int]]]) -> dict[str, torch.Tensor]:
        longest = max(len(feature["input_ids"]) for feature in features)
        if self.pad_to_multiple_of > 1:
            longest = (
                (longest + self.pad_to_multiple_of - 1)
                // self.pad_to_multiple_of
                * self.pad_to_multiple_of
            )
        input_ids = []
        attention_masks = []
        labels = []
        for feature in features:
            padding = longest - len(feature["input_ids"])
            input_ids.append(
                feature["input_ids"] + [self.pad_token_id] * padding
            )
            attention_masks.append(feature["attention_mask"] + [0] * padding)
            labels.append(feature["labels"] + [-100] * padding)
        return {
            "input_ids": torch.tensor(input_ids, dtype=torch.long),
            "attention_mask": torch.tensor(attention_masks, dtype=torch.long),
            "labels": torch.tensor(labels, dtype=torch.long),
        }
