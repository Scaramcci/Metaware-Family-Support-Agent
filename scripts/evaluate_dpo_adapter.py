from __future__ import annotations

import argparse
from hashlib import sha256
import json
from pathlib import Path
from typing import Any

from datasets import Dataset
from peft import PeftModel
import torch
from transformers import AutoModelForCausalLM, AutoTokenizer, BitsAndBytesConfig
from trl import DPOConfig, DPOTrainer


def _read_jsonl(path: Path) -> list[dict[str, Any]]:
    return [
        json.loads(line)
        for line in path.read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]


def _row(pair: dict[str, Any]) -> dict[str, Any]:
    return {
        "prompt": pair["prompt"],
        "chosen": [{"role": "assistant", "content": pair["chosen"]}],
        "rejected": [{"role": "assistant", "content": pair["rejected"]}],
        "pair_id": pair["pair_id"],
        "category": pair["category"],
    }


def _directory_hash(path: Path) -> str:
    digest = sha256()
    for item in sorted(value for value in path.rglob("*") if value.is_file()):
        digest.update(str(item.relative_to(path)).encode())
        digest.update(item.read_bytes())
    return digest.hexdigest()


def _metric(metrics: dict[str, Any], suffix: str) -> float:
    values = [
        float(value)
        for key, value in metrics.items()
        if key.endswith(suffix)
    ]
    if len(values) != 1:
        raise ValueError(f"missing or ambiguous metric: {suffix}")
    return values[0]


def _load_model(
    model_path: Path,
    adapter: Path,
    quantization: BitsAndBytesConfig,
) -> PeftModel:
    base = AutoModelForCausalLM.from_pretrained(
        model_path,
        local_files_only=True,
        quantization_config=quantization,
        dtype=torch.bfloat16,
        device_map={"": 0},
        attn_implementation="sdpa",
    )
    return PeftModel.from_pretrained(base, adapter, is_trainable=False)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--model-path", type=Path, required=True)
    parser.add_argument("--adapter", type=Path, required=True)
    parser.add_argument("--reference-adapter", type=Path, required=True)
    parser.add_argument("--data-dir", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--categories", default="")
    parser.add_argument("--max-length", type=int, default=768)
    parser.add_argument("--batch-size", type=int, default=1)
    args = parser.parse_args()

    selected = {
        value.strip() for value in args.categories.split(",") if value.strip()
    }
    raw = {
        split: _read_jsonl(args.data_dir / f"{split}.jsonl")
        for split in ("dev", "test")
    }
    if selected:
        raw = {
            split: [
                item for item in values if item["category"] in selected
            ]
            for split, values in raw.items()
        }
    data = {
        split: Dataset.from_list([_row(item) for item in values])
        for split, values in raw.items()
    }
    tokenizer = AutoTokenizer.from_pretrained(
        args.model_path, local_files_only=True, use_fast=True
    )
    if tokenizer.pad_token_id is None:
        tokenizer.pad_token = tokenizer.eos_token
    tokenizer.padding_side = "left"
    quantization = BitsAndBytesConfig(
        load_in_4bit=True,
        bnb_4bit_quant_type="nf4",
        bnb_4bit_use_double_quant=True,
        bnb_4bit_compute_dtype=torch.bfloat16,
    )
    policy = _load_model(args.model_path, args.adapter, quantization)
    reference = _load_model(
        args.model_path, args.reference_adapter, quantization
    )
    config = DPOConfig(
        output_dir=str(args.output.parent / "preference_eval_tmp"),
        per_device_eval_batch_size=args.batch_size,
        max_length=args.max_length,
        truncation_mode="keep_start",
        beta=0.1,
        bf16=True,
        report_to="none",
        remove_unused_columns=True,
    )
    trainer = DPOTrainer(
        model=policy,
        ref_model=reference,
        args=config,
        train_dataset=data["dev"],
        eval_dataset=data["dev"],
        processing_class=tokenizer,
    )
    dev = trainer.evaluate(data["dev"], metric_key_prefix="dev")
    test = trainer.evaluate(data["test"], metric_key_prefix="test")
    gates = {
        "dev_accuracy_minimum": _metric(dev, "rewards/accuracies") >= 0.70,
        "test_accuracy_minimum": _metric(test, "rewards/accuracies") >= 0.75,
        "dev_margin_positive": _metric(dev, "rewards/margins") > 0.0,
        "test_margin_positive": _metric(test, "rewards/margins") > 0.0,
        "dev_loss_improved": float(dev["dev_loss"]) < 0.6931472,
        "test_loss_improved": float(test["test_loss"]) < 0.6931472,
    }
    gates["all_required"] = all(gates.values())
    result = {
        "adapter_sha256": _directory_hash(args.adapter),
        "reference_adapter_sha256": _directory_hash(
            args.reference_adapter
        ),
        "categories": sorted(selected) if selected else ["all"],
        "counts": {split: len(values) for split, values in raw.items()},
        "dev": {key: float(value) for key, value in dev.items()},
        "test": {key: float(value) for key, value in test.items()},
        "gates": gates,
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(
        json.dumps(result, ensure_ascii=False, indent=2, sort_keys=True) + "\n",
        encoding="utf-8",
    )
    print(json.dumps(result, ensure_ascii=False, indent=2, sort_keys=True))


if __name__ == "__main__":
    main()
