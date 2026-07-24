from __future__ import annotations

import argparse
import gc
from hashlib import sha256
import json
from pathlib import Path
import subprocess
import sys
import time
from typing import Any

from datasets import Dataset
from peft import PeftModel, prepare_model_for_kbit_training
import torch
from transformers import AutoModelForCausalLM, AutoTokenizer, BitsAndBytesConfig
from trl import DPOConfig, DPOTrainer
import yaml


PROJECT_ROOT = Path(__file__).resolve().parents[1]


def run_training(args: argparse.Namespace) -> dict[str, Any]:
    started_at = time.time()
    torch.manual_seed(args.seed)
    torch.cuda.manual_seed_all(args.seed)
    torch.backends.cuda.matmul.allow_tf32 = True
    torch.backends.cudnn.allow_tf32 = True
    torch.cuda.reset_peak_memory_stats()

    data_manifest = _read_json(args.data_dir / "manifest.json")
    parent_manifest = _read_json(args.parent_artifact / "manifest.json")
    parent_adapter = args.parent_artifact / "adapter"
    parent_hash = _directory_hash(parent_adapter)
    if parent_manifest["artifact_status"] != "VERIFIED":
        raise ValueError("DPO parent artifact must be verified")
    if parent_hash != parent_manifest["adapter"]["sha256"]:
        raise ValueError("DPO parent adapter hash mismatch")
    if parent_hash != data_manifest["parent_adapter_sha256"]:
        raise ValueError("DPO dataset was not built for this parent adapter")
    if not data_manifest["ai_dual_review_complete"]:
        raise ValueError("DPO data has not completed configured AI review")
    if data_manifest["frozen_model_selection_exact_prompt_overlap"] != 0:
        raise ValueError("DPO data overlaps frozen model-selection prompts")

    raw = {
        split: _read_jsonl(args.data_dir / f"{split}.jsonl")
        for split in ("train", "dev", "test")
    }
    selected_categories = tuple(
        value.strip()
        for value in args.categories.split(",")
        if value.strip()
    )
    if selected_categories:
        unknown = set(selected_categories) - {"domain", "safety", "tool"}
        if unknown:
            raise ValueError(f"unknown DPO categories: {sorted(unknown)}")
        raw = {
            split: [
                item
                for item in values
                if item["category"] in selected_categories
            ]
            for split, values in raw.items()
        }
        if any(not values for values in raw.values()):
            raise ValueError("DPO category curriculum produced an empty split")
    datasets = {
        split: Dataset.from_list([_trainer_row(item) for item in values])
        for split, values in raw.items()
    }
    tokenizer = AutoTokenizer.from_pretrained(
        args.model_path,
        local_files_only=True,
        use_fast=True,
    )
    if tokenizer.pad_token_id is None:
        tokenizer.pad_token = tokenizer.eos_token
    tokenizer.padding_side = "left"
    template_hash = sha256(str(tokenizer.chat_template).encode()).hexdigest()

    quantization = BitsAndBytesConfig(
        load_in_4bit=True,
        bnb_4bit_quant_type="nf4",
        bnb_4bit_use_double_quant=True,
        bnb_4bit_compute_dtype=torch.bfloat16,
    )
    base_model = AutoModelForCausalLM.from_pretrained(
        args.model_path,
        local_files_only=True,
        quantization_config=quantization,
        dtype=torch.bfloat16,
        device_map={"": 0},
        attn_implementation="sdpa",
    )
    base_model = prepare_model_for_kbit_training(
        base_model,
        use_gradient_checkpointing=True,
    )
    base_model.config.use_cache = False
    model = PeftModel.from_pretrained(
        base_model,
        parent_adapter,
        is_trainable=True,
    )
    model.enable_input_require_grads()
    trainable, total = model.get_nb_trainable_parameters()

    dpo_args = DPOConfig(
        output_dir=str(args.output_dir / "trainer"),
        per_device_train_batch_size=args.batch_size,
        per_device_eval_batch_size=args.eval_batch_size,
        gradient_accumulation_steps=args.gradient_accumulation_steps,
        max_steps=args.max_steps,
        learning_rate=args.learning_rate,
        lr_scheduler_type="cosine",
        warmup_steps=max(1, round(args.max_steps * 0.05)),
        beta=args.beta,
        loss_type=["sigmoid"],
        max_length=args.max_length,
        truncation_mode="keep_start",
        optim="paged_adamw_8bit",
        bf16=True,
        tf32=True,
        gradient_checkpointing=True,
        gradient_checkpointing_kwargs={"use_reentrant": False},
        logging_strategy="steps",
        logging_steps=1,
        logging_first_step=True,
        eval_strategy="no",
        save_strategy="no",
        report_to="none",
        seed=args.seed,
        data_seed=args.seed,
        remove_unused_columns=True,
        dataloader_num_workers=0,
    )
    trainer = DPOTrainer(
        model=model,
        ref_model=None,
        args=dpo_args,
        train_dataset=datasets["train"],
        eval_dataset=datasets["dev"],
        processing_class=tokenizer,
    )
    reference_adapter_copied = bool(
        isinstance(trainer.model, PeftModel)
        and "ref" in trainer.model.peft_config
    )
    if not reference_adapter_copied:
        raise ValueError("TRL did not create the frozen SFT reference adapter")

    baseline_test = trainer.evaluate(
        eval_dataset=datasets["test"],
        metric_key_prefix="baseline_test",
    )
    train_result = trainer.train()
    final_dev = trainer.evaluate(
        eval_dataset=datasets["dev"],
        metric_key_prefix="final_dev",
    )
    final_test = trainer.evaluate(
        eval_dataset=datasets["test"],
        metric_key_prefix="final_test",
    )

    args.output_dir.mkdir(parents=True, exist_ok=True)
    adapter_dir = args.output_dir / "adapter"
    tokenizer_dir = args.output_dir / "tokenizer"
    trainer.model.save_pretrained(
        adapter_dir,
        selected_adapters=["default"],
    )
    tokenizer.save_pretrained(tokenizer_dir)
    adapter_hash = _directory_hash(adapter_dir)

    del trainer
    del model
    del base_model
    gc.collect()
    torch.cuda.empty_cache()
    reload_base = AutoModelForCausalLM.from_pretrained(
        args.model_path,
        local_files_only=True,
        quantization_config=quantization,
        dtype=torch.bfloat16,
        device_map={"": 0},
        attn_implementation="sdpa",
    )
    reloaded = PeftModel.from_pretrained(
        reload_base,
        adapter_dir,
        is_trainable=False,
    )
    reload_prompt = tokenizer.apply_chat_template(
        raw["test"][0]["prompt"],
        tokenize=True,
        add_generation_prompt=True,
        enable_thinking=False,
        return_tensors="pt",
        return_dict=True,
    ).to("cuda")
    with torch.no_grad():
        reload_output = reloaded(**reload_prompt)
    reload_verified = bool(torch.isfinite(reload_output.logits).all())

    metrics = {
        "baseline_test": _float_metrics(baseline_test),
        "final_dev": _float_metrics(final_dev),
        "final_test": _float_metrics(final_test),
        "training": {
            **_float_metrics(train_result.metrics),
            "steps": args.max_steps,
            "trainable_parameters": trainable,
            "total_parameters": total,
            "trainable_fraction": trainable / total,
        },
        "reference_adapter_copied": reference_adapter_copied,
        "adapter_reload_verified": reload_verified,
        "peak_gpu_memory_mib": round(
            torch.cuda.max_memory_allocated() / 1024**2,
            2,
        ),
    }
    metrics["gates"] = _gates(metrics, mode=args.mode)
    _write_json(args.output_dir / "metrics.json", metrics)

    config = {
        "run_id": args.run_id,
        "mode": args.mode,
        "model_id": args.model_id,
        "model_revision": args.revision,
        "model_path": str(args.model_path),
        "parent_artifact": str(args.parent_artifact),
        "parent_adapter_sha256": parent_hash,
        "dataset_version": data_manifest["dataset_version"],
        "dataset_split_hashes": data_manifest["split_hashes"],
        "selected_categories": list(selected_categories),
        "selected_split_counts": {
            split: len(values) for split, values in raw.items()
        },
        "max_length": args.max_length,
        "max_steps": args.max_steps,
        "learning_rate": args.learning_rate,
        "beta": args.beta,
        "loss_type": "sigmoid",
        "batch_size": args.batch_size,
        "gradient_accumulation_steps": args.gradient_accumulation_steps,
        "effective_batch_size": (
            args.batch_size * args.gradient_accumulation_steps
        ),
        "seed": args.seed,
    }
    _write_json(args.output_dir / "config.json", config)
    (args.output_dir / "config.yaml").write_text(
        yaml.safe_dump(config, sort_keys=True),
        encoding="utf-8",
    )
    manifest = {
        "run_id": args.run_id,
        "artifact_status": (
            "DPO_SMOKE_VERIFIED"
            if args.mode == "smoke" and metrics["gates"]["all_required"]
            else "VERIFIED"
            if metrics["gates"]["all_required"]
            else "FAILED_GATES"
        ),
        "created_at": "2026-07-23T00:00:00Z",
        "command": [str(item) for item in sys.argv],
        "git_commit": _git_commit(),
        "base_model": {
            "model_id": args.model_id,
            "revision": args.revision,
            "snapshot_path": str(args.model_path),
            "snapshot_fingerprint": _snapshot_fingerprint(args.model_path),
        },
        "tokenizer": {
            "chat_template_sha256": template_hash,
            "enable_thinking": False,
            "padding_side": tokenizer.padding_side,
        },
        "dataset": {
            "version": data_manifest["dataset_version"],
            "split_hashes": data_manifest["split_hashes"],
            "selected_categories": list(selected_categories),
            "selected_split_counts": {
                split: len(values) for split, values in raw.items()
            },
            "review_policy": data_manifest["review_policy"],
            "human_review_complete": data_manifest["human_review_complete"],
            "ai_dual_review_complete": data_manifest[
                "ai_dual_review_complete"
            ],
        },
        "adapter": {
            "path": str(adapter_dir),
            "sha256": adapter_hash,
            "parent_artifact": str(args.parent_artifact),
            "parent_adapter_sha256": parent_hash,
            "reference_adapter_copied_from_parent": (
                reference_adapter_copied
            ),
            "reload_verified": reload_verified,
        },
        "environment": _environment(),
        "metrics_path": "metrics.json",
        "config_path": "config.yaml",
        "elapsed_seconds": round(time.time() - started_at, 3),
        "limitations": [
            "Preference data uses user-authorized AI-only dual review, not "
            "human, professional, or independent cross-model review.",
            "The 1,002-pair pilot is smaller than the recommended 5k-12k "
            "production-scale preference set.",
        ],
    }
    _write_json(args.output_dir / "manifest.json", manifest)
    (args.output_dir / "eval_report.md").write_text(
        _eval_report(config, metrics),
        encoding="utf-8",
    )
    return manifest


def _trainer_row(pair: dict[str, Any]) -> dict[str, Any]:
    return {
        "prompt": pair["prompt"],
        "chosen": [{"role": "assistant", "content": pair["chosen"]}],
        "rejected": [{"role": "assistant", "content": pair["rejected"]}],
        "pair_id": pair["pair_id"],
        "category": pair["category"],
    }


def _gates(metrics: dict[str, Any], *, mode: str) -> dict[str, bool]:
    baseline = metrics["baseline_test"]
    final = metrics["final_test"]
    baseline_accuracy = _metric(baseline, "rewards/accuracies")
    final_accuracy = _metric(final, "rewards/accuracies")
    baseline_margin = _metric(baseline, "rewards/margins")
    final_margin = _metric(final, "rewards/margins")
    gates = {
        "reference_adapter_copied": metrics["reference_adapter_copied"],
        "adapter_reload_verified": metrics["adapter_reload_verified"],
        "test_preference_accuracy_not_degraded": (
            final_accuracy >= baseline_accuracy
        ),
        "test_preference_margin_improved": final_margin > baseline_margin,
        "test_loss_improved": (
            final["final_test_loss"] < baseline["baseline_test_loss"]
        ),
        "test_preference_accuracy_minimum": (
            final_accuracy >= (0.50 if mode == "smoke" else 0.75)
        ),
    }
    if mode == "main":
        gates["dev_preference_accuracy_minimum"] = (
            _metric(metrics["final_dev"], "rewards/accuracies") >= 0.70
        )
        gates["dev_preference_margin_positive"] = (
            _metric(metrics["final_dev"], "rewards/margins") > 0.0
        )
    gates["all_required"] = all(gates.values())
    return gates


def _metric(metrics: dict[str, float], suffix: str) -> float:
    matches = [
        float(value)
        for key, value in metrics.items()
        if key.endswith(suffix)
    ]
    if len(matches) != 1:
        raise ValueError(f"missing or ambiguous DPO metric: {suffix}")
    return matches[0]


def _float_metrics(value: dict[str, Any]) -> dict[str, float]:
    return {
        key: float(item)
        for key, item in value.items()
        if isinstance(item, (int, float))
    }


def _snapshot_fingerprint(path: Path) -> str:
    return sha256(
        "\n".join(
            f"{item.name}:{item.stat().st_size}"
            for item in sorted(path.iterdir())
            if item.is_file()
        ).encode()
    ).hexdigest()


def _directory_hash(path: Path) -> str:
    digest = sha256()
    for item in sorted(value for value in path.rglob("*") if value.is_file()):
        digest.update(str(item.relative_to(path)).encode())
        digest.update(item.read_bytes())
    return digest.hexdigest()


def _environment() -> dict[str, str]:
    import accelerate
    import bitsandbytes
    import datasets
    import peft
    import transformers
    import trl

    driver = subprocess.run(
        [
            "nvidia-smi",
            "--query-gpu=driver_version",
            "--format=csv,noheader",
        ],
        check=True,
        capture_output=True,
        text=True,
    ).stdout.strip()
    return {
        "python": sys.version.split()[0],
        "gpu": torch.cuda.get_device_name(0),
        "driver": driver,
        "cuda": str(torch.version.cuda),
        "torch": torch.__version__,
        "transformers": transformers.__version__,
        "datasets": datasets.__version__,
        "peft": peft.__version__,
        "trl": trl.__version__,
        "bitsandbytes": bitsandbytes.__version__,
        "accelerate": accelerate.__version__,
    }


def _git_commit() -> str:
    result = subprocess.run(
        ["git", "rev-parse", "HEAD"],
        cwd=PROJECT_ROOT,
        capture_output=True,
        text=True,
        check=False,
    )
    return result.stdout.strip() if result.returncode == 0 else "unavailable"


def _eval_report(config: dict[str, Any], metrics: dict[str, Any]) -> str:
    return f"""# DPO Evaluation Report

Run: `{config['run_id']}`

Parent adapter: `{config['parent_adapter_sha256']}`

Dataset: `{config['dataset_version']}`

## Pair-ranking gates

```json
{json.dumps(metrics['gates'], indent=2, sort_keys=True)}
```

## Limitations

- This is a 1,002-pair pilot, below the recommended production scale.
- Review is explicitly user-authorized AI-only dual review. It is not human,
  professional, or independent cross-model review.
- Tool, Safety, RAG, and model-selection regression are release-level external
  gates and are not replaced by the pair-ranking metrics above.
"""


def _read_json(path: Path) -> dict[str, Any]:
    return json.loads(path.read_text(encoding="utf-8"))


def _read_jsonl(path: Path) -> list[dict[str, Any]]:
    return [
        json.loads(line)
        for line in path.read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]


def _write_json(path: Path, value: dict[str, Any]) -> None:
    path.write_text(
        json.dumps(value, ensure_ascii=False, indent=2, sort_keys=True) + "\n",
        encoding="utf-8",
    )


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--run-id", required=True)
    parser.add_argument("--mode", choices=("smoke", "main"), required=True)
    parser.add_argument("--model-id", default="Qwen/Qwen3-4B")
    parser.add_argument(
        "--revision",
        default="1cfa9a7208912126459214e8b04321603b3df60c",
    )
    parser.add_argument(
        "--model-path",
        type=Path,
        default=Path(
            "/home/kunyuan/.cache/huggingface/hub/"
            "models--Qwen--Qwen3-4B/snapshots/"
            "1cfa9a7208912126459214e8b04321603b3df60c"
        ),
    )
    parser.add_argument(
        "--parent-artifact",
        type=Path,
        default=PROJECT_ROOT
        / "artifacts/phase8/phase8-qwen3-4b-main-v4-seed42",
    )
    parser.add_argument(
        "--data-dir",
        type=Path,
        default=PROJECT_ROOT
        / "data/preferences/metaware-dpo-v0.1.0-ai-reviewed",
    )
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--max-length", type=int, default=768)
    parser.add_argument("--max-steps", type=int, required=True)
    parser.add_argument("--learning-rate", type=float, default=5e-7)
    parser.add_argument("--beta", type=float, default=0.1)
    parser.add_argument("--batch-size", type=int, default=1)
    parser.add_argument("--eval-batch-size", type=int, default=2)
    parser.add_argument("--gradient-accumulation-steps", type=int, default=8)
    parser.add_argument(
        "--categories",
        default="",
        help="Optional comma-separated curriculum: domain,safety,tool",
    )
    parser.add_argument("--seed", type=int, default=42)
    return parser.parse_args()


def main() -> None:
    manifest = run_training(parse_args())
    print(json.dumps(manifest, ensure_ascii=False, indent=2, sort_keys=True))


if __name__ == "__main__":
    main()
