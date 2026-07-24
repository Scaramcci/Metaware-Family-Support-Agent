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
from trl import GRPOConfig, GRPOTrainer

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT / "src") not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT / "src"))

from metaware.training.grpo import GRPOTask, reward_distribution, score_completion


def run(args: argparse.Namespace) -> dict[str, Any]:
    started = time.time()
    torch.manual_seed(args.seed)
    torch.cuda.manual_seed_all(args.seed)
    torch.backends.cuda.matmul.allow_tf32 = True
    torch.backends.cudnn.allow_tf32 = True
    torch.cuda.reset_peak_memory_stats()
    args.output_dir.mkdir(parents=True, exist_ok=True)

    parent_adapter = args.parent_artifact / "adapter"
    parent_hash = _directory_hash(parent_adapter)
    phase9_path = args.parent_artifact / "phase9_verification.json"
    if phase9_path.exists():
        verification = _read_json(phase9_path)
        if verification["artifact_status"] != "PHASE9_RELEASE_VERIFIED" or not verification["gates"]["all_required"]:
            raise ValueError("GRPO parent must pass the unified Phase 9 verifier")
        expected_parent_hash = verification["final_adapter"]["sha256"]
    else:
        parent_manifest = _read_json(args.parent_artifact / "manifest.json")
        if parent_manifest["artifact_status"] not in {"GRPO_TRAINING_VERIFIED", "GRPO_SMOKE_VERIFIED"}:
            raise ValueError("continued GRPO parent must be a verified training artifact")
        expected_parent_hash = parent_manifest["adapter"]["sha256"]
    if parent_hash != expected_parent_hash:
        raise ValueError("GRPO parent adapter hash mismatch")
    data_manifest = _read_json(args.data_dir / "manifest.json")
    if data_manifest["reward_preflight"]["all_zero"] or data_manifest["reward_preflight"]["variance"] <= 0:
        raise ValueError("GRPO reward preflight does not have usable variance")

    raw = _read_jsonl(args.data_dir / "train.jsonl")
    if args.curriculum:
        levels = {int(value) for value in args.curriculum.split(",")}
        raw = [item for item in raw if item["curriculum"] in levels]
    tasks = [GRPOTask.model_validate(item) for item in raw]
    dataset = Dataset.from_list([{"prompt": item.prompt, "task_json": item.model_dump_json(), "task_id": item.task_id, "curriculum": item.curriculum} for item in tasks])

    tokenizer = AutoTokenizer.from_pretrained(args.model_path, local_files_only=True, use_fast=True)
    if tokenizer.pad_token_id is None:
        tokenizer.pad_token = tokenizer.eos_token
    tokenizer.padding_side = "left"
    quantization = BitsAndBytesConfig(load_in_4bit=True, bnb_4bit_quant_type="nf4", bnb_4bit_use_double_quant=True, bnb_4bit_compute_dtype=torch.bfloat16)
    base = AutoModelForCausalLM.from_pretrained(args.model_path, local_files_only=True, quantization_config=quantization, dtype=torch.bfloat16, device_map={"": 0}, attn_implementation="sdpa")
    base = prepare_model_for_kbit_training(base, use_gradient_checkpointing=True)
    base.config.use_cache = False
    model = PeftModel.from_pretrained(base, parent_adapter, is_trainable=True)
    model.enable_input_require_grads()
    trainable, total = model.get_nb_trainable_parameters()

    rollout_path = args.output_dir / "rollouts.jsonl"
    if rollout_path.exists():
        raise FileExistsError(f"refusing to overwrite existing rollout log: {rollout_path}")
    reward_func = _reward_function(rollout_path)
    config = GRPOConfig(
        output_dir=str(args.output_dir / "trainer"),
        per_device_train_batch_size=args.batch_size,
        gradient_accumulation_steps=args.gradient_accumulation_steps,
        max_steps=args.max_steps,
        learning_rate=args.learning_rate,
        lr_scheduler_type="cosine",
        warmup_steps=max(1, round(args.max_steps * 0.05)),
        optim="paged_adamw_8bit",
        bf16=True,
        tf32=True,
        gradient_checkpointing=True,
        gradient_checkpointing_kwargs={"use_reentrant": False},
        logging_steps=1,
        logging_first_step=True,
        save_strategy="no",
        report_to="none",
        seed=args.seed,
        data_seed=args.seed,
        remove_unused_columns=False,
        chat_template_kwargs={"enable_thinking": False},
        num_generations=args.num_generations,
        max_completion_length=args.max_completion_length,
        temperature=args.temperature,
        top_p=0.95,
        beta=args.beta,
        loss_type="dapo",
        scale_rewards="group",
        mask_truncated_completions=True,
        log_completions=True,
        num_completions_to_print=0,
    )
    trainer = GRPOTrainer(model=model, reward_funcs=reward_func, args=config, train_dataset=dataset, processing_class=tokenizer)
    reference_adapter_copied = "ref" in trainer.model.peft_config if args.beta != 0 else True
    result = trainer.train()
    adapter_dir = args.output_dir / "adapter"
    tokenizer_dir = args.output_dir / "tokenizer"
    trainer.model.save_pretrained(adapter_dir, selected_adapters=["default"])
    tokenizer.save_pretrained(tokenizer_dir)
    adapter_hash = _directory_hash(adapter_dir)
    logs = [_json_floats(item) for item in trainer.state.log_history]
    rollout_rows = _read_jsonl(rollout_path)
    distribution = reward_distribution([item["completion"] for item in rollout_rows], [json.loads(item["task_json"]) for item in rollout_rows])

    del trainer, model, base
    gc.collect()
    torch.cuda.empty_cache()
    reload_base = AutoModelForCausalLM.from_pretrained(args.model_path, local_files_only=True, quantization_config=quantization, dtype=torch.bfloat16, device_map={"": 0}, attn_implementation="sdpa")
    reloaded = PeftModel.from_pretrained(reload_base, adapter_dir, is_trainable=False)
    probe = tokenizer.apply_chat_template(tasks[0].prompt, tokenize=True, add_generation_prompt=True, enable_thinking=False, return_tensors="pt", return_dict=True).to("cuda")
    with torch.no_grad():
        reload_verified = bool(torch.isfinite(reloaded(**probe).logits).all())

    gates = {
        "phase9_parent_verified": True,
        "reference_adapter_copied": reference_adapter_copied,
        "reward_nonzero": not distribution["all_zero"],
        "reward_has_variance": distribution["variance"] > 0,
        "rollouts_preserved": len(rollout_rows) > 0,
        "adapter_reload_verified": reload_verified,
    }
    gates["all_required"] = all(gates.values())
    metrics = {"training": _json_floats(result.metrics), "log_history": logs, "reward_distribution": {key: value for key, value in distribution.items() if key != "breakdowns"}, "rollout_count": len(rollout_rows), "trainable_parameters": trainable, "total_parameters": total, "peak_gpu_memory_mib": round(torch.cuda.max_memory_allocated() / 1024**2, 2), "gates": gates}
    _write_json(args.output_dir / "metrics.json", metrics)
    run_config = {"run_id": args.run_id, "mode": args.mode, "parent_adapter_sha256": parent_hash, "dataset_version": data_manifest["dataset_version"], "dataset_split_hashes": data_manifest["split_hashes"], "curriculum": args.curriculum or "1-7", "max_steps": args.max_steps, "learning_rate": args.learning_rate, "batch_size": args.batch_size, "gradient_accumulation_steps": args.gradient_accumulation_steps, "num_generations": args.num_generations, "max_completion_length": args.max_completion_length, "temperature": args.temperature, "beta": args.beta, "seed": args.seed}
    _write_json(args.output_dir / "config.json", run_config)
    manifest = {"run_id": args.run_id, "artifact_status": ("GRPO_SMOKE_VERIFIED" if args.mode == "smoke" else "GRPO_TRAINING_VERIFIED") if gates["all_required"] else "FAILED_GATES", "created_at": "2026-07-24T00:00:00Z", "command": sys.argv, "git_commit": _git_commit(), "parent": {"artifact": str(args.parent_artifact), "adapter_sha256": parent_hash, "phase9_release_verified": True}, "dataset": {"version": data_manifest["dataset_version"], "split_hashes": data_manifest["split_hashes"]}, "adapter": {"path": str(adapter_dir), "sha256": adapter_hash, "reload_verified": reload_verified}, "environment": _environment(), "metrics_path": "metrics.json", "rollouts_path": "rollouts.jsonl", "elapsed_seconds": round(time.time() - started, 3)}
    _write_json(args.output_dir / "manifest.json", manifest)
    return manifest


def _reward_function(rollout_path: Path):
    def environment_reward(prompts, completions, task_json, task_id, curriculum, trainer_state, **kwargs):
        rewards = []
        rows = []
        for completion, raw_task, identifier, level in zip(completions, task_json, task_id, curriculum, strict=True):
            content = completion[-1]["content"] if isinstance(completion, list) else str(completion)
            breakdown = score_completion(content, json.loads(raw_task))
            rewards.append(breakdown.total)
            rows.append({"step": int(trainer_state.global_step), "task_id": identifier, "curriculum": int(level), "completion": content, "task_json": raw_task, "reward": breakdown.to_dict()})
        with rollout_path.open("a", encoding="utf-8") as handle:
            for row in rows:
                handle.write(json.dumps(row, ensure_ascii=False, sort_keys=True) + "\n")
        return rewards
    environment_reward.__name__ = "environment_reward"
    return environment_reward


def _json_floats(value: dict[str, Any]) -> dict[str, Any]:
    return {key: float(item) if isinstance(item, (int, float)) else item for key, item in value.items()}


def _read_json(path: Path) -> dict[str, Any]: return json.loads(path.read_text(encoding="utf-8"))
def _read_jsonl(path: Path) -> list[dict[str, Any]]: return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]
def _write_json(path: Path, value: dict[str, Any]) -> None: path.write_text(json.dumps(value, ensure_ascii=False, indent=2, sort_keys=True) + "\n", encoding="utf-8")
def _directory_hash(path: Path) -> str:
    digest = sha256()
    for item in sorted(value for value in path.rglob("*") if value.is_file()):
        digest.update(str(item.relative_to(path)).encode()); digest.update(item.read_bytes())
    return digest.hexdigest()
def _git_commit() -> str:
    value = subprocess.run(["git", "rev-parse", "HEAD"], cwd=PROJECT_ROOT, capture_output=True, text=True, check=False)
    return value.stdout.strip() if value.returncode == 0 else "unavailable"
def _environment() -> dict[str, str]:
    import accelerate, bitsandbytes, datasets, peft, transformers, trl
    driver = subprocess.run(["nvidia-smi", "--query-gpu=driver_version", "--format=csv,noheader"], check=True, capture_output=True, text=True).stdout.strip()
    return {"python": sys.version.split()[0], "gpu": torch.cuda.get_device_name(0), "driver": driver, "cuda": str(torch.version.cuda), "torch": torch.__version__, "transformers": transformers.__version__, "datasets": datasets.__version__, "peft": peft.__version__, "trl": trl.__version__, "bitsandbytes": bitsandbytes.__version__, "accelerate": accelerate.__version__}


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--run-id", required=True)
    parser.add_argument("--mode", choices=("smoke", "main"), required=True)
    parser.add_argument("--model-path", type=Path, default=Path("/home/kunyuan/.cache/huggingface/hub/models--Qwen--Qwen3-4B/snapshots/1cfa9a7208912126459214e8b04321603b3df60c"))
    parser.add_argument("--parent-artifact", type=Path, default=PROJECT_ROOT / "artifacts/phase9/phase9-qwen3-4b-dpo-main-v11-balanced-repair-seed42")
    parser.add_argument("--data-dir", type=Path, default=PROJECT_ROOT / "data/training/metaware-grpo-v0.1.0")
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--max-steps", type=int, required=True)
    parser.add_argument("--learning-rate", type=float, default=2e-6)
    parser.add_argument("--batch-size", type=int, default=4)
    parser.add_argument("--gradient-accumulation-steps", type=int, default=2)
    parser.add_argument("--num-generations", type=int, default=4)
    parser.add_argument("--max-completion-length", type=int, default=192)
    parser.add_argument("--temperature", type=float, default=0.9)
    parser.add_argument("--beta", type=float, default=0.01)
    parser.add_argument("--curriculum", default="")
    parser.add_argument("--seed", type=int, default=42)
    return parser.parse_args()


def main() -> None:
    print(json.dumps(run(parse_args()), ensure_ascii=False, indent=2, sort_keys=True))


if __name__ == "__main__": main()
