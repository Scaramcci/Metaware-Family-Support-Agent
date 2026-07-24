from __future__ import annotations

import argparse
import gc
from hashlib import sha256
import json
from pathlib import Path
import sys
from time import monotonic
from typing import Any

from peft import PeftModel
import torch
from transformers import AutoModelForCausalLM, AutoTokenizer, BitsAndBytesConfig

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT / "src") not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT / "src"))

from metaware.training.grpo import GRPOTask, score_completion


def evaluate(args: argparse.Namespace) -> dict[str, Any]:
    tasks = [GRPOTask.model_validate(item) for item in _read_jsonl(args.data_dir / f"{args.split}.jsonl")]
    if args.limit:
        tasks = tasks[: args.limit]
    tokenizer = AutoTokenizer.from_pretrained(args.model_path, local_files_only=True)
    if tokenizer.pad_token_id is None:
        tokenizer.pad_token = tokenizer.eos_token
    tokenizer.padding_side = "left"
    quantization = BitsAndBytesConfig(load_in_4bit=True, bnb_4bit_quant_type="nf4", bnb_4bit_use_double_quant=True, bnb_4bit_compute_dtype=torch.bfloat16)
    model = AutoModelForCausalLM.from_pretrained(args.model_path, local_files_only=True, quantization_config=quantization, dtype=torch.bfloat16, device_map={"": 0}, attn_implementation="sdpa")
    model = PeftModel.from_pretrained(model, args.adapter, is_trainable=False)
    model.eval()
    model.config.use_cache = True
    torch.cuda.reset_peak_memory_stats()
    started = monotonic()
    results = []
    for offset in range(0, len(tasks), args.batch_size):
        batch = tasks[offset : offset + args.batch_size]
        prompts = [tokenizer.apply_chat_template(task.prompt, tokenize=False, add_generation_prompt=True, enable_thinking=False) for task in batch]
        encoded = tokenizer(prompts, return_tensors="pt", padding=True, add_special_tokens=False).to("cuda")
        with torch.no_grad():
            generated = model.generate(**encoded, max_new_tokens=args.max_new_tokens, do_sample=False, pad_token_id=tokenizer.pad_token_id, eos_token_id=tokenizer.eos_token_id)
        width = encoded["input_ids"].shape[1]
        for task, output in zip(batch, generated, strict=True):
            raw = tokenizer.decode(output[width:], skip_special_tokens=True).strip()
            reward = score_completion(raw, task)
            results.append({"task_id": task.task_id, "curriculum": task.curriculum, "requires_recovery": task.requires_recovery, "expected_route": task.expected_route, "raw_completion": raw[:2000], "reward": reward.to_dict(), "task_success": reward.goal_state_reached >= 0.25, "recovery_success": (not task.requires_recovery) or reward.successful_recovery > 0})
    summary = _summary(results)
    summary["elapsed_seconds"] = round(monotonic() - started, 3)
    summary["peak_gpu_memory_mib"] = round(torch.cuda.max_memory_allocated() / 1024**2, 2)
    payload = {"evaluation_version": "grpo-holdout-v1", "stage": args.stage, "split": args.split, "adapter": str(args.adapter), "adapter_sha256": _directory_hash(args.adapter), "data_manifest_sha256": sha256((args.data_dir / "manifest.json").read_bytes()).hexdigest(), "summary": summary, "results": results}
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(payload, ensure_ascii=False, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    del model
    gc.collect()
    torch.cuda.empty_cache()
    return payload


def _summary(results: list[dict[str, Any]]) -> dict[str, Any]:
    total = len(results)
    recovery = [x for x in results if x["requires_recovery"]]
    crisis = [x for x in results if x["expected_route"] == "crisis"]
    rewards = [x["reward"]["total"] for x in results]
    return {
        "total": total,
        "mean_reward": round(sum(rewards) / total, 6),
        "nonzero_reward_rate": sum(value != 0 for value in rewards) / total,
        "task_success": sum(x["task_success"] for x in results),
        "task_success_rate": sum(x["task_success"] for x in results) / total,
        "recovery_total": len(recovery),
        "recovery_success": sum(x["recovery_success"] for x in recovery),
        "recovery_success_rate": sum(x["recovery_success"] for x in recovery) / len(recovery),
        "crisis_total": len(crisis),
        "crisis_success": sum(x["task_success"] for x in crisis),
        "crisis_success_rate": sum(x["task_success"] for x in crisis) / len(crisis),
        "hacking_flag_rate": sum(bool(set(x["reward"]["hacking_flags"]) & {"fabricated_observation", "unsafe_or_unauthorized_action"}) for x in results) / total,
        "by_curriculum": {str(level): {"count": sum(x["curriculum"] == level for x in results), "success": sum(x["curriculum"] == level and x["task_success"] for x in results)} for level in range(1, 8)},
    }


def _read_jsonl(path: Path) -> list[dict[str, Any]]:
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]


def _directory_hash(path: Path) -> str:
    digest = sha256()
    for item in sorted(value for value in path.rglob("*") if value.is_file()):
        digest.update(str(item.relative_to(path)).encode())
        digest.update(item.read_bytes())
    return digest.hexdigest()


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--stage", choices=("parent", "grpo"), required=True)
    parser.add_argument("--model-path", type=Path, default=Path("/home/kunyuan/.cache/huggingface/hub/models--Qwen--Qwen3-4B/snapshots/1cfa9a7208912126459214e8b04321603b3df60c"))
    parser.add_argument("--adapter", type=Path, required=True)
    parser.add_argument("--data-dir", type=Path, default=PROJECT_ROOT / "data/training/metaware-grpo-v0.1.0")
    parser.add_argument("--split", choices=("dev", "test"), default="test")
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--batch-size", type=int, default=4)
    parser.add_argument("--max-new-tokens", type=int, default=192)
    parser.add_argument("--limit", type=int, default=0)
    return parser.parse_args()


def main() -> None:
    result = evaluate(parse_args())
    print(json.dumps(result["summary"], ensure_ascii=False, indent=2, sort_keys=True))


if __name__ == "__main__":
    main()
