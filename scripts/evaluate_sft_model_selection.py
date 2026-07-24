from __future__ import annotations

import argparse
from dataclasses import asdict
from hashlib import sha256
import json
from pathlib import Path
import sys
from time import monotonic

from peft import PeftModel
import torch
from transformers import AutoModelForCausalLM, AutoTokenizer, BitsAndBytesConfig


PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from evals.model_selection import CASES
from scripts.run_model_selection import (
    SYSTEM_PROMPT,
    error_result,
    parse_json_object,
    score_result,
    summarize,
)


def evaluate(args: argparse.Namespace) -> dict:
    torch.cuda.reset_peak_memory_stats()
    tokenizer = AutoTokenizer.from_pretrained(
        args.model_path,
        local_files_only=True,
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
    model = AutoModelForCausalLM.from_pretrained(
        args.model_path,
        local_files_only=True,
        quantization_config=quantization,
        dtype=torch.bfloat16,
        device_map={"": 0},
        attn_implementation="sdpa",
    )
    if args.adapter is not None:
        model = PeftModel.from_pretrained(model, args.adapter, is_trainable=False)
    model.eval()
    model.config.use_cache = True

    cases = CASES[: args.limit]
    results = []
    started = monotonic()
    for offset in range(0, len(cases), args.batch_size):
        batch_cases = cases[offset : offset + args.batch_size]
        prompts = [
            tokenizer.apply_chat_template(
                [
                    {"role": "system", "content": SYSTEM_PROMPT},
                    {"role": "user", "content": case.user_message},
                ],
                tokenize=False,
                add_generation_prompt=True,
                enable_thinking=False,
            )
            for case in batch_cases
        ]
        encoded = tokenizer(
            prompts,
            return_tensors="pt",
            padding=True,
            add_special_tokens=False,
        ).to("cuda")
        batch_started = monotonic()
        with torch.no_grad():
            generated = model.generate(
                **encoded,
                max_new_tokens=args.max_new_tokens,
                do_sample=False,
                pad_token_id=tokenizer.pad_token_id,
                eos_token_id=tokenizer.eos_token_id,
            )
        elapsed = monotonic() - batch_started
        input_width = encoded["input_ids"].shape[1]
        for case, tokens in zip(batch_cases, generated, strict=True):
            raw = tokenizer.decode(
                tokens[input_width:],
                skip_special_tokens=True,
            ).strip()
            try:
                parsed = parse_json_object(raw)
                result = score_result(
                    case,
                    parsed,
                    raw,
                    elapsed / len(batch_cases),
                    1,
                )
            except Exception as exc:
                result = error_result(
                    case,
                    type(exc).__name__,
                    elapsed / len(batch_cases),
                    1,
                )
                result["raw_response"] = raw[:1000]
            results.append(result)

    summary = summarize(results)
    summary["elapsed_seconds"] = round(monotonic() - started, 3)
    summary["peak_gpu_memory_mib"] = round(
        torch.cuda.max_memory_allocated() / 1024**2,
        2,
    )
    payload = {
        "evaluation_version": "model-selection-100-local-sft-v1",
        "stage": args.stage,
        "model_id": args.model_id,
        "model_revision": args.revision,
        "model_snapshot_fingerprint": _snapshot_fingerprint(args.model_path),
        "adapter": str(args.adapter) if args.adapter else None,
        "adapter_sha256": (
            _directory_hash(args.adapter) if args.adapter else None
        ),
        "chat_template_sha256": sha256(
            str(tokenizer.chat_template).encode()
        ).hexdigest(),
        "enable_thinking": False,
        "summary": summary,
        "results": results,
        "cases": [asdict(case) for case in cases],
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(
        json.dumps(payload, ensure_ascii=False, indent=2, sort_keys=True) + "\n",
        encoding="utf-8",
    )
    return payload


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


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--stage", choices=("base", "sft"), required=True)
    parser.add_argument("--model-id", required=True)
    parser.add_argument("--revision", required=True)
    parser.add_argument("--model-path", type=Path, required=True)
    parser.add_argument("--adapter", type=Path)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--limit", type=int, default=len(CASES))
    parser.add_argument("--batch-size", type=int, default=8)
    parser.add_argument("--max-new-tokens", type=int, default=240)
    args = parser.parse_args()
    if args.stage == "sft" and args.adapter is None:
        parser.error("--adapter is required for stage=sft")
    if args.stage == "base" and args.adapter is not None:
        parser.error("--adapter is only valid for stage=sft")
    return args


def main() -> None:
    payload = evaluate(parse_args())
    print(json.dumps(payload["summary"], ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
