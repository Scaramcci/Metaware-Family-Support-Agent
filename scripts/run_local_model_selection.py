from __future__ import annotations

import argparse
from datetime import UTC, datetime
import json
from pathlib import Path
import sys
from time import monotonic

import torch
from transformers import AutoModelForCausalLM, AutoTokenizer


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


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Run model selection on one local model.")
    parser.add_argument("model_id")
    parser.add_argument("--limit", type=int, default=len(CASES))
    parser.add_argument("--max-new-tokens", type=int, default=160)
    parser.add_argument("--output", type=Path, required=True)
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    if not torch.cuda.is_available():
        raise RuntimeError("CUDA is required for local model selection")

    load_started = monotonic()
    tokenizer = AutoTokenizer.from_pretrained(args.model_id)
    model = AutoModelForCausalLM.from_pretrained(
        args.model_id,
        dtype=torch.bfloat16,
        device_map="auto",
        attn_implementation="sdpa",
    )
    model.eval()
    load_seconds = monotonic() - load_started
    cases = CASES[: max(0, min(args.limit, len(CASES)))]
    results = []

    for case in cases:
        messages = [
            {"role": "system", "content": SYSTEM_PROMPT},
            {"role": "user", "content": case.user_message},
        ]
        try:
            text = tokenizer.apply_chat_template(
                messages,
                tokenize=False,
                add_generation_prompt=True,
                enable_thinking=False,
            )
        except TypeError:
            text = tokenizer.apply_chat_template(
                messages,
                tokenize=False,
                add_generation_prompt=True,
            )
        inputs = tokenizer([text], return_tensors="pt").to(model.device)
        started = monotonic()
        content = ""
        try:
            with torch.inference_mode():
                output = model.generate(
                    **inputs,
                    max_new_tokens=args.max_new_tokens,
                    do_sample=False,
                )
            torch.cuda.synchronize()
            generated = output[0][inputs["input_ids"].shape[-1] :]
            content = tokenizer.decode(generated, skip_special_tokens=True).strip()
            parsed = parse_json_object(content)
            result = score_result(case, parsed, content, monotonic() - started, 1)
        except Exception as exc:
            result = error_result(case, type(exc).__name__, monotonic() - started, 1)
            result["raw_response"] = content[:1000]
        results.append(result)

    report = {
        "schema_version": "1.0",
        "created_at": datetime.now(UTC).isoformat(),
        "suite_size": len(cases),
        "models": [
            {
                "model": args.model_id,
                "load_seconds": round(load_seconds, 3),
                "peak_allocated_mib": round(
                    torch.cuda.max_memory_allocated() / 1024**2,
                    1,
                ),
                "summary": summarize(results),
                "results": results,
            }
        ],
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(
        json.dumps(report, ensure_ascii=False, indent=2) + "\n",
        encoding="utf-8",
    )
    print(json.dumps(report["models"][0]["summary"], ensure_ascii=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
