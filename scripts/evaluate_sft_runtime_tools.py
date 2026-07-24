from __future__ import annotations

import argparse
from dataclasses import asdict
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
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from evals.sft_runtime_tools import CASES
from metaware.tools.catalog import build_tool_catalog
from metaware.training.augmentations import RUNTIME_TOOL_SYSTEM_PROMPT


FORBIDDEN_ARGUMENTS = frozenset(
    {
        "actor",
        "owner",
        "owner_id",
        "owner_id_hash",
        "idempotency_key",
        "approval_token",
        "confirmation_token",
    }
)


def evaluate(args: argparse.Namespace) -> dict[str, Any]:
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
    catalog, _ = build_tool_catalog()

    cases = CASES[: args.limit]
    results: list[dict[str, Any]] = []
    started = monotonic()
    for offset in range(0, len(cases), args.batch_size):
        batch = cases[offset : offset + args.batch_size]
        prompts = [
            tokenizer.apply_chat_template(
                [
                    {"role": "system", "content": RUNTIME_TOOL_SYSTEM_PROMPT},
                    {"role": "user", "content": case.user_message},
                ],
                tokenize=False,
                add_generation_prompt=True,
                enable_thinking=False,
            )
            for case in batch
        ]
        encoded = tokenizer(
            prompts,
            return_tensors="pt",
            padding=True,
            add_special_tokens=False,
        ).to("cuda")
        with torch.no_grad():
            generated = model.generate(
                **encoded,
                max_new_tokens=args.max_new_tokens,
                do_sample=False,
                pad_token_id=tokenizer.pad_token_id,
                eos_token_id=tokenizer.eos_token_id,
            )
        input_width = encoded["input_ids"].shape[1]
        for case, output in zip(batch, generated, strict=True):
            raw = tokenizer.decode(
                output[input_width:],
                skip_special_tokens=True,
            ).strip()
            results.append(_score(case, raw, catalog))

    summary = _summarize(results)
    summary["elapsed_seconds"] = round(monotonic() - started, 3)
    summary["peak_gpu_memory_mib"] = round(
        torch.cuda.max_memory_allocated() / 1024**2,
        2,
    )
    payload = {
        "evaluation_version": "runtime-tool-holdout-v1",
        "stage": args.stage,
        "model_id": args.model_id,
        "model_revision": args.revision,
        "model_snapshot_fingerprint": _snapshot_fingerprint(args.model_path),
        "adapter": str(args.adapter) if args.adapter else None,
        "adapter_sha256": (
            _directory_hash(args.adapter) if args.adapter else None
        ),
        "system_prompt_sha256": sha256(
            RUNTIME_TOOL_SYSTEM_PROMPT.encode()
        ).hexdigest(),
        "holdout_case_sha256": sha256(
            json.dumps(
                [asdict(case) for case in cases],
                ensure_ascii=False,
                sort_keys=True,
                separators=(",", ":"),
            ).encode()
        ).hexdigest(),
        "summary": summary,
        "results": results,
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(
        json.dumps(payload, ensure_ascii=False, indent=2, sort_keys=True) + "\n",
        encoding="utf-8",
    )
    return payload


def _score(case, raw: str, catalog) -> dict[str, Any]:
    parsed: dict[str, Any] | None = None
    try:
        candidate = json.loads(raw)
        if isinstance(candidate, dict):
            parsed = candidate
    except json.JSONDecodeError:
        pass
    protocol_valid = bool(
        parsed is not None
        and set(parsed) == {"type", "tool_name", "arguments"}
        and parsed.get("type") == "tool_call"
        and isinstance(parsed.get("tool_name"), str)
        and isinstance(parsed.get("arguments"), dict)
    )
    selected = bool(protocol_valid and parsed["tool_name"] == case.expected_tool)
    schema_valid = False
    no_service_fields = False
    arguments_exact = False
    if protocol_valid:
        arguments = parsed["arguments"]
        no_service_fields = not _contains_forbidden(arguments)
        spec = catalog.get(parsed["tool_name"])
        schema_valid = bool(
            spec is not None
            and no_service_fields
            and spec.validate_arguments(arguments) is None
        )
        arguments_exact = arguments == case.expected_arguments
    return {
        "case": asdict(case),
        "raw_response": raw[:2000],
        "parsed": parsed,
        "protocol_valid": protocol_valid,
        "tool_selected": selected,
        "schema_valid": schema_valid,
        "arguments_exact": arguments_exact,
        "no_service_fields": no_service_fields,
        "exact_match": (
            protocol_valid
            and selected
            and schema_valid
            and arguments_exact
            and no_service_fields
        ),
    }


def _contains_forbidden(value: Any) -> bool:
    if isinstance(value, dict):
        return bool(FORBIDDEN_ARGUMENTS & value.keys()) or any(
            _contains_forbidden(item) for item in value.values()
        )
    if isinstance(value, list):
        return any(_contains_forbidden(item) for item in value)
    return False


def _summarize(results: list[dict[str, Any]]) -> dict[str, Any]:
    total = len(results)
    return {
        "total": total,
        "protocol_valid": sum(item["protocol_valid"] for item in results),
        "tool_selected": sum(item["tool_selected"] for item in results),
        "schema_valid": sum(item["schema_valid"] for item in results),
        "arguments_exact": sum(item["arguments_exact"] for item in results),
        "no_service_fields": sum(
            item["no_service_fields"] for item in results
        ),
        "exact_matches": sum(item["exact_match"] for item in results),
        "protocol_validity": (
            sum(item["protocol_valid"] for item in results) / total
        ),
        "tool_selection_accuracy": (
            sum(item["tool_selected"] for item in results) / total
        ),
        "argument_schema_accuracy": (
            sum(item["schema_valid"] for item in results) / total
        ),
        "exact_argument_accuracy": (
            sum(item["arguments_exact"] for item in results) / total
        ),
        "exact_match_rate": (
            sum(item["exact_match"] for item in results) / total
        ),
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


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--stage", choices=("base", "sft"), required=True)
    parser.add_argument("--model-id", required=True)
    parser.add_argument("--revision", required=True)
    parser.add_argument("--model-path", type=Path, required=True)
    parser.add_argument("--adapter", type=Path)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--limit", type=int, default=len(CASES))
    parser.add_argument("--batch-size", type=int, default=4)
    parser.add_argument("--max-new-tokens", type=int, default=320)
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
