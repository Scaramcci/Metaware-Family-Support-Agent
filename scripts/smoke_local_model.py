from __future__ import annotations

import argparse
import json
from time import monotonic

import torch
from transformers import (
    AutoModelForCausalLM,
    AutoModelForMultimodalLM,
    AutoProcessor,
    AutoTokenizer,
)


DEFAULT_PROMPT = "请只回复：模型加载成功"


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Run a short local Hugging Face model smoke.")
    parser.add_argument("model_id")
    parser.add_argument("--multimodal", action="store_true")
    parser.add_argument("--max-new-tokens", type=int, default=24)
    return parser.parse_args()


def load_causal(model_id: str):
    tokenizer = AutoTokenizer.from_pretrained(model_id)
    model = AutoModelForCausalLM.from_pretrained(
        model_id,
        dtype=torch.bfloat16,
        device_map="auto",
        attn_implementation="sdpa",
    )
    return model, tokenizer


def load_multimodal(model_id: str):
    processor = AutoProcessor.from_pretrained(model_id)
    model = AutoModelForMultimodalLM.from_pretrained(
        model_id,
        dtype=torch.bfloat16,
        device_map="auto",
        attn_implementation="sdpa",
    )
    return model, processor


def causal_inputs(tokenizer, device: torch.device):
    messages = [{"role": "user", "content": DEFAULT_PROMPT}]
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
    return tokenizer([text], return_tensors="pt").to(device)


def multimodal_inputs(processor, device: torch.device):
    messages = [
        {
            "role": "user",
            "content": [{"type": "text", "text": DEFAULT_PROMPT}],
        }
    ]
    return processor.apply_chat_template(
        messages,
        add_generation_prompt=True,
        enable_thinking=False,
        tokenize=True,
        return_dict=True,
        return_tensors="pt",
    ).to(device)


def main() -> int:
    args = parse_args()
    if not torch.cuda.is_available():
        raise RuntimeError("CUDA is required for this smoke test")

    torch.cuda.empty_cache()
    torch.cuda.reset_peak_memory_stats()
    load_started = monotonic()
    if args.multimodal:
        model, codec = load_multimodal(args.model_id)
        inputs = multimodal_inputs(codec, model.device)
    else:
        model, codec = load_causal(args.model_id)
        inputs = causal_inputs(codec, model.device)
    model.eval()
    load_seconds = monotonic() - load_started

    generate_started = monotonic()
    with torch.inference_mode():
        output = model.generate(
            **inputs,
            max_new_tokens=args.max_new_tokens,
            do_sample=False,
        )
    torch.cuda.synchronize()
    generate_seconds = monotonic() - generate_started

    prompt_tokens = inputs["input_ids"].shape[-1]
    generated = output[0][prompt_tokens:]
    response = codec.decode(generated, skip_special_tokens=True).strip()
    report = {
        "model_id": args.model_id,
        "torch": torch.__version__,
        "load_seconds": round(load_seconds, 3),
        "generate_seconds": round(generate_seconds, 3),
        "prompt_tokens": int(prompt_tokens),
        "generated_tokens": int(generated.shape[-1]),
        "peak_allocated_mib": round(torch.cuda.max_memory_allocated() / 1024**2, 1),
        "peak_reserved_mib": round(torch.cuda.max_memory_reserved() / 1024**2, 1),
        "response": response[:200],
    }
    print(json.dumps(report, ensure_ascii=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
