# Phase 8 SFT Environment Lock

Date: 2026-07-23

## Compute

- GPU: NVIDIA GeForce RTX 4090, 24,564 MiB reported by `nvidia-smi`.
- Driver: 595.71.05.
- Python: 3.12.3.
- PyTorch: 2.13.0+cu130; CUDA runtime 13.0; BF16 verified.
- QLoRA: NF4, double quantization, BF16 compute, gradient checkpointing.

Exact Python pins are in `requirements-phase8.lock`.

## Frozen models

| Role | Model | Revision |
| --- | --- | --- |
| Mandatory smoke | Qwen/Qwen3-1.7B | `70d244cc86ccca08cf5af4e1e306ecf908b1ad5e` |
| Main | Qwen/Qwen3-4B | `1cfa9a7208912126459214e8b04321603b3df60c` |

The Qwen tokenizer chat-template SHA-256 used by both runs is
`a55ee1b1660128b7098723e0abcd92caa0788061051c62d51cbe87d9cf1974d8`.
Thinking output is disabled for training and evaluation.

## Frozen data

- Reviewed source release SHA-256:
  `e7039243acfb165e8867b1f823c30c312e439fa69553ebcf9572c11354ec70a8`.
- Final effective training dataset:
  `metaware-sft-v0.1.1-sft-mix-v3-n1200`.
- Train SHA-256:
  `823f77c1ca5961b277d0da8a2493b7870b6c104d3d2e312cb52aa365e868d542`.
- Dev SHA-256:
  `d48afa5a921946fb9bb3d2652d0e624c8e8ac069d41b5b0b7637ba7b20d15da6`.
- Test SHA-256:
  `c071eab885345cd6b72e1aec91b95419d2a5ef566d9cf6d5347b9fbd1cb1435b`.
- Effective mix: 400 Domain, 400 Tool, 400 Safety records.
- Exact overlap with the frozen 100 model-selection prompts: zero.

Phase 7 and the Phase 8 augmentations use the project owner's explicitly
authorized AI-only review policy. They are not human or professional review.
