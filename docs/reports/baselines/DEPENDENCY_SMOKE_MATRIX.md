# Phase 0 Dependency Smoke Matrix

Date: 2026-07-23

Hardware: NVIDIA GeForce RTX 4090, 24564 MiB, driver 595.71.05.

## Verified Matrix

| Layer | Versions | Smoke | Result |
| --- | --- | --- | --- |
| Core runtime | Python 3.12.3, standard library | Import, compile, 33 pytest cases | PASS |
| Development tests | pytest 9.1.1 | Full repository suite | PASS |
| Legacy API baseline | FastAPI 0.139.2, Pydantic 2.13.4, Starlette 1.3.1, httpx 0.28.1 | 113 legacy tests | PASS with one deprecation warning |
| Legacy Agent baseline | pytest 9.1.1, PyYAML 6.0.3 | 42 tests | PASS |
| GPU core | torch 2.13.0+cu130, CUDA runtime 13.0 | CUDA availability and tensor allocation | PASS |
| Model runtime | transformers 5.14.1, accelerate 1.14.0 | Qwen3 model load/generate | PASS |
| Vision processor | torchvision 0.28.0, Pillow 12.3.0 | Qwen3.5 Processor import | PASS |
| Qwen3-1.7B | BF16, SDPA | Load and short Chinese generation | PASS, peak allocated 4173 MiB |
| Qwen3-4B | BF16, SDPA | Load and short Chinese generation | PASS, peak allocated 7685 MiB |
| Qwen3.5-9B | BF16, SDPA, multimodal loader | Load and short text generation | LOAD PASS at 18026 MiB; strict protocol FAIL |
| OpenAI-compatible supplier | Provider-configured endpoint | Models list and chat generation | PASS for three configured models |

## Locks

- Product/test environment: `requirements-dev.lock`
- GPU/model smoke environment: `requirements-model-smoke.lock`

These locks reproduce the verified smoke environments; later training and serving
phases get separate locks because TRL/PEFT/vLLM constraints must not mutate the
product runtime.

## Deferred Compatibility Gates

- LangGraph and PostgreSQL checkpointer versions are selected and locked in Phase 2.
- pgvector, sparse/dense retrieval, and reranker dependencies are selected in Phase 4.
- TRL, PEFT, bitsandbytes, and training kernels are selected through 20-step GPU smoke
  in Phase 8-10.
- vLLM/SGLang are isolated and benchmarked in Phase 11.

Deferral is intentional dependency isolation, not evidence that those combinations
already work.
