# Legacy Migration Manifest

Status: **migration evidence recorded; repositories not retired or deleted**

## Frozen sources

- `Scaramcci/Metaware-counseling-Agent`: `1fd9ccc71775c98bb3025641c87bd1825e45f56b`
- `Scaramcci/Mini-LLM-PostTraining-Lab`: `40a818194ed76da473ab257671ccf7fa73b1ed8c`

The current repository preserves the API, safety, RAG, evaluation, tokenizer/data, SFT, DPO, GRPO, serving, tool-Agent, experiment-log, and GPU-log concepts documented in the baseline audit. NanoGPT/pretraining code, pickle experiments, and unverified historical claims are intentionally not migrated.

## Retirement gate

Both legacy repositories remain untouched. Before any retirement, the project owner must create restorable offline bundles, export issues/releases/wiki content, verify all links and capability mappings, publish the new release, and explicitly authorize deletion using the exact repository names. No A0/A1 action satisfies or bypasses that gate.
