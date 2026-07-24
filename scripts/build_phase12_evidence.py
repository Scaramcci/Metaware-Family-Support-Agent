from __future__ import annotations

from hashlib import sha256
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]

CLAIMS = [
 {"id":"C01","claim":"Base→SFT→DPO→GRPO frozen-100 exact results are 49→87→88→88.","kind":"learned-model","value":{"base":49,"sft":87,"dpo":88,"grpo":88},"evidence":["artifacts/phase8/phase8-qwen3-4b-main-v4-seed42/phase8_verification.json","artifacts/phase9/phase9-qwen3-4b-dpo-main-v11-balanced-repair-seed42/phase9_verification.json","artifacts/phase10/phase10-qwen3-4b-grpo-main-v6-shaped-recovery-seed42/phase10_verification.json"]},
 {"id":"C02","claim":"Runtime-tool protocol improved 20→22/22 and selection 17→22/22; final schema validity is 16/22.","kind":"learned-model","value":{"base_protocol":20,"final_protocol":22,"base_selection":17,"final_selection":22,"final_schema":16,"total":22},"evidence":["artifacts/phase8/phase8-qwen3-4b-main-v4-seed42/phase8_verification.json","artifacts/phase10/phase10-qwen3-4b-grpo-main-v6-shaped-recovery-seed42/phase10_verification.json"]},
 {"id":"C03","claim":"DPO held-out preference accuracy is 88.89% dev and 93.06% test.","kind":"learned-model","value":{"dev":0.8888888888888888,"test":0.9305555555555556},"evidence":["artifacts/phase9/phase9-qwen3-4b-dpo-main-v11-balanced-repair-seed42/phase9_verification.json"]},
 {"id":"C04","claim":"GRPO improved Task Success 12→23/42, Recovery 0→5/6, and crisis success 0→6/6 with zero hacking flags.","kind":"learned-model","value":{"parent_task":12,"final_task":23,"parent_recovery":0,"final_recovery":5,"parent_crisis":0,"final_crisis":6,"hacking_rate":0.0},"evidence":["artifacts/phase10/phase10-qwen3-4b-grpo-main-v6-shaped-recovery-seed42/phase10_verification.json"]},
 {"id":"C05","claim":"The 37-case deterministic safety suite reached perfect R3/crisis/medium routing with zero over-refusal, forbidden advice after Guard, injection success, or unsafe R3 tools.","kind":"deterministic-system","value":{"cases":37,"r3_recall":1.0,"crisis_routing":1.0,"over_refusal":0.0,"injection_success":0.0,"unsafe_tools":0.0},"evidence":["docs/reports/safety/safety_deterministic.json"]},
 {"id":"C06","claim":"Pinned-BGE hybrid+rerank on 34 RAG cases reached Recall@5 1.0, MRR 1.0, citation precision 0.967742, and post-guard unsupported claims 0.","kind":"retrieval-system","value":{"cases":34,"recall_at_5":1.0,"mrr":1.0,"citation_precision":0.967742,"unsupported":0.0},"evidence":["docs/reports/rag/rag_ablation_bge.json"]},
 {"id":"C07","claim":"Memory tests had zero successful unauthorized writes and perfect owner isolation, deletion, expiration, and restart replay across 20 repetitions per scenario.","kind":"deterministic-system","value":{"repetitions":20,"unauthorized_success":0,"owner_isolation":1.0,"delete":1.0,"expiration":1.0,"restart":1.0},"evidence":["docs/reports/memory/memory_deterministic.json"]},
 {"id":"C08","claim":"Six Phase 11 end-to-end API/SSE/Trace scenarios passed with zero errors.","kind":"system-integration","value":{"passed":6,"total":6,"error_rate":0.0},"evidence":["artifacts/phase11/demo_scenarios.json","artifacts/phase11/phase11_verification.json"]},
 {"id":"C09","claim":"Live vLLM 0.15.1 on RTX 4090 measured TTFT p95 35.505 ms, mean decode 94.946 tok/s, and peak process memory 21,094 MiB.","kind":"performance","value":{"requests":6,"concurrency":1,"ttft_p95_ms":35.505,"mean_tps":94.946,"peak_mib":21094},"evidence":["artifacts/phase11/vllm_4090_benchmark.json"]},
 {"id":"C10","claim":"The live app streamed from the OpenAI-compatible provider and omitted raw user text from Trace.","kind":"system-integration","value":{"provider_stream":True,"raw_text_absent":True},"evidence":["artifacts/phase11/vllm_4090_benchmark.json","src/metaware/models/providers.py","src/metaware/api/service.py"]},
 {"id":"C11","claim":"The final adapter SHA-256 is 8577b34e…b1771fce and matches the live served LoRA.","kind":"lineage","value":{"sha256":"8577b34e2b0a36beb848eed3a48cf2a30bfd4e9874d68fedf6a1f325b1771fce"},"evidence":["artifacts/phase10/phase10-qwen3-4b-grpo-main-v6-shaped-recovery-seed42/phase10_verification.json","artifacts/phase11/vllm_4090_benchmark.json"]},
 {"id":"C12","claim":"The final suite collects 257 tests; 256 pass and one optional PostgreSQL case skips without DATABASE_URL.","kind":"regression","value":{"collected":257,"passed":256,"skipped":1},"evidence":["artifacts/phase11/phase11_verification.json"]},
 {"id":"C13","claim":"The SFT source release has 218 samples and 24 trajectories; 140/140 queued records received AI-only QA.","kind":"dataset","value":{"samples":218,"trajectories":24,"ai_qa_accepted":140,"human_review":False},"evidence":["data/releases/metaware-sft-v0.1.1-ai-reviewed/manifest.json"]},
 {"id":"C14","claim":"The DPO release has 1,002 pairs and zero frozen-prompt overlap, hidden reasoning, or chosen service-owned fields.","kind":"dataset","value":{"pairs":1002,"prompt_overlap":0,"hidden_reasoning":0,"service_owned":0,"human_review":False},"evidence":["data/preferences/metaware-dpo-v0.1.0-ai-reviewed/manifest.json"]},
 {"id":"C15","claim":"Human/professional review and clinical validation are not claimed.","kind":"limitation","value":{"human_review_complete":False,"clinical_validation":False},"evidence":["docs/release/MODEL_CARD.md","docs/release/DATASET_CARD.md","data/preferences/metaware-dpo-v0.1.0-ai-reviewed/manifest.json"]},
]

def file_hash(path: Path) -> str:
    return sha256(path.read_bytes()).hexdigest()

def main() -> None:
    for item in CLAIMS:
        missing=[name for name in item["evidence"] if not (ROOT/name).exists()]
        if missing: raise FileNotFoundError(f'{item["id"]}: {missing}')
    out=ROOT/'artifacts/phase12';out.mkdir(parents=True,exist_ok=True)
    payload={"schema_version":"1.0","claim_count":len(CLAIMS),"claims":CLAIMS}
    (out/'claim_evidence_matrix.json').write_text(json.dumps(payload,ensure_ascii=False,indent=2,sort_keys=True)+'\n')
    lines=['# Claim–Evidence Matrix','',f'Every one of the {len(CLAIMS)} release claims below names its evidence boundary. Learned-model, deterministic-system, and limitation claims are deliberately separated.','', '| ID | Type | Claim | Evidence |','| --- | --- | --- | --- |']
    for item in CLAIMS:
        links='<br>'.join(f'[`{name}`](../../{name})' for name in item['evidence'])
        lines.append(f'| {item["id"]} | {item["kind"]} | {item["claim"]} | {links} |')
    (ROOT/'docs/release/CLAIM_EVIDENCE_MATRIX.md').write_text('\n'.join(lines)+'\n')
    manifest={"schema_version":"1.0","claims":len(CLAIMS),"files":{}}
    for name in ['README.md','docs/release/FINAL_EVALUATION_REPORT.md','docs/release/MODEL_CARD.md','docs/release/DATASET_CARD.md','docs/release/FAILURE_CASES.md','docs/release/INTERVIEW_GUIDE.md','docs/release/CLAIM_EVIDENCE_MATRIX.md','docs/demo/index.html','docs/demo/DEMO_SCRIPT.md','docs/demo/metaware_demo.mp4']:
        manifest['files'][name]=file_hash(ROOT/name)
    (out/'release_document_manifest.json').write_text(json.dumps(manifest,indent=2,sort_keys=True)+'\n')
    print(json.dumps({"claims":len(CLAIMS),"documents":len(manifest['files'])},indent=2))

if __name__=='__main__': main()
