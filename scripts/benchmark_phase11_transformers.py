from __future__ import annotations

import argparse
from hashlib import sha256
import json
from pathlib import Path
import statistics
import subprocess
import sys
from threading import Thread
import time
from typing import Any

from peft import PeftModel
import torch
from transformers import AutoModelForCausalLM, AutoTokenizer, BitsAndBytesConfig, TextIteratorStreamer

PROMPTS=(
    "Give one brief step for a calmer bedtime transition.",
    "How can I ask one calm question about school?",
    "Suggest a short repair after a parent-child argument.",
    "Give one small choice that supports teen autonomy.",
    "How can siblings take turns during a disagreement?",
    "Give a concise routine for reducing morning conflict.",
)


def percentile(values:list[float],p:float)->float:
    ordered=sorted(values); index=(len(ordered)-1)*p; low=int(index); high=min(low+1,len(ordered)-1); fraction=index-low
    return ordered[low]*(1-fraction)+ordered[high]*fraction


def directory_hash(path:Path)->str:
    digest=sha256()
    for item in sorted(x for x in path.rglob("*") if x.is_file()): digest.update(str(item.relative_to(path)).encode());digest.update(item.read_bytes())
    return digest.hexdigest()


def run(args)->dict[str,Any]:
    tokenizer=AutoTokenizer.from_pretrained(args.model_path,local_files_only=True)
    if tokenizer.pad_token_id is None:tokenizer.pad_token=tokenizer.eos_token
    quant=BitsAndBytesConfig(load_in_4bit=True,bnb_4bit_quant_type="nf4",bnb_4bit_use_double_quant=True,bnb_4bit_compute_dtype=torch.bfloat16)
    model=AutoModelForCausalLM.from_pretrained(args.model_path,local_files_only=True,quantization_config=quant,dtype=torch.bfloat16,device_map={"":0},attn_implementation="sdpa")
    model=PeftModel.from_pretrained(model,args.adapter,is_trainable=False);model.eval();model.config.use_cache=True
    torch.cuda.reset_peak_memory_stats(); records=[]
    def execute(text:str,measured:bool):
        messages=[{"role":"system","content":"Reply briefly with non-medical family support."},{"role":"user","content":text}]
        encoded=tokenizer.apply_chat_template(messages,tokenize=True,add_generation_prompt=True,enable_thinking=False,return_tensors="pt",return_dict=True).to("cuda")
        streamer=TextIteratorStreamer(tokenizer,skip_prompt=True,skip_special_tokens=True)
        kwargs={**encoded,"streamer":streamer,"max_new_tokens":args.max_new_tokens,"do_sample":False,"pad_token_id":tokenizer.pad_token_id,"eos_token_id":tokenizer.eos_token_id}
        started=time.perf_counter(); thread=Thread(target=model.generate,kwargs=kwargs);thread.start();first=None;chunks=[]
        for chunk in streamer:
            if chunk and first is None:first=time.perf_counter()
            chunks.append(chunk)
        thread.join();ended=time.perf_counter(); output="".join(chunks);tokens=len(tokenizer(output,add_special_tokens=False).input_ids)
        if measured:
            generation=max(ended-(first or ended),1e-9)
            records.append({"ttft_ms":(first-started)*1000 if first else (ended-started)*1000,"e2e_ms":(ended-started)*1000,"output_tokens":tokens,"tokens_per_second":tokens/generation})
    execute(PROMPTS[0],False)
    for text in PROMPTS[:args.requests]:execute(text,True)
    ttft=[x["ttft_ms"] for x in records];e2e=[x["e2e_ms"] for x in records];tps=[x["tokens_per_second"] for x in records]
    report={"benchmark":"phase11-transformers-local-v1","serving_backend":"transformers-4bit-fallback","production_endpoint":"vLLM OpenAI-compatible via compose.yaml","gpu":torch.cuda.get_device_name(0),"driver":subprocess.run(["nvidia-smi","--query-gpu=driver_version","--format=csv,noheader"],capture_output=True,text=True,check=True).stdout.strip(),"model_path":str(args.model_path),"adapter":str(args.adapter),"adapter_sha256":directory_hash(args.adapter),"requests":len(records),"concurrency":1,"max_new_tokens":args.max_new_tokens,"ttft_ms":{"p50":round(statistics.median(ttft),3),"p95":round(percentile(ttft,.95),3)},"e2e_ms":{"p50":round(statistics.median(e2e),3),"p95":round(percentile(e2e,.95),3)},"tokens_per_second":{"mean":round(statistics.mean(tps),3),"p50":round(statistics.median(tps),3)},"peak_gpu_memory_mib":round(torch.cuda.max_memory_allocated()/1024**2,2),"records":[{k:round(v,3) if isinstance(v,float) else v for k,v in x.items()} for x in records],"limitations":["Local vLLM is represented by the separately isolated Compose service; this in-process benchmark uses the exact release adapter through Transformers because vLLM is not installed in the training environment.","Concurrency is one; production concurrency requires starting the Compose model service."]}
    args.output.parent.mkdir(parents=True,exist_ok=True);args.output.write_text(json.dumps(report,indent=2,sort_keys=True)+"\n");return report


def main():
    p=argparse.ArgumentParser();p.add_argument("--model-path",type=Path,default=Path("/home/kunyuan/.cache/huggingface/hub/models--Qwen--Qwen3-4B/snapshots/1cfa9a7208912126459214e8b04321603b3df60c"));p.add_argument("--adapter",type=Path,default=Path("artifacts/phase10/phase10-qwen3-4b-grpo-main-v6-shaped-recovery-seed42/adapter"));p.add_argument("--output",type=Path,required=True);p.add_argument("--requests",type=int,default=6);p.add_argument("--max-new-tokens",type=int,default=96);args=p.parse_args();print(json.dumps(run(args),indent=2,sort_keys=True))
if __name__=="__main__":main()
