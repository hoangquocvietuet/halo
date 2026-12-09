"""Run the calibrated gpt-oss-120b fact checker over one shard of repair-check-prompts.jsonl.

Same image, model, GPU and sampling settings as factcheck/modal_checker.py; only the volume output is off,
so nothing already stored on the volume is rewritten.

    modal run --detach research/natural/modeb/repair/repair-check-run.py::run --limit 1700
"""
import json
import re
import time
from pathlib import Path

import modal

HERE = Path(__file__).resolve().parent
VLLM_VERSION = "0.34.0"
VOLUME_NAME = "halo-runs"
VOLUME_PATH = "/mnt/halo"
GPU = "H100"
TIMEOUT = 3 * 60 * 60
CHUNK = 80
MODEL = "openai/gpt-oss-120b"
PROMPTS = HERE / "repair-check-prompts.jsonl"
OUT = HERE / "repair-check-raw.jsonl"
LOG = HERE / "repair-check-run-log.jsonl"


def _env():
    return {
        "HF_HOME": VOLUME_PATH + "/hf",
        "HF_DATASETS_CACHE": VOLUME_PATH + "/hf/datasets",
        "HF_HUB_DISABLE_TELEMETRY": "1",
        "TOKENIZERS_PARALLELISM": "false",
    }


image = (
    modal.Image.debian_slim(python_version="3.12")
    .apt_install("git")
    .pip_install(f"vllm=={VLLM_VERSION}")
    .env(_env())
)
app = modal.App("viet-unwrap-repaircheck")
volume = modal.Volume.from_name(VOLUME_NAME, version=2)


def slug_of(model):
    return re.sub(r"[^a-z0-9]+", "-", model.lower()).strip("-") or "model"


@app.function(image=image, gpu=GPU, volumes={VOLUME_PATH: volume}, timeout=TIMEOUT)
def run_batch(model, batch, max_tokens, max_model_len, max_num_seqs, gpu_mem, vol_out):
    import torch
    from vllm import LLM, SamplingParams

    gpu = torch.cuda.get_device_name(0)
    gpu_gb = torch.cuda.get_device_properties(0).total_memory / 2**30
    started = time.monotonic()
    llm = LLM(model=model, tensor_parallel_size=1, max_model_len=max_model_len,
              trust_remote_code=True, dtype="bfloat16", max_num_seqs=max_num_seqs,
              gpu_memory_utilization=gpu_mem)
    load_s = time.monotonic() - started
    thinking = {"enable_thinking": True} if "qwen3" in model.lower() else None
    sampling = SamplingParams(temperature=0.0, max_tokens=max_tokens)
    rows = []
    started = time.monotonic()
    for i in range(0, len(batch), CHUNK):
        chunk = batch[i:i + CHUNK]
        outs = llm.chat([item["messages"] for item in chunk], sampling_params=sampling,
                        chat_template_kwargs=thinking)
        for item, out in zip(chunk, outs):
            choice = out.outputs[0]
            rows.append({"id": item["id"], "generator": model, "text": choice.text,
                         "finish_reason": choice.finish_reason or "stop",
                         "n_tokens": len(choice.token_ids or [])})
        if vol_out:
            path = Path(VOLUME_PATH) / vol_out
            path.parent.mkdir(parents=True, exist_ok=True)
            with path.open("w", encoding="utf-8") as handle:
                for row in rows:
                    handle.write(json.dumps(row, ensure_ascii=False) + "\n")
            volume.commit()
    gen_s = time.monotonic() - started
    return rows, {"gpu": gpu, "gpu_gb": round(gpu_gb), "load_s": load_s, "gen_s": gen_s}


@app.local_entrypoint()
def run(model: str = MODEL, prompts: str = str(PROMPTS), out: str = str(OUT),
        max_tokens: int = 4000, max_model_len: int = 8192, max_num_seqs: int = 32,
        gpu_mem: float = 0.92, limit: int = 0, shard: int = 0):
    rows = [json.loads(line) for line in open(prompts, encoding="utf-8") if line.strip()]
    target = Path(out)
    done = set()
    if target.exists():
        for line in target.read_text(encoding="utf-8").splitlines():
            if line.strip():
                done.add(json.loads(line)["id"])
    batch = [{"id": r["id"], "messages": r["messages"]} for r in rows if r["id"] not in done]
    if limit:
        batch = batch[:limit]
    print(f"model {model}: {len(batch)} pending of {len(rows)}, done {len(done)}")
    if not batch:
        return
    started = time.monotonic()
    vol_out = f"factcheck/repair-check-raw-s{shard}.jsonl"
    got, meta = run_batch.remote(model, batch, max_tokens, max_model_len, max_num_seqs, gpu_mem, vol_out)
    wall = time.monotonic() - started
    with target.open("a", encoding="utf-8") as handle:
        for row in got:
            handle.write(json.dumps(row, ensure_ascii=False) + "\n")
    tokens = sum(r["n_tokens"] for r in got)
    rate = tokens / meta["gen_s"] if meta["gen_s"] else 0.0
    reasons = {}
    for row in got:
        reasons[row["finish_reason"]] = reasons.get(row["finish_reason"], 0) + 1
    usd = wall / 3600 * 3.95
    print(f"device {meta['gpu']} {meta['gpu_gb']}G")
    print(f"SUMMARY model={model} rows={len(got)} wall={wall:.0f}s load={meta['load_s']:.0f}s "
          f"gen={meta['gen_s']:.0f}s tok_s={rate:.0f} usd={usd:.2f}")
    print(f"finish reasons: {reasons}")
    print(f"wrote {target}")
    with LOG.open("a", encoding="utf-8") as handle:
        handle.write(json.dumps({"model": model, "rows": len(got), "wall_s": round(wall, 1),
                                 "load_s": round(meta["load_s"], 1), "gen_s": round(meta["gen_s"], 1),
                                 "tok_s": round(rate), "usd_est": round(usd, 4),
                                 "finish_reasons": reasons, "shard": shard, "vol_out": vol_out,
                                 "at": time.strftime("%Y-%m-%dT%H:%M:%S")}) + "\n")
