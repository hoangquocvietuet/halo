#!/usr/bin/env python3
"""Run open-weight pairwise naturalness judges with vLLM on Modal.

    modal run research/natural/judge/modal_judge.py::run --model Qwen/Qwen3-32B \
        --max-tokens 6000 --out research/natural/judge/raw-qwen3-32b.jsonl
    modal run research/natural/judge/modal_judge.py::cache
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
app = modal.App("viet-unwrap-judge")
volume = modal.Volume.from_name(VOLUME_NAME, create_if_missing=True, version=2)


@app.function(image=image, gpu=GPU, volumes={VOLUME_PATH: volume}, timeout=TIMEOUT, retries=1)
def run_batch(model, batch, max_tokens, max_model_len, max_num_seqs, gpu_mem):
    import torch
    from vllm import LLM, SamplingParams

    gpu = torch.cuda.get_device_name(0)
    gpu_gb = torch.cuda.get_device_properties(0).total_memory / 2**30
    started = time.monotonic()
    llm = LLM(model=model, tensor_parallel_size=1, max_model_len=max_model_len,
              trust_remote_code=True, dtype="bfloat16", max_num_seqs=max_num_seqs,
              gpu_memory_utilization=gpu_mem)
    load_s = time.monotonic() - started
    sampling = SamplingParams(temperature=0.0, max_tokens=max_tokens)
    started = time.monotonic()
    outs = llm.chat([item["messages"] for item in batch], sampling_params=sampling)
    gen_s = time.monotonic() - started
    rows = []
    for item, out in zip(batch, outs):
        choice = out.outputs[0]
        rows.append({"id": item["id"], "generator": model, "text": choice.text,
                     "finish_reason": choice.finish_reason or "stop",
                     "n_tokens": len(choice.token_ids or [])})
    return rows, {"gpu": gpu, "gpu_gb": round(gpu_gb), "load_s": load_s, "gen_s": gen_s}


@app.function(image=image, volumes={VOLUME_PATH: volume}, timeout=900)
def cache_listing():
    hub = Path(VOLUME_PATH) / "hf" / "hub"
    if not hub.exists():
        return []
    out = []
    for path in sorted(hub.iterdir()):
        if path.is_dir():
            size = sum(f.stat().st_size for f in path.rglob("*") if f.is_file())
            out.append(f"{path.name} {size / 2**30:.1f}G")
    return out


def slug_of(model):
    return re.sub(r"[^a-z0-9]+", "-", model.lower()).strip("-") or "model"


@app.local_entrypoint()
def cache():
    for line in cache_listing.remote():
        print(line)


@app.local_entrypoint()
def run(model: str, prompts: str = str(HERE / "prompts" / "judge-ab.jsonl"), out: str = "",
        split: str = "judge", max_tokens: int = 6000, max_model_len: int = 8192, max_num_seqs: int = 32,
        gpu_mem: float = 0.92, limit: int = 0):
    rows = [json.loads(line) for line in open(prompts, encoding="utf-8") if line.strip()]
    want = split.strip()
    batch = [{"id": r["id"], "messages": r["messages"]} for r in rows
             if not want or r.get("split") == want]
    if limit:
        batch = batch[:limit]
    if not batch:
        raise SystemExit(f"no judge rows in {prompts}")
    target = Path(out) if out else HERE / f"raw-{slug_of(model)}.jsonl"
    print(f"model {model}: {len(batch)} prompts, max_tokens {max_tokens}, max_model_len {max_model_len}")
    started = time.monotonic()
    got, meta = run_batch.remote(model, batch, max_tokens, max_model_len, max_num_seqs, gpu_mem)
    wall = time.monotonic() - started
    target.parent.mkdir(parents=True, exist_ok=True)
    with target.open("w", encoding="utf-8") as handle:
        for row in got:
            handle.write(json.dumps(row, ensure_ascii=False) + "\n")
    tokens = sum(r["n_tokens"] for r in got)
    rate = tokens / meta["gen_s"] if meta["gen_s"] else 0.0
    reasons = {}
    for row in got:
        reasons[row["finish_reason"]] = reasons.get(row["finish_reason"], 0) + 1
    print(f"device {meta['gpu']} {meta['gpu_gb']}G")
    print(f"SUMMARY model={model} rows={len(got)} wall={wall:.0f}s load={meta['load_s']:.0f}s "
          f"gen={meta['gen_s']:.0f}s tok_s={rate:.0f}")
    print(f"finish reasons: {reasons}")
    print(f"wrote {target}")


@app.function(image=image, gpu=GPU, volumes={VOLUME_PATH: volume}, timeout=TIMEOUT, retries=0)
def run_resumable(model, tag, batch, max_tokens, max_model_len, max_num_seqs, gpu_mem, chunk):
    from vllm import LLM, SamplingParams

    outdir = Path(VOLUME_PATH) / "judge-rerank" / tag
    outdir.mkdir(parents=True, exist_ok=True)
    done = set()
    for path in sorted(outdir.glob("rows-*.jsonl")):
        for line in path.open(encoding="utf-8"):
            if line.strip():
                done.add(json.loads(line)["id"])
    todo = [item for item in batch if item["id"] not in done]
    meta = {"already": len(done), "todo": len(todo)}
    if not todo:
        return meta
    started = time.monotonic()
    llm = LLM(model=model, tensor_parallel_size=1, max_model_len=max_model_len,
              trust_remote_code=True, dtype="bfloat16", max_num_seqs=max_num_seqs,
              gpu_memory_utilization=gpu_mem)
    meta["load_s"] = round(time.monotonic() - started)
    sampling = SamplingParams(temperature=0.0, max_tokens=max_tokens)
    written = tokens = 0
    gen_start = time.monotonic()
    for start in range(0, len(todo), chunk):
        part = todo[start:start + chunk]
        outs = llm.chat([item["messages"] for item in part], sampling_params=sampling)
        rows = []
        for item, out in zip(part, outs):
            choice = out.outputs[0]
            rows.append({"id": item["id"], "generator": model, "text": choice.text,
                         "finish_reason": choice.finish_reason or "stop",
                         "n_tokens": len(choice.token_ids or [])})
        with (outdir / f"rows-{len(done) + start:05d}.jsonl").open("w", encoding="utf-8") as handle:
            for row in rows:
                handle.write(json.dumps(row, ensure_ascii=False) + "\n")
        volume.commit()
        written += len(rows)
        tokens += sum(row["n_tokens"] for row in rows)
        elapsed = time.monotonic() - gen_start
        rate = tokens / elapsed if elapsed else 0.0
        eta = (len(todo) - written) * tokens / written / rate if written and rate else 0.0
        print(f"PROGRESS {written}/{len(todo)} tokens={tokens} gen_s={elapsed:.0f} "
              f"tok_s={rate:.0f} eta_s={eta:.0f}", flush=True)
    meta["gen_s"] = round(time.monotonic() - gen_start)
    meta["tokens"] = tokens
    return meta


@app.function(image=image, volumes={VOLUME_PATH: volume}, timeout=1800)
def read_resumable(tag):
    outdir = Path(VOLUME_PATH) / "judge-rerank" / tag
    rows = []
    for path in sorted(outdir.glob("rows-*.jsonl")):
        for line in path.open(encoding="utf-8"):
            if line.strip():
                rows.append(json.loads(line))
    return rows


@app.local_entrypoint()
def rerank(prompts: str, tag: str, out: str, model: str = "Qwen/Qwen3.6-35B-A3B",
           max_tokens: int = 6000, max_model_len: int = 8192, max_num_seqs: int = 30,
           gpu_mem: float = 0.94, chunk: int = 200):
    rows = [json.loads(line) for line in open(prompts, encoding="utf-8") if line.strip()]
    batch = [{"id": row["id"], "messages": row["messages"]} for row in rows]
    print(f"{len(batch)} prompts, tag {tag}, chunk {chunk}", flush=True)
    started = time.monotonic()
    meta = run_resumable.remote(model, tag, batch, max_tokens, max_model_len,
                                max_num_seqs, gpu_mem, chunk)
    print(f"meta {meta}", flush=True)
    got = read_resumable.remote(tag)
    with open(out, "w", encoding="utf-8") as handle:
        for row in got:
            handle.write(json.dumps(row, ensure_ascii=False) + "\n")
    wall = time.monotonic() - started
    tokens = sum(row["n_tokens"] for row in got)
    print(f"SUMMARY rows={len(got)} wall={wall:.0f}s tokens={tokens} wrote={out}")
