#!/usr/bin/env python3
"""Greedy dev generation for the cat-merged v5+v3b adapters, on one vLLM engine.

    modal run research/natural/merge/gen_merged.py

A copy of research/natural/gen_llm_modal.py::generate (same image pin, same chat call, greedy,
1024 tokens, 4096 context) with two changes: max_lora_rank is a parameter because the cat merge
doubles the rank, and one engine serves every adapter so the lambda=1.0 sanity run sees exactly
the same engine as v5. Writes race/gens/m70-1024.jsonl, race/gens/m50-1024.jsonl and
merge/sanity.json.
"""
import json
import sys
from pathlib import Path

import modal

HERE = Path(__file__).resolve().parent
try:
    ROOT = HERE.parents[2]
except IndexError:  # the container mounts this file alone; only the local driver needs these
    ROOT = Path("/nonexistent")
sys.path.insert(0, str(ROOT))
try:
    from prompt import build_messages  # noqa: E402
except ImportError:
    build_messages = None

VLLM_VERSION = "0.34.0"
VOLUME_NAME = "halo-runs"
VOLUME_PATH = "/mnt/halo"
APP_NAME = "viet-unwrap-gen-merge"
MODEL = "sail/Sailor2-8B-Chat"
GPU = "H100"
TIMEOUT = 3 * 60 * 60
DEV = ROOT / "research/natural/dev.jsonl"
V5 = "/mnt/halo/checkpoints/viet-unwrap-5/checkpoint-762"
M100 = "/mnt/halo/checkpoints/merge-v5v3b-100"
M70 = "/mnt/halo/checkpoints/merge-v5v3b-70"
M50 = "/mnt/halo/checkpoints/merge-v5v3b-50"
SANITY_N = 5

image = (
    modal.Image.debian_slim(python_version="3.12")
    .apt_install("git")
    .pip_install(f"vllm=={VLLM_VERSION}")
    .env({"HF_HOME": VOLUME_PATH + "/hf", "HF_DATASETS_CACHE": VOLUME_PATH + "/hf/datasets",
          "HF_HUB_DISABLE_TELEMETRY": "1", "TOKENIZERS_PARALLELISM": "false"})
)
app = modal.App(APP_NAME)
volume = modal.Volume.from_name(VOLUME_NAME, create_if_missing=True, version=2)


@app.function(image=image, gpu=GPU, volumes={VOLUME_PATH: volume}, timeout=TIMEOUT, retries=1)
def gen_plan(plan: list, max_tokens: int, max_model_len: int, max_lora_rank: int) -> list:
    from vllm import LLM, SamplingParams
    from vllm.lora.request import LoRARequest

    llm = LLM(model=MODEL, tensor_parallel_size=1, max_model_len=max_model_len, trust_remote_code=True,
              dtype="bfloat16", max_num_seqs=256, enable_lora=True, max_lora_rank=max_lora_rank)
    sampling = SamplingParams(temperature=0.0, top_p=1.0, max_tokens=max_tokens, n=1, seed=0)
    results = []
    for index, entry in enumerate(plan):
        request = LoRARequest(entry["name"], index + 1, entry["lora"]) if entry["lora"] else None
        outputs = llm.chat([row["messages"] for row in entry["rows"]], sampling_params=sampling,
                           chat_template_kwargs=None, lora_request=request)
        rows = []
        for row, output in zip(entry["rows"], outputs):
            choice = output.outputs[0]
            rows.append({"id": row["id"], "output": (choice.text or "").strip(),
                         "finish_reason": choice.finish_reason or "stop",
                         "n_tokens": len(choice.token_ids or [])})
        results.append({"name": entry["name"], "rows": rows})
        print(f"  {entry['name']}: {len(rows)} rows", flush=True)
    return results


def _dev_rows():
    rows = []
    with DEV.open(encoding="utf-8") as handle:
        for line in handle:
            if line.strip():
                rows.append(json.loads(line))
    return rows


@app.local_entrypoint()
def main(max_tokens: int = 1024, max_model_len: int = 4096, max_lora_rank: int = 256) -> None:
    dev = _dev_rows()
    prompts = [{"id": row["id"], "messages": build_messages(row["register"], row["draft"])} for row in dev]
    first = prompts[:SANITY_N]
    plan = [
        {"name": "sanity-v5", "lora": V5, "rows": first},
        {"name": "sanity-m100", "lora": M100, "rows": first},
        {"name": "m70", "lora": M70, "rows": prompts},
        {"name": "m50", "lora": M50, "rows": prompts},
    ]
    results = {block["name"]: block["rows"] for block in
               gen_plan.remote(plan, max_tokens, max_model_len, max_lora_rank)}

    gens = ROOT / "research/natural/race/gens"
    gens.mkdir(parents=True, exist_ok=True)
    summary = {}
    for name in ("m70", "m50"):
        rows = results[name]
        target = gens / f"{name}-1024.jsonl"
        with target.open("w", encoding="utf-8") as handle:
            for row in rows:
                handle.write(json.dumps({"id": row["id"], "output": row["output"]}, ensure_ascii=False) + "\n")
        empty = sum(1 for row in rows if not row["output"].strip())
        summary[name] = {"rows": len(rows), "empty": empty, "path": str(target.relative_to(ROOT)),
                         "finish": sorted({row["finish_reason"] for row in rows})}
        print(f"{name}: {len(rows)} rows, {empty} empty -> {target}", flush=True)

    ref = {row["id"]: row["output"] for row in results["sanity-v5"]}
    merged = {row["id"]: row["output"] for row in results["sanity-m100"]}
    match = [ident for ident in ref if ref[ident] == merged.get(ident)]
    sanity = {"n": len(ref), "match": len(match), "ids": sorted(ref),
              "mismatch_ids": sorted(set(ref) - set(match)),
              "v5": ref, "m100": merged}
    (HERE / "sanity.json").write_text(json.dumps(sanity, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    (HERE / "gen.json").write_text(json.dumps({"gens": summary, "sanity_match": len(match)}, indent=2) + "\n",
                                   encoding="utf-8")
    print(f"sanity lambda=1.0 vs v5: {len(match)}/{len(ref)} identical", flush=True)
    print(json.dumps(summary, indent=2))
