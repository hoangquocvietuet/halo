#!/usr/bin/env python3
"""Generate real LLM Vietnamese replies with vLLM on Modal.

    modal run research/natural/gen_llm_modal.py::generate --model Qwen/Qwen3-14B --split dsel
    GEN_IMAGE=pip modal run research/natural/gen_llm_modal.py::generate --model openai/gpt-oss-20b --split engine
    modal run research/natural/gen_llm_modal.py::generate --model Qwen/Qwen3-14B --gpus 2 --limit 20
    modal run research/natural/gen_llm_modal.py::generate --model sail/Sailor2-8B-Chat --n 4 --split engine
    modal run research/natural/gen_llm_modal.py::check --model Qwen/Qwen3-14B

GEN_IMAGE=halo (default) builds on modal_halo.py's Halo image and installs the pinned vllm only
when that image lacks it; GEN_IMAGE=pip builds debian_slim plus the pinned wheel. Each prompt is
sent with the model's own chat template, so the output is the voice the split's generator group
actually writes. Output is research/natural/llm-raw/<model-slug>.jsonl. --lora takes an adapter
path on the mounted halo-runs volume, e.g. /mnt/halo/checkpoints/viet-unwrap-3b/checkpoint-486;
--n k samples each prompt; with k>1 every row gains `sample` (0..k-1).
"""
import json
import os
import re
import time
from pathlib import Path

import modal

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[3] if len(HERE.parents) > 3 else HERE  # the container copies this file to /root
VLLM_VERSION = "0.34.0"  # one pin for both images: current wheel; 0.11 predates Qwen3.5/Gemma4/Mistral3
HALO_FALLBACK = "public.ecr.aws/whitecircle/halo:hopper-1.3.0"
VOLUME_NAME = "halo-runs"
VOLUME_PATH = "/mnt/halo"
APP_NAME = "viet-unwrap-gen"
GPU = "H100"
TIMEOUT = 3 * 60 * 60
CHUNK = 2000

THINK = re.compile(r"<think\b[^>]*>.*?</think\s*>", re.S)
SPECIAL = re.compile(r"<\|[^|>]*\|>")


def _halo_tag():
    """Read HALO_IMAGE from modal_halo.py without importing that app."""
    try:
        source = (ROOT / "modal" / "modal_halo.py").read_text(encoding="utf-8")
    except OSError:
        return HALO_FALLBACK
    match = re.search(r'^HALO_IMAGE = "([^"]+)"', source, re.M)
    return match.group(1) if match else HALO_FALLBACK


def _env():
    return {
        "HF_HOME": VOLUME_PATH + "/hf",
        "HF_DATASETS_CACHE": VOLUME_PATH + "/hf/datasets",
        "HF_HUB_DISABLE_TELEMETRY": "1",
        "TOKENIZERS_PARALLELISM": "false",
    }


def _image():
    if os.environ.get("GEN_IMAGE", "halo") == "pip":
        return (
            modal.Image.debian_slim(python_version="3.12")
            .apt_install("git")
            .pip_install(f"vllm=={VLLM_VERSION}")
            .env(_env())
        )
    # A fresh import decides: use the Halo image when vllm is already there, install the pin otherwise.
    return (
        modal.Image.from_registry(_halo_tag())
        .entrypoint([])
        .run_commands(f"python -c 'import vllm' || python -m pip install 'vllm=={VLLM_VERSION}'")
        .env(_env())
    )


app = modal.App(APP_NAME)
image = _image()
volume = modal.Volume.from_name(VOLUME_NAME, create_if_missing=True, version=2)


def _strip_think(text):
    return THINK.sub("", text or "").strip()


def _final_answer(text):
    """gpt-oss harmony output: keep the final channel only."""
    text = _strip_think(text)
    marker = "<|channel|>final<|message|>"
    if marker in text:
        text = text.split(marker, 1)[1]
    return SPECIAL.sub("", text).strip()


def _run_vllm(model, batch, tp, max_tokens, temperature, top_p, max_model_len,
              lora="", n=1, seed=0):
    from vllm import LLM, SamplingParams
    from vllm.lora.request import LoRARequest

    # max_num_seqs caps hybrid Mamba models too (Qwen3.5/3.6 need <= the Mamba block count).
    # v3b is rank 64, so the engine has to admit an adapter that wide.
    lora_kwargs = {"enable_lora": True, "max_lora_rank": 64} if lora else {}
    llm = LLM(model=model, tensor_parallel_size=tp, max_model_len=max_model_len,
              trust_remote_code=True, dtype="bfloat16", max_num_seqs=256, **lora_kwargs)
    template_kwargs = {"enable_thinking": False} if "qwen3" in model.lower() else None
    sampling = SamplingParams(temperature=temperature, top_p=top_p, max_tokens=max_tokens,
                              n=n, seed=seed)
    lora_request = LoRARequest("adapter", 1, lora) if lora else None
    outputs = llm.chat([item["messages"] for item in batch], sampling_params=sampling,
                       chat_template_kwargs=template_kwargs, lora_request=lora_request)
    rows = []
    for item, output in zip(batch, outputs):
        for index, choice in enumerate(output.outputs):
            text = (_final_answer(choice.text) if "gpt-oss" in model.lower()
                    else _strip_think(choice.text))
            row = {"id": item["id"], "generator": model, "text": text,
                   "finish_reason": choice.finish_reason or "stop",
                   "n_tokens": len(choice.token_ids or [])}
            if n > 1:
                row["sample"] = index
            rows.append(row)
    return rows


@app.function(image=image, gpu=GPU, volumes={VOLUME_PATH: volume}, timeout=TIMEOUT, retries=1)
def _chunk_1(model, batch, max_tokens, temperature, top_p, max_model_len,
             lora="", n=1, seed=0):
    return _run_vllm(model, batch, 1, max_tokens, temperature, top_p, max_model_len,
                     lora, n, seed)


@app.function(image=image, gpu=GPU + ":2", volumes={VOLUME_PATH: volume}, timeout=TIMEOUT, retries=1)
def _chunk_2(model, batch, max_tokens, temperature, top_p, max_model_len,
             lora="", n=1, seed=0):
    return _run_vllm(model, batch, 2, max_tokens, temperature, top_p, max_model_len,
                     lora, n, seed)


@app.function(image=image, volumes={VOLUME_PATH: volume}, timeout=900)
def _check(model):
    import json as jsonlib

    from huggingface_hub import hf_hub_download, model_info

    try:
        info = model_info(model, token=False)
        status = f"gated={getattr(info, 'gated', None)}, private={getattr(info, 'private', None)}"
    except Exception as exc:  # network or a repo that needs auth even for metadata
        status = f"model_info failed: {exc}"
    try:
        path = hf_hub_download(model, "tokenizer_config.json", token=False)
        config = jsonlib.loads(Path(path).read_text(encoding="utf-8"))
        template = config.get("chat_template")
        shape = f"chat template: yes ({len(template)} chars)" if template else "chat template: no"
    except Exception as exc:
        shape = f"tokenizer_config failed: {exc}"
    return status, shape


def slug_of(model):
    return re.sub(r"[^a-z0-9]+", "-", model.lower()).strip("-") or "model"


def load_prompts(path):
    rows = []
    with Path(path).open(encoding="utf-8") as handle:
        for line in handle:
            line = line.strip()
            if line:
                rows.append(json.loads(line))
    return rows


@app.local_entrypoint()
def generate(model: str, prompts: str = str(HERE / "prompts.jsonl"), out: str = "",
             split: str = "", max_tokens: int = 1024, temperature: float = 0.7,
             top_p: float = 0.9, max_model_len: int = 4096, gpus: int = 1, limit: int = 0,
             lora: str = "", n: int = 1, seed: int = 0):
    if gpus not in (1, 2):
        raise SystemExit("--gpus must be 1 or 2")
    if n < 1:
        raise SystemExit("--n must be >= 1")
    wanted = {part.strip() for part in split.split(",") if part.strip()}
    rows = [row for row in load_prompts(prompts) if not wanted or row.get("split") in wanted]
    if limit:
        rows = rows[:limit]
    if not rows:
        raise SystemExit(f"no prompts matched split={split!r} in {prompts}")
    target = Path(out) if out else HERE / "llm-raw" / f"{slug_of(model)}.jsonl"
    target.parent.mkdir(parents=True, exist_ok=True)
    remote = _chunk_1 if gpus == 1 else _chunk_2
    print(f"model {model}, lora {lora or 'none'}, n {n}, seed {seed}")

    started = time.monotonic()
    written = 0
    expected = len(rows) * n
    with target.open("w", encoding="utf-8") as handle:
        for start in range(0, len(rows), CHUNK):
            batch = [{"id": row["id"], "messages": row["messages"]}
                     for row in rows[start:start + CHUNK]]
            got = remote.remote(model, batch, max_tokens, temperature, top_p, max_model_len,
                                lora, n, seed)
            for row in got:
                handle.write(json.dumps(row, ensure_ascii=False) + "\n")
            written += len(got)
            print(f"  {written}/{expected} rows")
    wall = time.monotonic() - started
    print(f"wrote {written} rows -> {target}")
    print(f"wall {wall:.0f}s, GPU-seconds (wall x gpus) {wall * gpus:.0f}")


@app.local_entrypoint()
def check(model: str):
    status, shape = _check.remote(model)
    print(f"{model}: {status}; {shape}")


PASSES = ((0.0, 1, 0), (0.8, 4, 1))  # temperature, n, k offset; greedy first, samples after


@app.local_entrypoint()
def generate5(model: str, prompts: str = str(HERE / "prompts.jsonl"), out: str = "",
              max_tokens: int = 1024, max_model_len: int = 4096, lora: str = "",
              seed: int = 0):
    """One app run, two passes: greedy (k=0) then 4 samples at t=0.8 top_p=0.95 (k=1..4)."""
    rows = load_prompts(prompts)
    if not rows:
        raise SystemExit(f"no prompts in {prompts}")
    target = Path(out) if out else HERE / "raw-gen.jsonl"
    started = time.monotonic()
    with target.open("w", encoding="utf-8") as handle:
        for temperature, n, offset in PASSES:
            written = 0
            for start in range(0, len(rows), CHUNK):
                batch = [{"id": row["id"], "messages": row["messages"]}
                         for row in rows[start:start + CHUNK]]
                got = _chunk_1.remote(model, batch, max_tokens, temperature, 0.95,
                                      max_model_len, lora, n, seed)
                for row in got:
                    row["k"] = offset + row.pop("sample", 0)
                    handle.write(json.dumps(row, ensure_ascii=False) + "\n")
                written += len(got)
            handle.flush()
            print(f"pass t={temperature} n={n}: {written}/{len(rows) * n} rows", flush=True)
    wall = time.monotonic() - started
    print(f"wrote {target}; wall {wall:.0f}s, GPU-seconds {wall:.0f}")
