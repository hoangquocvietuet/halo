#!/usr/bin/env python3
"""Binoculars scores (Hans et al. 2024) for Vietnamese text on one Modal H100.

CLI (repo root):
    modal run research/natural/bino_modal.py::score \
        --in-path /tmp/deval-texts.jsonl \
        --out-path research/natural/cache/bino.jsonl
    modal run research/natural/bino_modal.py::calibrate --in-path /tmp/deval-texts.jsonl

Both entrypoints take --numerator observer|performer (default observer). observer divides the
mean observer NLL by the cross-entropy; performer, the reference Binoculars reading, uses the
performer NLL instead. The score is always a ratio, so lower still means more LLM-like.

score uploads a labeled texts jsonl (detectors.py export-texts), computes the score on the
PhoGPT pair, and appends the cache lines {"k": md5(nfc(text)), "v": score} to --out-path.
calibrate prints the AUC and the equal-error-rate threshold on deval texts, where label 1 is
LLM text. Lower score means more LLM-like, so calibrate reports AUC over -score.

Score = mean observer NLL / mean cross-entropy, both over predicted tokens (next-token shift,
padding masked), bf16, max 512 tokens. The cross term is -sum_v softmax(observer) *
log_softmax(performer) as in the reference implementation; see _bino_per_example.
"""

import json
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path

import modal

APP_NAME = "viet-unwrap-bino"
VOLUME_NAME = "halo-runs"
MOUNT = "/mnt/halo"
DATA_ROOT = f"{MOUNT}/natural"
GPU = "H100"
MAX_LEN = 512
BATCH = 8
OBSERVER = "vinai/PhoGPT-4B"
PERFORMER = "vinai/PhoGPT-4B-Chat"
# PhoGPT ships transformers-4.30-era MPT remote code: its modeling_mpt.py calls
# HFRotaryEmbedding(dim, max_position_embeddings=..., base=..., device=...) on top of
# transformers.models.llama, and its config loads through transformers.models.mpt.
# 4.40.2 still provides that legacy signature and the mpt module; the later RoPE API change
# and MPT removal break this checkpoint, so this pin is deliberate.
PINNED = (
    "torch==2.5.1",
    "transformers==4.40.2",
    "accelerate==0.34.2",
    "scikit-learn==1.5.2",
    "einops==0.8.1",
)

app = modal.App(APP_NAME)

image = (
    modal.Image.debian_slim(python_version="3.11")
    .pip_install(*PINNED)
    .env(
        {
            "HF_HOME": f"{MOUNT}/hf",
            "HF_HUB_DISABLE_TELEMETRY": "1",
            "TMPDIR": f"{MOUNT}/tmp",
        }
    )
)
volume = modal.Volume.from_name(VOLUME_NAME, create_if_missing=True, version=2)


def _modal(*args):
    """Run the Modal CLI from this interpreter's bin, so the venv is the right one."""
    exe = Path(sys.executable).with_name("modal")
    cmd = [str(exe)] if exe.exists() else [sys.executable, "-m", "modal"]
    subprocess.run([*cmd, *map(str, args)], check=True)


def _volume_path(remote):
    """Volume CLI paths are volume-relative; runtime paths carry the /mnt/halo mount."""
    remote = str(remote)
    prefix = MOUNT + "/"
    return remote[len(prefix):] if remote.startswith(prefix) else remote


def _upload(local, remote):
    _modal("volume", "put", "--force", VOLUME_NAME, str(local), _volume_path(remote))


def _download(remote, dest_dir):
    dest_dir = Path(dest_dir)
    dest_dir.mkdir(parents=True, exist_ok=True)
    remote = _volume_path(remote)
    _modal("volume", "get", VOLUME_NAME, remote, str(dest_dir))
    return dest_dir / Path(remote).name


def _key(text):
    import hashlib
    import unicodedata

    return hashlib.md5(unicodedata.normalize("NFC", text).encode("utf-8")).hexdigest()


def _load():
    import torch
    from transformers import AutoModelForCausalLM, AutoTokenizer

    tok = AutoTokenizer.from_pretrained(OBSERVER, trust_remote_code=True)
    ptok = AutoTokenizer.from_pretrained(PERFORMER, trust_remote_code=True)
    if len(tok) != len(ptok) or tok.pad_token_id != ptok.pad_token_id:
        raise RuntimeError("observer and performer tokenizers differ; Binoculars needs one tokenizer")
    if tok.pad_token_id is None:
        tok.pad_token = tok.eos_token
    tok.padding_side = "right"

    observer = AutoModelForCausalLM.from_pretrained(
        OBSERVER, trust_remote_code=True, torch_dtype=torch.bfloat16,
        device_map="cuda", low_cpu_mem_usage=True,
    ).eval()
    performer = AutoModelForCausalLM.from_pretrained(
        PERFORMER, trust_remote_code=True, torch_dtype=torch.bfloat16,
        device_map="cuda", low_cpu_mem_usage=True,
    ).eval()
    return tok, observer, performer


def _bino_per_example(observer_logits, performer_logits, ids, mask, numerator="observer"):
    """Per-text NLL / cross-entropy, or None when a text has under two tokens.

    The numerator is the observer NLL by default; numerator="performer" uses the performer NLL,
    which is what the reference Binoculars implementation calls ppl (x_ppl is the cross term).
    Cross-entropy is -sum_v softmax(observer) * log_softmax(performer), the observer-to-performer
    direction used by the reference implementation (entropy(p=observer, q=performer)).
    """
    import torch

    if numerator not in ("observer", "performer"):
        raise ValueError(f"numerator must be observer or performer, got {numerator!r}")
    observer_logits = observer_logits[:, :-1].float()
    performer_logits = performer_logits[:, :-1].float()
    targets = ids[:, 1:]
    valid = mask[:, 1:].bool()
    logp_observer = torch.log_softmax(observer_logits, dim=-1)
    logp_performer = torch.log_softmax(performer_logits, dim=-1)
    if numerator == "performer":
        nll = -logp_performer.gather(-1, targets.unsqueeze(-1)).squeeze(-1)
    else:
        nll = -logp_observer.gather(-1, targets.unsqueeze(-1)).squeeze(-1)
    cross = -(torch.softmax(observer_logits, dim=-1) * logp_performer).sum(-1)
    nll_sum = nll.masked_fill(~valid, 0.0).sum(-1).double()
    cross_sum = cross.masked_fill(~valid, 0.0).sum(-1).double()
    count = valid.sum(-1)

    out = []
    for i in range(ids.shape[0]):
        if int(count[i]) < 2 or float(cross_sum[i]) <= 0:
            out.append(None)
        else:
            out.append(float(nll_sum[i] / cross_sum[i]))
    return out


def _scores(tok, observer, performer, texts, numerator="observer"):
    """Scores in input order; None where a text is too short to score."""
    import torch

    out = []
    for start in range(0, len(texts), BATCH):
        enc = tok(texts[start:start + BATCH], return_tensors="pt", padding=True,
                  truncation=True, max_length=MAX_LEN).to("cuda")
        with torch.inference_mode():
            observer_logits = observer(**enc).logits
            performer_logits = performer(**enc).logits
        out.extend(_bino_per_example(observer_logits, performer_logits,
                                     enc["input_ids"], enc["attention_mask"],
                                     numerator=numerator))
    return out


@app.function(image=image, gpu=GPU, volumes={MOUNT: volume}, timeout=2 * 3600)
def score_job(in_path: str, out_path: str, numerator: str = "observer") -> int:
    rows = [json.loads(line) for line in open(in_path, encoding="utf-8") if line.strip()]
    texts, keys, seen = [], [], set()
    for r in rows:
        text = r.get("text") or ""
        k = _key(text)
        if not text or k in seen:
            continue
        seen.add(k)
        keys.append(k)
        texts.append(text)

    tok, observer, performer = _load()
    scores = _scores(tok, observer, performer, texts, numerator=numerator)

    out = Path(out_path)
    out.parent.mkdir(parents=True, exist_ok=True)
    with out.open("w", encoding="utf-8") as f:
        for k, v in zip(keys, scores):
            f.write(json.dumps({"k": k, "v": v}) + "\n")
    volume.commit()
    print(f"scored {len(scores)} texts ({sum(v is not None for v in scores)} nonzero) -> {out}",
          flush=True)
    return len(scores)


@app.function(image=image, gpu=GPU, volumes={MOUNT: volume}, timeout=2 * 3600)
def calibrate_job(in_path: str, numerator: str = "observer") -> dict:
    """AUC (lower score = LLM) and the equal-error-rate threshold on deval texts."""
    import numpy as np
    from sklearn.metrics import roc_auc_score

    rows = [json.loads(line) for line in open(in_path, encoding="utf-8") if line.strip()]
    rows = [r for r in rows if r.get("text") and "label" in r]
    tok, observer, performer = _load()
    raw = _scores(tok, observer, performer, [r["text"] for r in rows], numerator=numerator)
    scored = [(s, int(r["label"])) for s, r in zip(raw, rows) if s is not None]
    if not scored:
        return {"n": 0, "error": "no scorable texts"}

    scores = np.asarray([s for s, _ in scored], dtype=np.float64)
    labels = np.asarray([y for _, y in scored], dtype=np.int64)
    n_llm, n_human = int((labels == 1).sum()), int((labels == 0).sum())
    if not n_llm or not n_human:
        return {"n": len(scored), "error": "need both labels"}

    auc = float(roc_auc_score(labels, -scores))
    order = np.argsort(scores, kind="stable")
    y = labels[order]
    cum_llm = np.cumsum(y == 1)
    cum_human = np.cumsum(y == 0)
    fpr = cum_human / n_human
    fnr = (n_llm - cum_llm) / n_llm
    j = int(np.argmin(np.abs(fpr - fnr)))
    threshold = float(scores[order][j])

    result = {
        "n": len(scored),
        "llm": n_llm,
        "human": n_human,
        "auc": auc,
        "eer": float((fpr[j] + fnr[j]) / 2),
        "eer_threshold": threshold,
        "eer_fpr": float(fpr[j]),
        "eer_fnr": float(fnr[j]),
        "mean_llm": float(scores[labels == 1].mean()),
        "mean_human": float(scores[labels == 0].mean()),
    }
    print(json.dumps(result, indent=2), flush=True)
    return result


@app.local_entrypoint()
def score(in_path: str, out_path: str, numerator: str = "observer"):
    """Upload texts, score on H100, append the cache lines to out_path."""
    stem = Path(in_path).stem
    remote_in = f"{DATA_ROOT}/bino/{stem}.jsonl"
    remote_out = f"{DATA_ROOT}/bino/scores/{stem}.jsonl"

    _upload(in_path, remote_in)
    n = score_job.remote(remote_in, remote_out, numerator)

    src = _download(remote_out, Path(tempfile.mkdtemp()))
    out = Path(out_path)
    out.parent.mkdir(parents=True, exist_ok=True)
    with out.open("a", encoding="utf-8") as dst, src.open(encoding="utf-8") as f:
        shutil.copyfileobj(f, dst)
    print(f"appended {n} cache lines to {out}", flush=True)


@app.local_entrypoint()
def calibrate(in_path: str, numerator: str = "observer"):
    """Upload deval texts and print the Binoculars AUC and EER threshold."""
    stem = Path(in_path).stem
    remote_in = f"{DATA_ROOT}/bino/{stem}.jsonl"
    _upload(in_path, remote_in)
    result = calibrate_job.remote(remote_in, numerator)
    print(json.dumps(result, indent=2), flush=True)
