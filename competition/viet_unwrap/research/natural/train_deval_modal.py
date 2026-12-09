#!/usr/bin/env python3
"""Fine-tune D_eval (xlm-roberta-large) on the balanced deval split and score texts with it.

CLI (repo root; the Modal CLI lives in the same venv as `modal run`):
    modal run research/natural/train_deval_modal.py::train --seed 0
    modal run research/natural/train_deval_modal.py::train --split dsel --name dselx --seed 0
    modal run research/natural/train_deval_modal.py::score \
        --in-path /tmp/deval-texts.jsonl \
        --model-dir research/natural/models/deval-seed0 \
        --out-path research/natural/cache/deval-seed0.jsonl

train builds the balanced jsonl for --split locally with detectors.build_balanced, uploads it
to the halo-runs Volume, runs the fine-tune on one H100, then downloads the model to
research/natural/models/<name>-seed<k>/. Defaults (--split deval --name deval) keep the
deval-seed<k> paths and cache names of the original run.

score uploads a labeled texts jsonl (detectors.py export-texts), scores it on the GPU and
appends the cache lines to --out-path. Point --out-path at research/natural/cache/<name>-seed<k>.jsonl
so detectors.deval_p_llm (or dselx_p_llm) reads them; every line is {"k": md5(nfc(text)), "v": P(LLM)}.

Label 1 is LLM text, label 0 human text. The remote paths are under /mnt/halo, the Volume
mount; uploads and downloads go through `modal volume`, so no corpus is baked into the image.
"""

import json
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path

import modal

APP_NAME = "viet-unwrap-deval"
VOLUME_NAME = "halo-runs"
MOUNT = "/mnt/halo"
DATA_ROOT = f"{MOUNT}/natural"
MODEL = "FacebookAI/xlm-roberta-large"
GPU = "H100"
MAX_LEN = 512
# One pin for the whole image: xlm-roberta, Trainer and the padding collator all match this
# stack, and torch 2.5.1 is the CUDA 12.4 wheel that runs on the Hopper image.
PINNED = (
    "torch==2.5.1",
    "transformers==4.46.3",
    "accelerate==1.1.1",
    "scikit-learn==1.5.2",
    "sentencepiece==0.2.0",
)
NATURAL_DIR = Path(__file__).resolve().parent
LOCAL_MODELS = NATURAL_DIR / "models"
if str(NATURAL_DIR) not in sys.path:
    sys.path.insert(0, str(NATURAL_DIR))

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


@app.function(image=image, gpu=GPU, volumes={MOUNT: volume}, timeout=4 * 3600)
def train_job(seed: int = 0, name: str = "deval") -> dict:
    """2 epochs of binary classification on the balanced data for name; saves and commits."""
    import numpy as np
    from sklearn.metrics import roc_auc_score
    from sklearn.model_selection import train_test_split
    from torch.utils.data import Dataset
    from transformers import (
        AutoModelForSequenceClassification,
        AutoTokenizer,
        DataCollatorWithPadding,
        Trainer,
        TrainingArguments,
    )

    rows = [json.loads(line) for line in open(f"{DATA_ROOT}/{name}-balanced.jsonl",
                                               encoding="utf-8") if line.strip()]
    texts = [r["text"] for r in rows]
    labels = [int(r["label"]) for r in rows]
    idx_train, idx_val = train_test_split(
        np.arange(len(rows)), test_size=0.1, random_state=seed, stratify=labels
    )
    idx_train, idx_val = list(idx_train), list(idx_val)

    tok = AutoTokenizer.from_pretrained(MODEL)
    model = AutoModelForSequenceClassification.from_pretrained(MODEL, num_labels=2)
    model.config.id2label = {0: "human", 1: "llm"}
    model.config.label2id = {"human": 0, "llm": 1}

    class Texts(Dataset):
        def __init__(self, indices):
            self.indices = list(indices)

        def __len__(self):
            return len(self.indices)

        def __getitem__(self, i):
            j = self.indices[i]
            enc = tok(texts[j], truncation=True, max_length=MAX_LEN)
            enc["labels"] = labels[j]
            return enc

    train_ds, val_ds = Texts(idx_train), Texts(idx_val)
    args = TrainingArguments(
        output_dir=f"/tmp/deval-seed{seed}",
        num_train_epochs=2,
        learning_rate=1e-5,
        per_device_train_batch_size=16,
        per_device_eval_batch_size=32,
        warmup_ratio=0.06,
        weight_decay=0.01,
        logging_steps=25,
        save_strategy="no",
        bf16=True,
        seed=seed,
        report_to="none",
    )
    trainer = Trainer(
        model=model,
        args=args,
        train_dataset=train_ds,
        data_collator=DataCollatorWithPadding(tok),
        tokenizer=tok,
    )
    trainer.train()

    pred = trainer.predict(val_ds)
    logits = pred.predictions[0] if isinstance(pred.predictions, tuple) else pred.predictions
    logits = np.asarray(logits, dtype=np.float32)
    proba = np.exp(logits - logits.max(axis=1, keepdims=True))
    proba /= proba.sum(axis=1, keepdims=True)
    val_auc = float(roc_auc_score([labels[i] for i in idx_val], proba[:, 1]))
    print(f"val AUC {val_auc:.4f} (train={len(idx_train)}, val={len(idx_val)})", flush=True)

    out = Path(DATA_ROOT) / f"{name}-seed{seed}"
    out.mkdir(parents=True, exist_ok=True)
    trainer.save_model(str(out))
    tok.save_pretrained(str(out))
    volume.commit()
    print(f"saved {out}", flush=True)
    return {"seed": seed, "val_auc": val_auc, "n_train": len(idx_train), "n_val": len(idx_val)}


@app.function(image=image, gpu=GPU, volumes={MOUNT: volume}, timeout=3600)
def score_job(in_path: str, model_dir: str, out_path: str) -> int:
    """Score every unique text in a jsonl with D_eval; write cache lines to out_path."""
    import torch
    from transformers import AutoModelForSequenceClassification, AutoTokenizer

    texts, keys, seen = [], [], set()
    for line in open(in_path, encoding="utf-8"):
        line = line.strip()
        if not line:
            continue
        text = json.loads(line).get("text") or ""
        k = _key(text)
        if not text or k in seen:
            continue
        seen.add(k)
        keys.append(k)
        texts.append(text)

    tok = AutoTokenizer.from_pretrained(model_dir)
    model = AutoModelForSequenceClassification.from_pretrained(model_dir).to("cuda").eval()
    scores = []
    with torch.inference_mode():
        for start in range(0, len(texts), 32):
            enc = tok(texts[start:start + 32], return_tensors="pt", padding=True,
                      truncation=True, max_length=MAX_LEN).to("cuda")
            logits = model(**enc).logits
            scores.extend(torch.softmax(logits.float(), dim=-1)[:, 1].tolist())

    out = Path(out_path)
    out.parent.mkdir(parents=True, exist_ok=True)
    with out.open("w", encoding="utf-8") as f:
        for k, v in zip(keys, scores):
            f.write(json.dumps({"k": k, "v": float(v)}) + "\n")
    volume.commit()
    print(f"scored {len(scores)} texts -> {out}", flush=True)
    return len(scores)


@app.local_entrypoint()
def train(seed: int = 0, split: str = "deval", name: str = "deval"):
    """Build the balanced --split jsonl, upload, train on H100, download the model."""
    from detectors import build_balanced

    rows = build_balanced(split, seed=0)
    if not rows:
        raise SystemExit(f"no {split} texts yet; wait for the corpus generator")
    path = Path(tempfile.mkdtemp()) / f"{name}-balanced.jsonl"
    with path.open("w", encoding="utf-8") as f:
        for r in rows:
            row = {k: r[k] for k in ("text", "label", "register", "task", "generator")}
            f.write(json.dumps(row, ensure_ascii=False) + "\n")
    print(f"balanced {split}: {len(rows)} texts, {sum(r['label'] for r in rows)} llm", flush=True)

    _upload(path, f"{DATA_ROOT}/{name}-balanced.jsonl")
    metrics = train_job.remote(seed, name)
    print(json.dumps(metrics, ensure_ascii=False), flush=True)

    tmp = Path(tempfile.mkdtemp())
    src = _download(f"natural/{name}-seed{seed}", tmp)
    dest = LOCAL_MODELS / f"{name}-seed{seed}"
    shutil.copytree(src, dest, dirs_exist_ok=True)
    print(f"downloaded {src} -> {dest}", flush=True)


@app.local_entrypoint()
def score(in_path: str, model_dir: str, out_path: str):
    """Upload texts, score on H100, append the cache lines to out_path."""
    stem = Path(in_path).stem
    remote_in = f"{DATA_ROOT}/texts/{stem}.jsonl"
    remote_model = (str(model_dir) if str(model_dir).startswith(MOUNT)
                    else f"{DATA_ROOT}/{Path(model_dir).name}")
    remote_out = f"{DATA_ROOT}/scores/{stem}-{Path(remote_model).name}.jsonl"

    _upload(in_path, remote_in)
    n = score_job.remote(remote_in, remote_model, remote_out)

    src = _download(remote_out, Path(tempfile.mkdtemp()))
    out = Path(out_path)
    out.parent.mkdir(parents=True, exist_ok=True)
    with out.open("a", encoding="utf-8") as dst, src.open(encoding="utf-8") as f:
        shutil.copyfileobj(f, dst)
    print(f"appended {n} cache lines to {out}", flush=True)
