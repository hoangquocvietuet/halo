#!/usr/bin/env python3
"""Score the audit candidate pairs with bge-m3 on Modal and append them to the shared bge cache.

    python3 -c '...'  # writes pairs-bge.jsonl {a, b}
    modal run research/natural/dpo/audit/modal_bge.py::run

Local CPU encoding deadlocks at teardown and runs ~12 s/text, so the pairs that judge_select's
gate needs are embedded once on a GPU and stored under the same textcache keys.
"""
import json
import sys
from pathlib import Path

import modal

HERE = Path(__file__).resolve().parent

VOLUME_NAME = "halo-runs"

app = modal.App("viet-unwrap-audit-bge")
image = (
    modal.Image.debian_slim(python_version="3.12")
    .pip_install("sentence-transformers==5.1.1")
    .env({"HF_HOME": "/mnt/halo/hf", "HF_HUB_DISABLE_TELEMETRY": "1"})
)
volume = modal.Volume.from_name(VOLUME_NAME, create_if_missing=True, version=2)


@app.function(image=image, gpu="L4", volumes={"/mnt/halo": volume}, timeout=1800)
def score(pairs):
    import numpy as np
    from sentence_transformers import SentenceTransformer

    model = SentenceTransformer("BAAI/bge-m3", device="cuda")
    unique, seen = [], set()
    for a, b in pairs:
        for text in (a, b):
            if text not in seen:
                seen.add(text)
                unique.append(text)
    emb = model.encode(unique, batch_size=64, normalize_embeddings=True, convert_to_numpy=True,
                       show_progress_bar=False)
    index = {text: i for i, text in enumerate(unique)}
    return [float(np.clip(float(emb[index[a]] @ emb[index[b]]), -1.0, 1.0)) for a, b in pairs]


@app.local_entrypoint()
def run(pairs: str = str(HERE / "pairs-bge.jsonl"), out: str = str(HERE / "pairs-bge-scores.jsonl")):
    root = HERE.parents[3]
    sys.path.insert(0, str(root))
    sys.path.insert(0, str(root / "research" / "natural"))
    from textcache import Cache, key

    rows = [json.loads(line) for line in open(pairs, encoding="utf-8") if line.strip()]
    print(f"{len(rows)} pairs", flush=True)
    got = score.remote([(row["a"], row["b"]) for row in rows])
    cache = Cache("bge")
    for row, value in zip(rows, got):
        # cos_sim is symmetric but its cache key is not: fill the mirror key too
        cache.put(key(row["a"] + "\x00" + row["b"]), value)
        cache.put(key(row["b"] + "\x00" + row["a"]), value)
    cache.save()
    with open(out, "w", encoding="utf-8") as handle:
        for row, value in zip(rows, got):
            handle.write(json.dumps({"k": key(row["a"] + "\x00" + row["b"]), "v": value}) + "\n")
    print(f"scored {len(got)} pairs, cache {cache.path}", flush=True)
