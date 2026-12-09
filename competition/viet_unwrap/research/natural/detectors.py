#!/usr/bin/env python3
"""Detector probabilities, bge-m3 similarity and cache access for the natural-rewrite scorer.

CLI (repo root, with the research venv):
    .venv-research/bin/python research/natural/detectors.py train-dsel
    .venv-research/bin/python research/natural/detectors.py eval-auc --model-dir research/natural/models/deval-seed0
    .venv-research/bin/python research/natural/detectors.py export-texts --split deval --out /tmp/deval-texts.jsonl

Public API (label 1 is LLM text everywhere):
    dsel_p_llm(texts, model_path='research/natural/models/dsel.joblib') -> list[float]
    deval_p_llm(texts, model_dir='research/natural/models/deval-seed0', batch=8) -> list[float]
    dselx_p_llm(texts) -> list[float]  # neural selector on the dsel split; cache dselx-seed0
    bino_score(texts) -> list[float | None]   # reads cache 'bino' only; never computes
    cos_sim(a_texts, b_texts) -> list[float]  # bge-m3 cosine on normalized embeddings
    build_balanced(split, seed=0) -> list[dict]  # equal label counts per (register, length bin)

D_sel is TF-IDF (char_wb 2-5 plus syllable 1-3) with logistic regression, trained on the dsel
split so it never sees deval/dev/holdout generators. D_eval is the xlm-roberta-large encoder
trained by train_deval_modal.py on the deval split. Both are loaded lazily: deval_p_llm that is
fully cached never imports transformers, and bino_score never imports torch at all.

Texts are NFC-normalized before hashing, featurizing or scoring. Human texts are deduplicated by
human_id, and both classes are downsampled to equal counts per (register, length bin) so the
detectors cannot key on genre or length.
"""

import argparse
import bisect
import json
import random
import re
import sys
import unicodedata
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import common  # noqa: E402

try:
    from textcache import Cache, key
except ImportError:  # imported as research.natural.detectors
    from research.natural.textcache import Cache, key  # noqa: E402

NATURAL = Path(__file__).resolve().parent
PROMPTS = NATURAL / "prompts.jsonl"
LLM_TEXTS = NATURAL / "llm-texts.jsonl"
SPLIT_FILES = {"dev": NATURAL / "dev.jsonl", "holdout": NATURAL / "holdout.jsonl"}
SPLITS = ("dsel", "engine", "deval", "dev", "holdout")
MAX_FEATURES = 300_000
MAX_LEN = 512
BGE_MODEL = "BAAI/bge-m3"

# Letters, digit runs and punctuation as separate tokens: punctuation carries structure and
# stays visible to the syllable n-grams.
_TOKEN = re.compile(r"[^\W\d_]+|\d+|[^\w\s]")

_DSEL = {}
_SEQ = {}
_BGE = None


def _resolve(path):
    p = Path(path)
    return p if p.is_absolute() else ROOT / p


def _tokens(text):
    return _TOKEN.findall(unicodedata.normalize("NFC", text).lower())


def _ngram_text(text):
    """Lowercase syllable/punctuation tokens joined by spaces, the word-analyzer input."""
    return " ".join(_tokens(text))


# --------------------------------------------------------------------------- labeled texts


def _row(src, text, label, rid, split):
    return {
        "id": rid,
        "text": text,
        "label": int(label),
        "register": src.get("register") or "",
        "task": src.get("task") or "",
        "generator": src.get("generator") or "",
        "human_id": src.get("human_id") or "",
        "split": split,
    }


def split_texts(split):
    """LLM texts (label 1) and deduplicated human texts (label 0) for one split.

    dev and holdout use their own jsonl when it exists; the generator splits come from
    llm-texts.jsonl plus the human side of prompts.jsonl.
    """
    path = SPLIT_FILES.get(split)
    if path is not None and path.exists():
        seen, out = set(), []
        for i, r in enumerate(common.load_jsonl(path)):
            rid = r.get("id") or f"{split}-{i:05d}"
            if r.get("draft"):
                out.append(_row(r, r["draft"], 1, rid, split))
            human = r.get("human_text")
            if human:
                dedup = common.norm(human)
                if dedup and dedup not in seen:
                    seen.add(dedup)
                    out.append(_row(r, human, 0, f"{rid}-human", split))
        return out

    humans = {}
    for r in common.load_jsonl(PROMPTS) or ():
        if r.get("split") != split:
            continue
        hid = str(r.get("human_id") or r.get("id") or "")
        human = r.get("human_text") or ""
        if hid and human and hid not in humans:
            humans[hid] = _row(r, human, 0, hid, split)
    out = list(humans.values())
    for r in common.load_jsonl(LLM_TEXTS) or ():
        if r.get("split") != split or not r.get("text"):
            continue
        out.append(_row(r, r["text"], 1, r.get("id") or "", split))
    return out


def balance_rows(rows, seed=0, n_bins=8):
    """Downsample both labels to equal counts per (register, length bin)."""
    rows = [r for r in rows if common.norm(r["text"])]
    if not rows:
        return []
    lengths = [len(common.syllables_in(r["text"])) for r in rows]
    order = sorted(range(len(rows)), key=lambda i: (lengths[i], i))
    edges = [lengths[order[i * len(rows) // n_bins]] for i in range(1, n_bins)]
    cells = {}
    for r, n in zip(rows, lengths):
        cell = (r.get("register") or "", bisect.bisect_right(edges, n))
        cells.setdefault(cell, {0: [], 1: []})[r["label"]].append(r)

    rng = random.Random(seed)
    kept = []
    for cell in sorted(cells):
        groups = cells[cell]
        k = min(len(groups[0]), len(groups[1]))
        for label in (0, 1):
            group = groups[label]
            rng.shuffle(group)
            kept.extend(group[:k])
    rng.shuffle(kept)
    return kept


def build_balanced(split, seed=0):
    """Balanced labeled texts for a split; deterministic for a fixed corpus and seed."""
    return balance_rows(split_texts(split), seed=seed)


def _counts(rows):
    from collections import Counter

    c = Counter((r["register"], r["label"]) for r in rows)
    registers = sorted({register for register, _ in c})
    return ", ".join(f"{g}[{c[(g, 1)]}/{c[(g, 0)]}]" for g in registers)


# --------------------------------------------------------------------------- D_sel


def _dsel_matrices(bundle, texts):
    from scipy.sparse import hstack

    return hstack([
        bundle["char"].transform(texts),
        bundle["word"].transform([_ngram_text(t) for t in texts]),
    ]).tocsr()


def _fit_dsel(texts, labels):
    """Fit the two TF-IDF views plus logistic regression; stock sklearn objects only, so the
    joblib file loads from any module without redefining a callable."""
    from sklearn.feature_extraction.text import TfidfVectorizer
    from sklearn.linear_model import LogisticRegression

    from scipy.sparse import hstack

    char = TfidfVectorizer(analyzer="char_wb", ngram_range=(2, 5),
                           max_features=MAX_FEATURES, sublinear_tf=True)
    word = TfidfVectorizer(analyzer="word", token_pattern=r"\S+", ngram_range=(1, 3),
                           max_features=MAX_FEATURES, sublinear_tf=True)
    x = hstack([
        char.fit_transform(texts),
        word.fit_transform([_ngram_text(t) for t in texts]),
    ]).tocsr()
    clf = LogisticRegression(C=4.0, max_iter=2000, solver="liblinear")
    clf.fit(x, labels)
    return {"char": char, "word": word, "clf": clf}


def _dsel_proba(bundle, texts):
    return bundle["clf"].predict_proba(_dsel_matrices(bundle, [common.nfc(t) for t in texts]))[:, 1]


def _load_dsel(model_path):
    path = _resolve(model_path)
    if str(path) not in _DSEL:
        import joblib

        _DSEL[str(path)] = joblib.load(path)
    return _DSEL[str(path)]


def dsel_p_llm(texts, model_path="research/natural/models/dsel.joblib") -> list[float]:
    """P(LLM) from the TF-IDF selector."""
    texts = list(texts)
    if not texts:
        return []
    return [float(p) for p in _dsel_proba(_load_dsel(model_path), texts)]


# --------------------------------------------------------------------------- D_eval


def _seq_model(model_dir):
    path = _resolve(model_dir)
    if str(path) not in _SEQ:
        from transformers import AutoModelForSequenceClassification, AutoTokenizer

        tok = AutoTokenizer.from_pretrained(str(path))
        model = AutoModelForSequenceClassification.from_pretrained(str(path))
        model.eval()
        _SEQ[str(path)] = (tok, model)
    return _SEQ[str(path)]


def _deval_cache_name(model_dir):
    """The trained artifact name, deval-seed<k>; other directory names get the deval- prefix
    so a plain 'seed0' folder still lands in its own cache."""
    name = _resolve(model_dir).name
    return name if name.startswith("deval-") else "deval-" + name


def _seq_p_llm(texts, model_dir, cache_name, batch):
    """Shared encoder scorer: answer from cache_name, forward the misses on CPU."""
    texts = [common.nfc(t) for t in texts]
    if not texts:
        return []
    cache = Cache(cache_name)
    keys = [key(t) for t in texts]
    probs = [cache.get(k) for k in keys]
    todo = [(i, t, k) for i, (t, k) in enumerate(zip(texts, keys)) if probs[i] is None]

    if todo:
        import torch

        tok, model = _seq_model(model_dir)
        for start in range(0, len(todo), batch):
            chunk = todo[start:start + batch]
            enc = tok([t for _, t, _ in chunk], return_tensors="pt", padding=True,
                      truncation=True, max_length=MAX_LEN)
            with torch.no_grad():
                logits = model(**enc).logits
            scores = torch.softmax(logits.float(), dim=-1)[:, 1].tolist()
            for (i, _, k), p in zip(chunk, scores):
                probs[i] = float(p)
                cache.put(k, float(p))
            cache.save()
    return [float(p) for p in probs]


def deval_p_llm(texts, model_dir="research/natural/models/deval-seed0", batch=8) -> list[float]:
    """P(LLM) from the fine-tuned D_eval encoder, cached under deval-seed<k>."""
    return _seq_p_llm(texts, model_dir, _deval_cache_name(model_dir), batch)


def dselx_p_llm(texts) -> list[float]:
    """P(LLM) from the xlm-roberta selector trained on the dsel split; cache dselx-seed0.

    Separate from D_eval by construction: dselx only ever trains on dsel generators, so the
    data engine cannot fit the deval/dev/holdout generators. CPU, like the rest of the scorer.
    """
    return _seq_p_llm(texts, "research/natural/models/dselx-seed0", "dselx-seed0", 8)


# --------------------------------------------------------------------------- Binoculars / bge


def bino_score(texts) -> list[float | None]:
    """Binoculars scores from cache 'bino' only; None where a text was never scored."""
    cache = Cache("bino")
    return [cache.get(key(t)) for t in texts]


def _bge():
    global _BGE
    if _BGE is None:
        import torch
        from sentence_transformers import SentenceTransformer

        device = "cuda" if torch.cuda.is_available() else "cpu"
        _BGE = SentenceTransformer(BGE_MODEL, device=device)
    return _BGE


def cos_sim(a_texts, b_texts) -> list[float]:
    """Cosine similarity of bge-m3 embeddings, cached by key(a + '\\x00' + b)."""
    a_texts, b_texts = list(a_texts), list(b_texts)
    if len(a_texts) != len(b_texts):
        raise ValueError(f"cos_sim needs equal lengths, got {len(a_texts)} and {len(b_texts)}")
    if not a_texts:
        return []

    cache = Cache("bge")
    out = [None] * len(a_texts)
    todo = []
    for i, (a, b) in enumerate(zip(a_texts, b_texts)):
        k = key(a + "\x00" + b)
        v = cache.get(k)
        if v is None:
            todo.append((i, a, b, k))
        else:
            out[i] = float(v)

    if todo:
        import numpy as np

        unique = {}
        for _, a, b, _ in todo:
            unique.setdefault(a)
            unique.setdefault(b)
        embedding = _bge().encode(list(unique), batch_size=16, normalize_embeddings=True,
                                  convert_to_numpy=True, show_progress_bar=False)
        index = {text: i for i, text in enumerate(unique)}
        for i, a, b, k in todo:
            v = float(np.clip(float(embedding[index[a]] @ embedding[index[b]]), -1.0, 1.0))
            out[i] = v
            cache.put(k, v)
        cache.save()
    return [float(v) for v in out]


# --------------------------------------------------------------------------- CLI


def _auc(probs, labels):
    from sklearn.metrics import roc_auc_score

    return roc_auc_score(labels, probs)


def train_dsel(model_path="research/natural/models/dsel.joblib"):
    import joblib
    from sklearn.model_selection import StratifiedKFold

    if not LLM_TEXTS.exists():
        raise SystemExit(f"missing {LLM_TEXTS}; wait for the corpus generator")
    raw = split_texts("dsel")
    n_llm = sum(r["label"] for r in raw)
    if not n_llm:
        raise SystemExit("no dsel LLM texts")
    rows = balance_rows(raw)
    texts = [common.nfc(r["text"]) for r in rows]
    labels = [r["label"] for r in rows]
    print(f"dsel: {n_llm} llm / {len(raw) - n_llm} human -> {len(rows)} balanced")
    print(f"by register[llm/human]: {_counts(rows)}")

    folds = []
    cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=0)
    for train_idx, val_idx in cv.split(texts, labels):
        bundle = _fit_dsel([texts[i] for i in train_idx], [labels[i] for i in train_idx])
        proba = _dsel_proba(bundle, [texts[i] for i in val_idx])
        folds.append(_auc(proba, [labels[i] for i in val_idx]))
    print(f"5-fold AUC {sum(folds) / len(folds):.4f} +- "
          f"{(sum((x - sum(folds) / len(folds)) ** 2 for x in folds) / len(folds)) ** 0.5:.4f}: "
          + " ".join(f"{x:.4f}" for x in folds))

    bundle = _fit_dsel(texts, labels)
    path = _resolve(model_path)
    path.parent.mkdir(parents=True, exist_ok=True)
    joblib.dump(bundle, path, compress=3)
    print(f"saved {path}")

    for split in ("dev", "holdout"):
        eval_rows = split_texts(split)
        if not eval_rows:
            print(f"{split}: no texts yet")
            continue
        y = [r["label"] for r in eval_rows]
        proba = _dsel_proba(bundle, [r["text"] for r in eval_rows])
        print(f"{split} AUC {_auc(proba, y):.4f} (n={len(y)}, llm={sum(y)})")


def eval_auc(model_dir="research/natural/models/deval-seed0"):
    for split in ("dev", "holdout"):
        rows = split_texts(split)
        if not rows:
            print(f"{split}: no texts yet")
            continue
        y = [r["label"] for r in rows]
        probs = deval_p_llm([r["text"] for r in rows], model_dir=model_dir)
        print(f"{split} D_eval AUC {_auc(probs, y):.4f} (n={len(y)}, llm={sum(y)})")


def export_texts(split, out):
    rows = split_texts(split)
    if not rows:
        raise SystemExit(f"no {split} texts")
    path = Path(out)
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as f:
        for i, r in enumerate(rows):
            row = dict(r, id=r["id"] or f"{split}-{i:05d}")
            f.write(json.dumps(row, ensure_ascii=False) + "\n")
    print(f"wrote {len(rows)} texts to {path} ({sum(r['label'] for r in rows)} llm)")


def main():
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    sub = ap.add_subparsers(dest="cmd", required=True)
    sub.add_parser("train-dsel", help="fit D_sel and print CV/dev/holdout AUC")
    p = sub.add_parser("eval-auc", help="D_eval AUC on dev and holdout texts")
    p.add_argument("--model-dir", default="research/natural/models/deval-seed0")
    p = sub.add_parser("export-texts", help="write labeled texts as jsonl for Modal scoring")
    p.add_argument("--split", required=True, choices=SPLITS)
    p.add_argument("--out", required=True)
    args = ap.parse_args()

    if args.cmd == "train-dsel":
        train_dsel()
    elif args.cmd == "eval-auc":
        eval_auc(args.model_dir)
    else:
        export_texts(args.split, args.out)


if __name__ == "__main__":
    main()
