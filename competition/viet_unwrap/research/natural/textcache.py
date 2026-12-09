#!/usr/bin/env python3
"""Append-only JSONL cache keyed by the NFC form of a text.

No CLI: imported by detectors.py and by the scorer.

A cache is research/natural/cache/<name>.jsonl with one {"k": ..., "v": ...} per line.
k is md5(nfc(text)).hexdigest(); the Modal scoring jobs (train_deval_modal.py, bino_modal.py)
use the same rule, so the files they write can be appended to a cache unchanged.
"""

import hashlib
import json
import unicodedata
from pathlib import Path

CACHE_DIR = Path(__file__).resolve().parent / "cache"


def key(text) -> str:
    """Stable content key: md5 of the NFC form, hex digest."""
    return hashlib.md5(unicodedata.normalize("NFC", text).encode("utf-8")).hexdigest()


class Cache:
    """Read-once, append-only key/value store for one scored artifact.

    The file is loaded on construction; put() keeps new rows in memory and save() appends
    them in one pass, so a killed job loses at most the rows not yet saved.
    """

    def __init__(self, name):
        if not name or "/" in name or "\\" in name or name in (".", ".."):
            raise ValueError(f"bad cache name: {name!r}")
        self.path = CACHE_DIR / f"{name}.jsonl"
        self._values = {}
        self._pending = []
        if self.path.exists():
            with self.path.open(encoding="utf-8") as f:
                for line in f:
                    line = line.strip()
                    if line:
                        row = json.loads(line)
                        self._values[row["k"]] = row["v"]

    def get(self, k):
        return self._values.get(k)

    def put(self, k, v):
        self._values[k] = v
        self._pending.append({"k": k, "v": v})

    def save(self):
        """Append the pending rows; returns the number written."""
        if not self._pending:
            return 0
        self.path.parent.mkdir(parents=True, exist_ok=True)
        with self.path.open("a", encoding="utf-8") as f:
            for row in self._pending:
                f.write(json.dumps(row, ensure_ascii=False) + "\n")
        n = len(self._pending)
        self._pending.clear()
        return n

    def __len__(self):
        return len(self._values)

    def __contains__(self, k):
        return k in self._values
