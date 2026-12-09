#!/usr/bin/env python3
"""Check the cat merges at the weight level: zero blocks, scaling, and delta arithmetic.

    modal run research/natural/merge/verify_weights.py
"""
import json
from pathlib import Path

import modal

VOLUME_NAME = "halo-runs"
VOLUME_PATH = "/mnt/halo"
APP_NAME = "viet-unwrap-merge-verify"
V5 = "/mnt/halo/checkpoints/viet-unwrap-5/checkpoint-762/adapter_model.safetensors"
V3B = "/mnt/halo/checkpoints/viet-unwrap-3b/checkpoint-486/adapter_model.safetensors"
MERGED = {
    "m100": ("/mnt/halo/checkpoints/merge-v5v3b-100/adapter_model.safetensors", 1.0),
    "m70": ("/mnt/halo/checkpoints/merge-v5v3b-70/adapter_model.safetensors", 0.7),
    "m50": ("/mnt/halo/checkpoints/merge-v5v3b-50/adapter_model.safetensors", 0.5),
}

app = modal.App(APP_NAME)
image = modal.Image.debian_slim(python_version="3.12").pip_install("torch==2.8.0", "safetensors==0.6.2")
volume = modal.Volume.from_name(VOLUME_NAME, create_if_missing=True, version=2)


@app.function(image=image, volumes={VOLUME_PATH: volume}, timeout=1800, memory=16384, cpu=8)
def verify() -> dict:
    import torch
    from safetensors.torch import load_file

    v5 = load_file(V5)
    v3 = load_file(V3B)
    out = {}
    for label, (path, lam) in MERGED.items():
        merged = load_file(path)
        assert set(merged) == set(v5) == set(v3), f"{label}: key set differs"
        w5, w3 = lam, 1.0 - lam
        max_a = max_b = 0.0
        for key, tensor in merged.items():
            base = key.rsplit(".lora_", 1)[0]
            if key.endswith("lora_A.weight"):
                expect = torch.cat([w5 * 2.0 * v5[key].float(), w3 * 2.0 * v3[key].float()], dim=0)
            else:
                expect = torch.cat([v5[key].float(), v3[key].float()], dim=1)
            assert tensor.shape == expect.shape, f"{label}: {key} {tuple(tensor.shape)} != {tuple(expect.shape)}"
            diff = (tensor.float() - expect).abs().max().item()
            if key.endswith("lora_A.weight"):
                max_a = max(max_a, diff)
            else:
                max_b = max(max_b, diff)
        deltas = {}
        for key in merged:
            if not key.endswith("lora_A.weight"):
                continue
            base = key.rsplit(".lora_", 1)[0]
            if not any(tag in base for tag in ("layers.0.self_attn.q_proj", "layers.15.mlp.down_proj",
                                               "layers.15.mlp.up_proj")):
                continue
            bkey = base + ".lora_B.weight"
            got = merged[bkey].float() @ merged[key].float()
            want = (w5 * 2.0 * (v5[bkey].float() @ v5[key].float())
                    + w3 * 2.0 * (v3[bkey].float() @ v3[key].float()))
            deltas[base.split("model.")[-1]] = {
                "max_abs_diff": (got - want).abs().max().item(),
                "max_abs_delta": want.abs().max().item(),
            }
        out[label] = {"lam": lam, "tensors": len(merged), "max_abs_diff_A": max_a,
                      "max_abs_diff_B": max_b, "delta_checks": deltas,
                      "zero_block_abs_max": float(merged["base_model.model.model.layers.0.self_attn.q_proj.lora_A.weight"][64:].abs().max())}
        print(label, json.dumps(out[label])[:600], flush=True)
    return out


@app.local_entrypoint()
def main() -> None:
    result = verify.remote()
    here = Path(__file__).resolve().parent
    (here / "verify.json").write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(result, indent=2))
