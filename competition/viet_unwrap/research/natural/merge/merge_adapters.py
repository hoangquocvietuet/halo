#!/usr/bin/env python3
"""Blend the v5 and v3b LoRAs in weight space with peft's `cat` combination, on Modal CPU.

    modal run research/natural/merge/merge_adapters.py

Writes standalone PEFT adapter dirs on the halo-runs volume (/mnt/halo/checkpoints/merge-v5v3b-<pct>)
and records the merged rank plus the compatibility checks in research/natural/merge/merge.json.
The base is loaded in float32 so the 0.7/0.3 scaling is not rounded to bf16.
"""
import json
import re
from pathlib import Path

import modal

HERE = Path(__file__).resolve().parent
# Modal mounts this file alone at /root on the remote side, so the checkout is absent there.
try:
    ROOT = HERE.parents[2]
except IndexError:
    ROOT = Path("/nonexistent")
V5_DIR = "/mnt/halo/checkpoints/viet-unwrap-5/checkpoint-762"
V3B_DIR = "/mnt/halo/checkpoints/viet-unwrap-3b/checkpoint-486"
VOLUME_NAME = "halo-runs"
VOLUME_PATH = "/mnt/halo"
APP_NAME = "viet-unwrap-merge"
HALO_FALLBACK = "public.ecr.aws/whitecircle/halo:hopper-1.3.0"


def _halo_tag():
    """Read HALO_IMAGE from modal_halo.py so the merge runs in the training image."""
    try:
        source = (ROOT / "modal" / "modal_halo.py").read_text(encoding="utf-8")
    except OSError:
        return HALO_FALLBACK
    match = re.search(r'^HALO_IMAGE = "([^"]+)"', source, re.M)
    return match.group(1) if match else HALO_FALLBACK


app = modal.App(APP_NAME)
image = (
    modal.Image.from_registry(_halo_tag())
    .entrypoint([])
    .run_commands("python -c 'import peft' || python -m pip install 'peft==0.22.0'")
    .env({"HF_HOME": VOLUME_PATH + "/hf", "HF_DATASETS_CACHE": VOLUME_PATH + "/hf/datasets",
          "HF_HUB_DISABLE_TELEMETRY": "1", "TOKENIZERS_PARALLELISM": "false"})
)
volume = modal.Volume.from_name(VOLUME_NAME, create_if_missing=True, version=2)


@app.function(image=image, volumes={VOLUME_PATH: volume}, timeout=3600, memory=49152, cpu=8)
def merge_all(v5_dir: str, v3b_dir: str, jobs: list) -> dict:
    import peft
    import torch
    import transformers
    from peft import PeftModel, get_peft_model_state_dict
    from safetensors.torch import save_file
    from transformers import AutoModelForCausalLM

    def _jsonable(value):
        """peft configs carry sets (target modules), which json cannot encode."""
        if isinstance(value, (set, frozenset)):
            return sorted(_jsonable(item) for item in value)
        if isinstance(value, dict):
            return {key: _jsonable(item) for key, item in value.items()}
        if isinstance(value, (list, tuple)):
            return [_jsonable(item) for item in value]
        return value

    configs = {}
    for name, path in (("v5", v5_dir), ("v3b", v3b_dir)):
        configs[name] = json.loads((Path(path) / "adapter_config.json").read_text(encoding="utf-8"))
    c5, c3 = configs["v5"], configs["v3b"]
    checks = {
        "base": [c5["base_model_name_or_path"], c3["base_model_name_or_path"]],
        "r": [c5["r"], c3["r"]],
        "alpha": [c5["lora_alpha"], c3["lora_alpha"]],
        "target_modules": [sorted(c5["target_modules"]), sorted(c3["target_modules"])],
    }
    assert len(set(checks["base"])) == 1, f"base differs: {checks['base']}"
    assert len(set(checks["r"])) == 1, f"r differs: {checks['r']}"
    assert len(set(checks["alpha"])) == 1, f"alpha differs: {checks['alpha']}"
    assert checks["target_modules"][0] == checks["target_modules"][1], "target modules differ"

    base_id = c5["base_model_name_or_path"]
    dtype_key = "dtype" if int(transformers.__version__.split(".")[0]) >= 5 else "torch_dtype"
    print(f"base {base_id}, peft {peft.__version__}, transformers {transformers.__version__}", flush=True)
    base = AutoModelForCausalLM.from_pretrained(
        base_id, trust_remote_code=True, low_cpu_mem_usage=True, **{dtype_key: torch.float32})
    model = PeftModel.from_pretrained(base, v5_dir, adapter_name="v5")
    model.load_adapter(v3b_dir, adapter_name="v3b")

    out = {"peft": peft.__version__, "transformers": transformers.__version__,
           "checks": checks, "merged": []}
    for job in jobs:
        name, lam = job["name"], float(job["lam"])
        model.add_weighted_adapter(["v5", "v3b"], [lam, 1.0 - lam], name, combination_type="cat")
        model.set_adapter(name)
        state = get_peft_model_state_dict(model, adapter_name=name)
        assert state, f"{name}: empty state dict"
        # Written by hand: peft's save_pretrained nests a selected adapter under its own name.
        dest = Path(job["out"])
        dest.mkdir(parents=True, exist_ok=True)
        save_file({key: value.detach().contiguous().cpu() for key, value in state.items()},
                  str(dest / "adapter_model.safetensors"), metadata={"format": "pt"})
        config = _jsonable(model.peft_config[name].to_dict())
        (dest / "adapter_config.json").write_text(
            json.dumps(config, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
        saved = json.loads((dest / "adapter_config.json").read_text(encoding="utf-8"))
        expected = checks["r"][0] + checks["r"][1]
        assert saved["r"] == expected, f"{name}: rank {saved['r']} != {expected}"
        assert saved["lora_alpha"] == expected, f"{name}: alpha {saved['lora_alpha']} != {expected}"
        assert sorted(saved["target_modules"]) == checks["target_modules"][0], f"{name}: targets changed"
        shapes = {key.rsplit(".", 2)[-2]: list(value.shape) for key, value in state.items()
                  if "layers.0.self_attn.q_proj" in key}
        out["merged"].append({
            "name": name, "lam": lam, "out": str(dest), "r": saved["r"],
            "lora_alpha": saved["lora_alpha"], "use_rslora": saved["use_rslora"],
            "target_modules": sorted(saved["target_modules"]), "tensors": len(state),
            "q_proj_shapes": shapes,
            "files": sorted(p.name for p in dest.iterdir() if p.is_file()),
            "bytes": sum(p.stat().st_size for p in dest.iterdir() if p.is_file()),
        })
        print(f"{name}: lambda {lam}, r {saved['r']}, alpha {saved['lora_alpha']}, "
              f"{len(state)} tensors, q_proj {shapes} -> {dest}", flush=True)
    volume.commit()
    return out


@app.local_entrypoint()
def main() -> None:
    jobs = [
        {"name": "merge-v5v3b-100", "lam": 1.0, "out": "/mnt/halo/checkpoints/merge-v5v3b-100"},
        {"name": "merge-v5v3b-70", "lam": 0.7, "out": "/mnt/halo/checkpoints/merge-v5v3b-70"},
        {"name": "merge-v5v3b-50", "lam": 0.5, "out": "/mnt/halo/checkpoints/merge-v5v3b-50"},
    ]
    result = merge_all.remote(V5_DIR, V3B_DIR, jobs)
    (HERE / "merge.json").write_text(json.dumps(result, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(result, ensure_ascii=False, indent=2))
