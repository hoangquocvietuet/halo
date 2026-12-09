"""Train and evaluate the viet-unwrap QLoRA on a Modal H100.

The image, Volume, secret and whitehalo launch route follow halo-private/human-docs/modal.md.
Local files resolve from this checkout, so `modal run` works from any directory:

    modal run modal/modal_halo.py::train            # full run, 3h timeout
    modal run modal/modal_halo.py::train --smoke    # 30 steps, 30 min timeout
    modal run modal/modal_halo.py::evaluate
    modal run modal/modal_halo.py::evaluate --adapter-dir /mnt/halo/checkpoints/viet-unwrap-1
    VU_RUN=viet-unwrap-3 VU_EPOCHS=3 modal run modal/modal_halo.py::train   # variant run from env
    VU_BASE=Qwen/Qwen3-8B VU_RECIPE=recipe/qwen3-unwrap.yaml VU_RUN=viet-unwrap-qwen3 \
        modal run modal/modal_halo.py::train   # base swap: train and eval both load VU_BASE

Set USE_HF_SECRET=1 to attach `huggingface-secret`; Sailor2 and the eval model are public, and the
adapter/dataset uploads run from the local host. The remote functions are named train_job,
train_smoke_job and eval_job because `modal run <file>::train` looks up a module global and the
local entrypoints below own the names train/evaluate.
"""

import os
import subprocess
import sys
import time
from collections import deque
from pathlib import Path

import modal

APP_NAME = "viet-unwrap-qlora"
# modal.md: H100 and H100:8 both map to the Hopper image at Halo 1.3.0.
HALO_IMAGE = "public.ecr.aws/whitecircle/halo:hopper-1.3.0"
VOLUME_NAME = "halo-runs"
SECRET_NAME = "huggingface-secret"
GPU = "H100"
# VU_BASE swaps the trained and the evaluated base together; empty keeps the Sailor2 pair.
VU_BASE = os.environ.get("VU_BASE", "")
BASE_MODEL = VU_BASE or "sail/Sailor2-8B-Chat"

LOCAL_ROOT = Path(__file__).resolve().parent.parent  # the viet-unwrap checkout
APP_ROOT = Path("/root/viet-unwrap")  # container copy; /workspace stays Halo's own tree
TRAIN_JSONL = APP_ROOT / "data/halo/train.jsonl"
DEV_JSONL = APP_ROOT / "data/halo/dev.jsonl"
# Variant runs: read on the local side and carried into the container by the image env below.
LOCAL_TRAIN = LOCAL_ROOT / os.environ.get("VU_TRAIN", "data/halo/train.jsonl")
LOCAL_DEV = LOCAL_ROOT / os.environ.get("VU_DEV", "data/halo/dev.jsonl")
RUN_NAME = os.environ.get("VU_RUN", "viet-unwrap-2")
NUM_EPOCHS = os.environ.get("VU_EPOCHS", "")
POOL_JSONL = APP_ROOT / "data/eval-pool.jsonl"
# Social-only subset (kind soc + social keep rows), built from the extended pool and mounted below.
SOCIAL_POOL_JSONL = APP_ROOT / "data/eval-pool-social.jsonl"
LOCAL_SOCIAL_POOL = Path("/tmp/eval-pool-social.jsonl")
# Optional private Threads pool: mounted only when the local file exists, never committed to the repo.
LOCAL_THREADS_POOL = Path(os.environ.get("THREADS_POOL", "/tmp/threads-eval/pool-threads.jsonl"))
THREADS_POOL_JSONL = APP_ROOT / "data/eval-pool-threads.jsonl"
SYLLABLES = APP_ROOT / "data/syllables.json"
# VU_RECIPE is repo-relative, so a base swap ships its own recipe, template and tokens.
RECIPE_REL = os.environ.get("VU_RECIPE", "recipe/sailor2-8b-unwrap.yaml")
LOCAL_RECIPE = LOCAL_ROOT / RECIPE_REL
RECIPE = APP_ROOT / RECIPE_REL
PATCHED_RECIPE = Path("/mnt/halo/tmp/recipe-viet-unwrap.yaml")
EVAL_SCRIPT = APP_ROOT / "eval/run_eval.sh"
CHECKPOINT_ROOT = Path("/mnt/halo/checkpoints")
SMOKE_STEPS = 30
EVAL_ROOT = Path("/mnt/halo/eval")
EVAL_V2_ROOT = Path("/mnt/halo/eval-v2")  # keeps v2 reports away from the v1 reports on the Volume

app = modal.App(APP_NAME)

image = (
    modal.Image.from_registry(HALO_IMAGE)
    .entrypoint([])  # modal.md: drops the image's NGC entrypoint
    # modal.md: these pins matter only on the legacy Image Builder; harmless on 2025.06+.
    .run_commands(
        "pip install --upgrade 'typing_extensions>=4.14' 'aiohttp>=3.12' 'whitehalo==1.3.0'"
    )
    .env(
        {
            "PYTHONPATH": "/workspace",
            "CUDA_DEVICE_MAX_CONNECTIONS": "1",
            "PYTORCH_CUDA_ALLOC_CONF": "expandable_segments:True",
            "HF_HOME": "/mnt/halo/hf",
            "HF_DATASETS_CACHE": "/mnt/halo/hf/datasets",
            "TMPDIR": "/mnt/halo/tmp",
            "HALO_DATA_ROOT": "/mnt/halo",
            # whitehalo.md: without a Halo-owned /.dockerenv marker the CLI falls back to
            # Docker mode and fails with `docker_not_installed`; this forces in-container mode.
            "HALO_IN_CONTAINER": "1",
            # Variant runs: the container import reads these, so _run_train sees the local values.
            "VU_RUN": RUN_NAME,
            "VU_EPOCHS": NUM_EPOCHS,
            "VU_BASE": VU_BASE,
            "VU_RECIPE": RECIPE_REL,
        }
    )
    # UNVERIFIED: add_local_file/add_local_dir are the standard Modal API (not shown in modal.md);
    # they mount read-only at app load, and local paths are taken from this file's checkout.
    .add_local_file(str(LOCAL_TRAIN), str(TRAIN_JSONL))
    .add_local_file(str(LOCAL_DEV), str(DEV_JSONL))
    .add_local_file(str(LOCAL_ROOT / "data/eval-pool.jsonl"), str(POOL_JSONL))
    .add_local_file(str(LOCAL_SOCIAL_POOL), str(SOCIAL_POOL_JSONL))
    .add_local_file(str(LOCAL_ROOT / "data/syllables.json"), str(SYLLABLES))
    .add_local_file(str(LOCAL_RECIPE), str(RECIPE))
    .add_local_file(str(LOCAL_ROOT / "prompt.py"), str(APP_ROOT / "prompt.py"))
    .add_local_file(str(LOCAL_ROOT / "common.py"), str(APP_ROOT / "common.py"))
    .add_local_file(str(LOCAL_ROOT / "viet_scan.py"), str(APP_ROOT / "viet_scan.py"))
    .add_local_dir(str(LOCAL_ROOT / "eval"), str(APP_ROOT / "eval"))
)
if LOCAL_THREADS_POOL.is_file():
    image = image.add_local_file(str(LOCAL_THREADS_POOL), str(THREADS_POOL_JSONL))

volume = modal.Volume.from_name(VOLUME_NAME, create_if_missing=True, version=2)

# Optional: Sailor2 and the eval model are public, and uploads run from the local host.
SECRETS = [modal.Secret.from_name(SECRET_NAME)] if os.environ.get("USE_HF_SECRET") == "1" else []


def _pump(command: list[str]) -> tuple[int, list[str]]:
    """Run a command, stream its output live, and return its exit code and last lines."""
    process = subprocess.Popen(
        command,
        stdout=subprocess.PIPE,
        stderr=subprocess.STDOUT,
        text=True,
        bufsize=1,
    )
    tail = deque(maxlen=40)
    for line in process.stdout or ():
        print(line, end="", flush=True)
        tail.append(line.rstrip("\n"))
    return process.wait(), list(tail)


def _run_train(smoke: bool) -> int:
    """Shared body of the full and smoke train jobs; only steps and output dir differ."""
    import yaml

    started = time.time()
    for subdir in ("hf", "hf/datasets", "tmp", "checkpoints", "eval"):
        (Path("/mnt/halo") / subdir).mkdir(parents=True, exist_ok=True)

    output_dir = CHECKPOINT_ROOT / ("viet-unwrap-smoke-v2" if smoke else RUN_NAME)
    # `dataset` cannot be overridden on the command line (human-docs/data.md), so the copied
    # recipe is rewritten to the mounted corpus and the Volume output before launch.
    # UNVERIFIED: a PyYAML round-trip of the recipe must keep every key Halo reads; compare the
    # first launch against the same recipe started locally.
    config = yaml.safe_load(RECIPE.read_text(encoding="utf-8"))
    config["dataset"] = [str(TRAIN_JSONL)]
    config["output_dir"] = str(output_dir)
    if VU_BASE:
        config["model_name_or_path"] = VU_BASE  # eval loads the same id, so both halves swap together
    if NUM_EPOCHS:
        config["num_train_epochs"] = float(NUM_EPOCHS)
    if smoke:
        # Smoke length: max_steps is an HF Trainer knob, documented for SFT smokes
        # (agent-docs/training-methods/sft.md: "set max_steps: 5"); it overrides num_train_epochs.
        config["max_steps"] = SMOKE_STEPS
    PATCHED_RECIPE.write_text(
        yaml.safe_dump(config, sort_keys=False, allow_unicode=True), encoding="utf-8"
    )

    os.chdir("/workspace")
    # UNVERIFIED: modal.md documents `whitehalo launch` from a subprocess but not this exact
    # subcommand/flag spelling; the form above mirrors competition/submission.yaml.
    command = [
        "whitehalo",
        "launch",
        "sft",
        str(PATCHED_RECIPE),
        "-n",
        "1",
        "--",
        "--report_to=none",
    ]
    returncode, tail = _pump(command)
    volume.commit()

    print(f"---- last {len(tail)} trainer lines ----", flush=True)
    for line in tail:
        print(line, flush=True)
    elapsed = time.time() - started
    print(f"train job: {elapsed:.1f}s on {GPU} (exit {returncode})", flush=True)
    return returncode


@app.function(
    image=image,
    gpu=GPU,
    volumes={"/mnt/halo": volume},
    secrets=SECRETS,
    timeout=3 * 3600,
)
def train_job() -> int:
    """Full run: the recipe as checked in (2 epochs over the pairs)."""
    return _run_train(smoke=False)


@app.function(
    image=image,
    gpu=GPU,
    volumes={"/mnt/halo": volume},
    secrets=SECRETS,
    timeout=30 * 60,
)
def train_smoke_job() -> int:
    """30 optimizer steps on the same recipe and data, to read s/step."""
    return _run_train(smoke=True)


@app.function(
    image=image,
    gpu=GPU,
    volumes={"/mnt/halo": volume},
    secrets=SECRETS,
    # 900 greedy gens x 400 tokens over long social drafts can exceed one hour.
    timeout=3 * 3600,
)
def eval_job(
    adapter_dir: str = "",
    seeds: str = "0 1 2",
    n: int = 300,
    pool: str = "",
    out_tag: str = "",
) -> str:
    """Score the base model (empty adapter_dir) or an adapter, print the JSON report, commit.

    pool: JSONL pool inside the container (empty = the extended pool at POOL_JSONL).
    out_tag: report directory under /mnt/halo/eval-v2 (empty keeps the v1 layout .../<tag>).
    """
    started = time.time()
    for subdir in ("hf", "hf/datasets", "tmp", "eval", "eval-v2"):
        (Path("/mnt/halo") / subdir).mkdir(parents=True, exist_ok=True)

    # The report of the base model lands in .../baseline, an adapter in .../<its directory name>;
    # out_tag keeps v2 runs from overwriting the v1 reports already on the Volume.
    tag = Path(adapter_dir).name if adapter_dir else "baseline"
    out_dir = (EVAL_V2_ROOT / out_tag) if out_tag else (EVAL_ROOT / tag)
    pool_path = pool or str(POOL_JSONL)
    if pool and not pool.startswith("/"):
        pool_path = str(APP_ROOT / pool)

    env = os.environ.copy()
    env.update(
        {
            "MODEL": BASE_MODEL,
            "ADAPTER": adapter_dir,
            "POOL": pool_path,
            "N": str(n),
            "SEEDS": seeds,
            "OUT": str(out_dir),
            "PYTHON": sys.executable,
        }
    )

    os.chdir("/workspace")
    result = subprocess.run(["bash", str(EVAL_SCRIPT)], env=env, check=False)
    volume.commit()

    elapsed = time.time() - started
    print(f"eval job: {elapsed:.1f}s on {GPU} (exit {result.returncode}, tag {tag})", flush=True)

    report_path = out_dir / "report.json"
    if result.returncode != 0:
        raise RuntimeError(f"eval failed with exit code {result.returncode}; report at {report_path}")
    if report_path.is_file():
        text = report_path.read_text(encoding="utf-8")
    else:
        text = f"no report at {report_path}"
    print(text, flush=True)
    return text


@app.local_entrypoint()
def train(smoke: bool = False) -> None:
    """modal run modal/modal_halo.py::train [--smoke]"""
    job = train_smoke_job if smoke else train_job
    returncode = job.remote()
    if returncode != 0:
        raise SystemExit(returncode)


@app.local_entrypoint()
def evaluate(
    adapter_dir: str = "",
    seeds: str = "0 1 2",
    n: int = 300,
    pool: str = "",
    out_tag: str = "",
) -> None:
    """modal run modal/modal_halo.py::evaluate [--adapter-dir PATH] [--seeds "0 1 2"] [--n 300]
    [--pool PATH] [--out-tag NAME]"""
    report = eval_job.remote(
        adapter_dir=adapter_dir, seeds=seeds, n=n, pool=pool, out_tag=out_tag
    )
    print(report)
