# Runbook: viet-unwrap on a Modal H100

UNVERIFIED end to end: nothing here has run against Modal yet; commands run from `viet-unwrap/`. The
secret is attached only with `USE_HF_SECRET=1`; Sailor2 is public and uploads run from this host.

## 1. Modal CLI and secret (optional)

```bash
uv tool install modal   # or pip install -U modal
modal setup
modal secret create huggingface-secret HF_TOKEN=hf_REPLACE_ME   # only for private repos
```

## 2. Smoke train (30 min timeout, max_steps 30)

```bash
modal run modal/modal_halo.py::train --smoke
```

Writes `/mnt/halo/checkpoints/viet-unwrap-smoke`; the log prints wall-clock seconds, GPU type and the
last trainer lines, so s/step reads off the step timings. 30 steps save no adapter.

## 3. Full train (3h timeout)

```bash
modal run modal/modal_halo.py::train
```

Same recipe and data; output `/mnt/halo/checkpoints/viet-unwrap-1`; Volume `halo-runs` (v2) is committed.

## 4. Eval (3h timeout): baseline, then tuned

```bash
modal run modal/modal_halo.py::evaluate
modal run modal/modal_halo.py::evaluate --adapter-dir /mnt/halo/checkpoints/viet-unwrap-3b/checkpoint-486 --n 300 --seeds "0 1 2"
```

Reports `/mnt/halo/eval/{baseline,viet-unwrap-1}/report.json`: `value` is mean pass_rate, `per_seed[].pass_rate` the per-seed points; each job prints seconds and GPU type.

## 4b. v2 package (extended pool, 15,585 rows)

```bash
modal run modal/modal_halo.py::train        # -> /checkpoints/viet-unwrap-2 (v1 stays at viet-unwrap-1)
modal run modal/modal_halo.py::evaluate --adapter-dir /mnt/halo/checkpoints/viet-unwrap-2/checkpoint-<N> \
  --n 300 --seeds "0 1 2" --out-tag v2-main
modal run modal/modal_halo.py::evaluate --pool /root/viet-unwrap/data/eval-pool-social.jsonl \
  --n 150 --seeds "0 1 2" --out-tag base-social
```

`--out-tag` writes the report under `/mnt/halo/eval-v2/<tag>` instead of the v1 `/eval/<tag>` layout, so
v1 reports are never overwritten; `--pool` takes a container path (the smoke train writes
`checkpoints/viet-unwrap-smoke-v2`). The social pool (150 rows: 120 `soc` + 30 social `keep`) is mounted
from `/tmp/eval-pool-social.jsonl` at app load. The eval timeout is 3 h: 900 greedy generations at
`max_new_tokens=400` exceed one hour on long social drafts.

## 5. Fetch and upload

```bash
modal volume get halo-runs /checkpoints/viet-unwrap-1 ./sailor2-8b-viet-unwrap
hf auth login   # once, or export HF_TOKEN
export HF_USER={{HF_USER}}
hf upload "$HF_USER/sailor2-8b-viet-unwrap" ./sailor2-8b-viet-unwrap
hf upload "$HF_USER/viet-unwrap-vi" data/halo/train.jsonl train.jsonl
hf upload "$HF_USER/viet-unwrap-vi" data/halo/dev.jsonl dev.jsonl
hf upload "$HF_USER/viet-unwrap-vi" data/eval-pool.jsonl eval-pool.jsonl
```

## 6. Fill `competition/submission.yaml`

- `run.minutes`: wall-clock of step 3, rounded up (the job prints it).
- `result.baseline` / `result.value`: `value` from the two step-4 reports.
- `result.repeats: 3`, `result.seed: 1` (recipe seed); `finetune.checkpoint`: `{{HF_USER}}/sailor2-8b-viet-unwrap`.
- `finetune.dataset` and `eval_data`: `{{HF_USER}}/viet-unwrap-vi`; keep per-seed numbers for the writeup.

## 7. Fork release

In the public fork the recipe's `dataset:` becomes `{{HF_USER}}/viet-unwrap-vi` (`train.jsonl`), replacing
`./data/halo/train.jsonl`. The submitted `run.command` / `eval_command` must run in the public Halo image
with no tokens and no installs; this Modal wrapper is not part of them.

## Known unknowns (all UNVERIFIED)
- `whitehalo launch sft <cfg> -n 1 -- --report_to=none` in the image: modal.md shows `whitehalo launch` from subprocess but not this spelling (it follows `competition/submission.yaml`).
- PyYAML round-trip of the recipe copy keeps every key Halo reads (absolute `dataset`, `output_dir`).
- `add_local_file` / `add_local_dir` mounts read-only; host `__pycache__` should be ignored.
- 900 generations (3 seeds x 300) at `max_new_tokens=400` on one H100: the eval job's 3 h timeout covers it (measured run time TBD); the 30-min smoke includes the base-model download.
- `--smoke` (bool flag) and `max_steps: 30` beside the recipe's `num_train_epochs: 2` are accepted; CLI flag names: `--adapter-dir`, `--n`, `--seeds`.
