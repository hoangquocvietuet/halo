# DPO infrastructure (mode B preference training)

Row format, straight from `halo-private/agent-docs/data/dataset-formats.md` §Preference (DPO/SMPO):
`{"prompt": [user turns], "chosen": [{"role": "assistant", "content": ...}], "rejected": [{"role": "assistant", "content": ...}]}`.
The prompt column marks where completions start, so the prompt holds only the turns before the reply.

The DPO policy starts from a **merged** checkpoint. With `use_peft: true` Halo takes the reference model
from `model_name_or_path` with the adapter disabled, so that path must already be base + SFT adapter in
bf16 (`/mnt/halo/models/sailor2-8b-v5m`, `/mnt/halo/models/sailor2-8b-v6m`), never raw `sail/Sailor2-8B-Chat`.

Commands (from the viet-unwrap checkout, `modal` venv activated):

    modal run modal/modal_halo_pref.py::merge --adapter /mnt/halo/checkpoints/viet-unwrap-5/checkpoint-762 --name sailor2-8b-v5m
    VU_BASE=/mnt/halo/models/sailor2-8b-v5m VU_TRAIN=<pairs.jsonl> VU_RUN=dpo-viet-unwrap-b modal run modal/modal_halo_pref.py::pref_train
    VU_BASE=/mnt/halo/models/sailor2-8b-v5m modal run modal/modal_halo_pref.py::pref_smoke --max-steps 4

`pref_train` rewrites `sailor2-8b-dpo.yaml` (model, dataset, output_dir, optional max_steps) and launches
`whitehalo launch dpo <config> -n 1 -- --report_to=none`, which resolves to `halo launch preference/dpo`.
The patched config lands at `/mnt/halo/tmp/recipe-viet-unwrap-dpo.yaml`.

`smoke-pairs.jsonl` is 32 dev rows of `data/halo-v5` (mode A targets, 403 chars on average) whose rejected
side moves exactly one number; `numbers()` differs in all 32, `names()` in none. It exercises the trainer
path only: the signal is tiny and comes from the numbers, not from a real preference judgement.
`report.json` is the smoke run's measurements.
