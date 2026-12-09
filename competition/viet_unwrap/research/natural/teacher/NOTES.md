# Teacher distillation (v3e) — recipe of the reference run

Reference artifacts: `research/natural/race/prompts-guided.jsonl` (240 dev prompts),
`research/natural/race/raw/guided-qwen3-32b.jsonl` (raw vLLM rows),
`research/natural/race/gens/guided-qwen3-32b.jsonl` (cleaned outputs).

## Prompt

Built by `research/natural/race/make_guided_prompts.py` (unmodified):

1. `GUIDE` — the Vietnamese AI-tells pattern guide, fixed in the script.
2. `example_block` — two few-shot examples, `pick_examples()`: the shortest 25-60 syllable
   `split=engine`, `task=polish` rows in `llm-texts.jsonl`, one `social-comment` and one `forum`,
   sorted by (syllables, id), never from dev/holdout.
3. `TEMPLATE` — "Đoạn văn dưới đây do AI viết... Hãy viết lại thành {hint}..." with
   `hint` from `HINTS[register]` and `{draft}` = the LLM text.

Assembly: `GUIDE + "\n\n" + example_block + "\n\n" + task`, one user message, no system message.
The prompt file is passed to `gen_llm_modal.py::generate --prompts`.

## Generation

`research/natural/gen_llm_modal.py`, vLLM on Modal, one `H100`, tensor parallel 1,
model `Qwen/Qwen3-32B`, each prompt rendered with the model's own chat template
(`enable_thinking=False` for qwen3), `max_model_len=4096`.

Sampling: script defaults — `temperature=0.7`, `top_p=0.9`, `max_tokens=1024`, `n=1`, `seed=0`.
Evidence: the raw rows carry no sampling fields, every row has `finish_reason=stop`, and the
longest row is 567 tokens (< 1024); nothing in the run directory records an override.

Output extraction: vLLM chat completion text, `<think ...>...</think>` stripped
(`_strip_think`; the reference raw has zero think tags).

## Cleaning

`research/natural/race/convert_edit.py::clean` applied to each raw `text`:
strip; unwrap a ``` fence; drop a leading one-line wrapper such as "Đây là đoạn văn đã viết lại:"
(WRAPPER regex); drop matching surrounding quotes. Verified byte-identical to the reference gens
for all 240 rows (0 mismatches).

## Teacher data run (this job)

- Items: all `split in {engine, dsel, deval}` rows of `llm-texts.jsonl` (8663 drafts),
  rewritten as `items.jsonl` with `draft = text`; `generator`, `register`, `task`, `split` kept.
- Prompts: `make_guided_prompts.py --items teacher/items.jsonl --out teacher/prompts.jsonl`
  (its prompts carry `split: dev` unconditionally; the real split is recovered from items by id).
- Generation: one detached `gen_llm_modal.py` run, same recipe as above, output
  `teacher/raw-guided-qwen3-32b.jsonl`.
- Pairs: `teacher/make_pairs.py` applies the teacher filter (empty, meta, identical,
  length ratio 0.5-2.0) and the fidelity gate used by the race (`select_best.gate` with the
  checked-in tau: numbers, relaxed names, bge-m3 cos >= tau), then writes `pairs.jsonl`
  `{id, draft, target, register, task, source: teacher-q32}` for `build_v3c.py --raft-pairs`.
