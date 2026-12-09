# Submission

## Track

- Track: ft-hf
- Model: sail/Sailor2-8B-Chat
- Category (optimization tracks): none (post-training entry)
- Reference row (optimization tracks): none
- Best-use tracks: modal, openrouter
- Team lead: @hoangquocvietuet
- Branch of the public fork that holds the final code: `work`

## What changed and why

A QLoRA adapter turns Sailor2-8B-Chat into a Vietnamese rewriter: it takes a draft that sounds
machine-written and returns the writer's own Vietnamese, keeping every fact, number and name, and
leaves naturally written text unchanged. The training set (14,242 rows, 1,497 dev) is built, not
scraped: 6,684 pair an LLM paraphrase back to the human original, 2,463 pair an LLM-voice social
rewrite back to the human text, 1,079 come from English fact notes, 443 inject one scanner-verified
tell, and 3,573 train the no-op. Training is QLoRA in Halo on one H100 80GB: 4-bit NF4 base, LoRA
r=64 on all linear projections, max_length 2048 with packing, 3 epochs, seed 1, 486 steps. A chat
model either over-edits and loses facts or leaves the tells in; this one is trained on the exact eval
instruction for minimal edits, with doing nothing allowed.

## Result

Metric: `pass_rate` (fidelity AND tell removal AND chrF gain), fraction of eval items. Base model
0.0033, adapter 0.2778 ± 0.0140 (std over seeds). One H100 80GB, bf16, greedy decoding, 300 items per
seed from the held-out 797-item pool, seeds 0, 1, 2. Adapter is checkpoint-486.

| metric | baseline | adapter |
|---|---|---|
| `fidelity` | 0.182 | 0.929 |
| `tell_removal` | 0.797 | 0.742 |
| `chrf_gain` | -0.292 | -0.084 |
| `clean_ok` | 0.000 | 0.667 |

## How to reproduce

```bash
hf download hoangquocvietuet/viet-unwrap-vi eval-pool.jsonl --repo-type dataset --local-dir competition/viet_unwrap/.eval && POOL=.eval/eval-pool.jsonl ADAPTER=hoangquocvietuet/sailor2-8b-viet-unwrap bash competition/viet_unwrap/eval/run_eval.sh
```

One GPU; drop `ADAPTER` for the base model. Training:
`whitehalo launch sft competition/viet_unwrap/recipe/sailor2-8b-unwrap.yaml -n 1 -- --report_to=none`.
Runtime: about 23 minutes on one H100 (1,367 s measured from a fresh clone, cached weights; an earlier run took 938 s), plus model download.

## What it builds on

`sail/Sailor2-8B-Chat`, Halo (`whitecircle/halo`), the teachers in `finetune.generated_with`, and the
source datasets in the dataset card.

## Limits

The tell scanner has about half a careful reader's recall, so an unknown tell scores as clean. Three
seeds of a 300-item draw leave wide intervals. 7,462 train rows are `copyrighted-experiment` text for
this experiment only, not relicensed. The metric and blind judges disagree: two later models win
80-82% of decided pairs and score 0.2344-0.2456 here against 0.2778, so this measures repair toward
one human reference, not naturalness. The adapter is Vietnamese-only, six registers, and does not fix
wrong facts, code, tables or markup.

## Acknowledgment

- Rules read and accepted by: <!-- @github-handle, YYYY-MM-DD: filled by the team lead after reading the Competition Terms and the README of this branch -->
