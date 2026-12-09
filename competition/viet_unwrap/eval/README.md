# unwrap eval

Deterministic, local scoring for the Halo `ft-hf` entry: no LLM judge, no API keys. Training rows and
eval share one instruction (`../prompt.py`).

```bash
python3 eval/make_pool.py    # data/eval-pool.jsonl + report
bash eval/run_eval.sh        # base model, seeds 0 1 2 -> eval/out/report.json
MODEL=sail/Sailor2-8B-Chat ADAPTER=you/unwrap-lora bash eval/run_eval.sh
python3 eval/score.py --items eval/out/items-0.jsonl --outputs eval/out/outputs-0.jsonl
```

Env: `MODEL`, `ADAPTER`, `POOL`, `N` (300/seed), `SEEDS`, `OUT`, `BATCH`, `MAX_NEW_TOKENS`.

Per item, then averaged per seed: `fidelity` (numbers and names survive), `tell_removal` (share of
the draft's removable scanner tells gone; null when none), `chrf_gain` (chrF2 to reference minus
chrF2 of the draft), `clean_ok` (clean items edited at most 5%), `pass_rate` (fidelity plus clean_ok,
or tell_removal >= 0.5 and chrf_gain > 0; with no removable tell, fidelity and chrf_gain > 0).
Length ratio and empty rate are reported too.

Each seed draws its own N items (~20% clean), so base and fine-tune see identical items; decoding is
greedy. `value` is mean pass_rate, `components` carry mean/std over seeds, breakdowns are means.
Gold pairs from `pairs.md` are test-only.

Limits: one GPU, greedy decoding, character-metric proxy; compare checkpoints, not writers.
