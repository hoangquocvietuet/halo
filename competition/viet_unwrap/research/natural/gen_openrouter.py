#!/usr/bin/env python3
"""Generate the holdout prompts through OpenRouter with the shared cache and spend tracking.

    python3 research/natural/gen_openrouter.py --models openai/gpt-5.4-mini,google/gemini-3-flash \
        --split holdout --max-usd 3.0

Models are round-robined over the filtered prompts in file order. Replies come from llm.py, so
data/llm-cache.jsonl makes a rerun free and the run stops before the USD cap. Output is one jsonl
per model under research/natural/llm-raw/; existing ids are skipped, so an interrupted run resumes.
"""
import argparse
import json
import re
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent.parent
sys.path.insert(0, str(ROOT))
import common  # noqa: E402
import llm  # noqa: E402

MAX_TOKENS = 1024
TEMPERATURE = 0.7
TOP_P = 0.9


def slug_of(model):
    return re.sub(r"[^a-z0-9]+", "-", model.lower()).strip("-") or "model"


def main():
    parser = argparse.ArgumentParser(description="Generate holdout prompts via OpenRouter.")
    parser.add_argument("--models", required=True, help="comma-separated OpenRouter model ids")
    parser.add_argument("--split", default="holdout")
    parser.add_argument("--max-usd", type=float, default=3.0)
    parser.add_argument("--out-dir", default=str(HERE / "llm-raw"))
    parser.add_argument("--prompts", default=str(HERE / "prompts.jsonl"))
    parser.add_argument("--limit", type=int, default=0)
    args = parser.parse_args()

    models = [part.strip() for part in args.models.split(",") if part.strip()]
    if not models:
        raise SystemExit("--models is empty")
    wanted = {part.strip() for part in args.split.split(",") if part.strip()}
    rows = [row for row in common.load_jsonl(args.prompts)
            if not wanted or row.get("split") in wanted]
    if args.limit:
        rows = rows[:args.limit]
    if not rows:
        raise SystemExit(f"no prompts matched split={args.split!r} in {args.prompts}")

    budget = llm.Budget(usd=args.max_usd)
    clients = {}
    for model in models:
        client = llm.Client(model=model, budget_usd=None)
        client.budget = budget
        client.extra = {"top_p": TOP_P}
        client.extra_key = json.dumps(client.extra, sort_keys=True, separators=(",", ":"))
        clients[model] = client

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    handles, seen = {}, {}
    for model in models:
        path = out_dir / f"{slug_of(model)}.jsonl"
        seen[model] = {row.get("id") for row in common.load_jsonl(path)}
        handles[model] = path.open("a", encoding="utf-8")

    made, failures, consecutive = 0, 0, 0
    stopped = False
    try:
        for index, row in enumerate(rows):
            model = models[index % len(models)]
            if row["id"] in seen[model]:
                continue
            if budget.exhausted:
                stopped = True
                break
            try:
                text, usage = clients[model].chat(
                    row["messages"], temperature=TEMPERATURE, max_tokens=MAX_TOKENS)
            except llm.BudgetExceeded:
                stopped = True
                break
            except llm.LLMError as exc:
                failures += 1
                consecutive += 1
                print(f"skip {row['id']} {model}: {exc}")
                if consecutive >= 5:
                    print("five consecutive failures, stopping")
                    stopped = True
                    break
                continue
            consecutive = 0
            tokens = int(usage.get("completion_tokens") or 0)
            # Client.chat drops the provider's finish_reason; hitting the cap is the truncation signal.
            finish = "length" if tokens >= MAX_TOKENS else "stop"
            record = {"id": row["id"], "generator": model, "text": text,
                      "finish_reason": finish, "n_tokens": tokens}
            handles[model].write(json.dumps(record, ensure_ascii=False) + "\n")
            handles[model].flush()
            seen[model].add(row["id"])
            made += 1
    finally:
        for handle in handles.values():
            handle.close()

    print(f"wrote {made} rows, {failures} failures, stopped_early={stopped}")
    print(f"spent ${budget.spent_usd:.4f} of ${args.max_usd:.2f}; "
          f"tokens in/out {budget.prompt_tokens}/{budget.completion_tokens}")
    for model, client in clients.items():
        print(f"  {model}: calls {client.calls}, cache hits {client.hits}")


if __name__ == "__main__":
    main()
