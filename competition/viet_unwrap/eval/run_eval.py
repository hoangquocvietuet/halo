#!/usr/bin/env python3
"""Generate and score the unwrap eval for one model: the base checkpoint, or base + LoRA adapter.

Each seed draws its own N items from the held-out pool (~20% clean) so the base model and the
fine-tune are scored on identical items per seed; decoding is greedy. Torch and transformers are
imported only here, never by score.py.

  bash eval/run_eval.sh
  MODEL=sail/Sailor2-8B-Chat ADAPTER=<hf repo or local path> bash eval/run_eval.sh
"""
import argparse
import json
import os
import random
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
from prompt import build_messages  # noqa: E402  shared instruction, source of truth for training too
from score import score_outputs  # noqa: E402

CLEAN_SHARE = 0.20
METRICS = ('pass_rate', 'fidelity', 'tell_removal', 'chrf_gain', 'clean_ok', 'empty_rate')
# Qwen3 closes a (here empty) reasoning block before a non-thinking answer, and so do its training rows.
QWEN3_THINK_CLOSE = '\x3c/think\x3e'


def _path(value):
    path = Path(value)
    return path if path.is_absolute() else ROOT / path


def _read_jsonl(path):
    with open(path, encoding='utf-8') as handle:
        return [json.loads(line) for line in handle if line.strip()]


def _write_jsonl(path, rows):
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, 'w', encoding='utf-8') as handle:
        for row in rows:
            handle.write(json.dumps(row, ensure_ascii=False) + '\n')


def sample_items(pool, n, seed):
    """Stratified seeded draw: about CLEAN_SHARE clean items (draft == reference), rest rewrites."""
    rng = random.Random(seed)
    clean = [item for item in pool if item['draft'] == item['reference']]
    others = [item for item in pool if item['draft'] != item['reference']]
    rng.shuffle(clean)
    rng.shuffle(others)
    k_clean = min(len(clean), int(round(n * CLEAN_SHARE)))
    picked = clean[:k_clean] + others[:max(0, n - k_clean)]
    if len(picked) < n:
        picked += clean[k_clean:k_clean + (n - len(picked))]
    rng.shuffle(picked)
    return picked


def _chatml(messages):
    """Fallback for a tokenizer without a chat template: Sailor2's ChatML."""
    parts = ['<|im_start|>%s\n%s<|im_end|>\n' % (m['role'], m['content']) for m in messages]
    return ''.join(parts) + '<|im_start|>assistant\n'


def render_prompt(tokenizer, item, template_kwargs=None):
    messages = build_messages(item['register'], item['draft'])
    if getattr(tokenizer, 'chat_template', None):
        return tokenizer.apply_chat_template(
            messages, tokenize=False, add_generation_prompt=True, **(template_kwargs or {}))
    return _chatml(messages)


def _qwen3_kwargs(tokenizer, model_id):
    """Qwen3 hybrid checkpoints think unless told otherwise; Sailor2 has no toggle and takes no extra kwargs."""
    template = getattr(tokenizer, 'chat_template', None) or ''
    if 'qwen3' in model_id.lower() or 'enable_thinking' in template:
        return {'enable_thinking': False}
    return None


def _strip_thinking(text):
    """Keep only the answer after Qwen3's reasoning block, which the trained rows also carry."""
    return text.rsplit(QWEN3_THINK_CLOSE, 1)[-1]


def resolve_adapter(model, adapter):
    """A local LoRA directory passed as MODEL names its base model, matching the Halo eval convention."""
    path = Path(model)
    if not adapter and (path / 'adapter_config.json').is_file():
        config = json.loads((path / 'adapter_config.json').read_text(encoding='utf-8'))
        return config.get('base_model_name_or_path') or model, str(path)
    return model, adapter


def load_model(model_id, adapter, device):
    import torch
    import transformers
    from transformers import AutoModelForCausalLM, AutoTokenizer

    tokenizer = AutoTokenizer.from_pretrained(model_id, trust_remote_code=True)
    if tokenizer.pad_token_id is None:
        tokenizer.pad_token_id = tokenizer.eos_token_id or 0
    tokenizer.padding_side = 'left'
    dtype = torch.bfloat16 if device == 'cuda' else torch.float32
    dtype_key = 'dtype' if int(transformers.__version__.split('.')[0]) >= 5 else 'torch_dtype'
    model = AutoModelForCausalLM.from_pretrained(
        model_id, trust_remote_code=True, **{dtype_key: dtype})
    if adapter:
        from peft import PeftModel
        model = PeftModel.from_pretrained(model, adapter)
    model.to(device)
    model.eval()
    return tokenizer, model


def generate(tokenizer, model, items, device, batch_size, max_new_tokens,
             template_kwargs=None, strip_thinking=False):
    import torch

    outputs = []
    for start in range(0, len(items), batch_size):
        chunk = items[start:start + batch_size]
        prompts = [render_prompt(tokenizer, item, template_kwargs) for item in chunk]
        encoded = tokenizer(prompts, return_tensors='pt', padding=True, add_special_tokens=False)
        encoded = {key: value.to(device) for key, value in encoded.items()}
        with torch.inference_mode():
            generated = model.generate(
                **encoded, max_new_tokens=max_new_tokens, do_sample=False, num_beams=1,
                pad_token_id=tokenizer.pad_token_id, eos_token_id=tokenizer.eos_token_id)
        new_tokens = generated[:, encoded['input_ids'].shape[1]:]
        texts = tokenizer.batch_decode(new_tokens, skip_special_tokens=True)
        for item, text in zip(chunk, texts):
            if strip_thinking:
                text = _strip_thinking(text)
            outputs.append({'id': item['id'], 'output': text.strip()})
        print('  %d/%d' % (min(start + batch_size, len(items)), len(items)), file=sys.stderr)
    return outputs


def _mean(values):
    values = [v for v in values if v is not None]
    return sum(values) / len(values) if values else None


def _mean_std(values):
    present = [v for v in values if v is not None]
    if not present:
        return None
    mean = sum(present) / len(present)
    var = sum((v - mean) ** 2 for v in present) / len(present)
    return {'mean': mean, 'std': var ** 0.5}


def _breakdown(per_seed, field, key):
    blocks = [report[field][key] for report in per_seed if report[field].get(key)]
    if not blocks:
        return None
    out = {'n': _mean([block['n'] for block in blocks])}
    for metric in ('pass_rate', 'fidelity', 'tell_removal', 'chrf_gain', 'clean_ok'):
        out[metric] = _mean([block.get(metric) for block in blocks])
    return out


def summarize(per_seed, seeds, model, adapter):
    components = {metric: _mean_std([report[metric] for report in per_seed]) for metric in METRICS}
    components['length_ratio_mean'] = _mean_std([report['length_ratio']['mean'] for report in per_seed])
    components['n'] = _mean_std([report['n'] for report in per_seed])
    registers = sorted({key for report in per_seed for key in report['by_register']})
    kinds = sorted({key for report in per_seed for key in report['by_kind']})
    return {
        'metric': 'pass_rate',
        'value': _mean([report['pass_rate'] for report in per_seed]),
        'seeds': seeds,
        'per_seed': per_seed,
        'components': components,
        'by_register': {key: _breakdown(per_seed, 'by_register', key) for key in registers},
        'by_kind': {key: _breakdown(per_seed, 'by_kind', key) for key in kinds},
        'model': model,
        'adapter': adapter or None,
    }


def main(argv=None):
    parser = argparse.ArgumentParser(description='Generate and score the unwrap eval for one model.')
    parser.add_argument('--model', default=os.environ.get('MODEL') or 'sail/Sailor2-8B-Chat')
    parser.add_argument('--adapter', default=os.environ.get('ADAPTER') or '')
    parser.add_argument('--pool', default=os.environ.get('POOL') or str(ROOT / 'data' / 'eval-pool.jsonl'))
    parser.add_argument('--n', type=int, default=int(os.environ.get('N') or 300))
    parser.add_argument('--seeds', default=os.environ.get('SEEDS') or '0 1 2')
    parser.add_argument('--out', default=os.environ.get('OUT') or str(ROOT / 'eval' / 'out'))
    parser.add_argument('--batch', type=int, default=int(os.environ.get('BATCH') or 8))
    parser.add_argument('--max-new-tokens', type=int, default=int(os.environ.get('MAX_NEW_TOKENS') or 400))
    args = parser.parse_args(argv)

    pool_path = _path(args.pool)
    pool = _read_jsonl(pool_path)
    if not pool:
        raise SystemExit('empty eval pool %s; run: python3 eval/make_pool.py' % pool_path)
    seeds = [int(seed) for seed in str(args.seeds).split()]
    if not seeds:
        raise SystemExit('no seeds given')

    import torch

    device = 'cuda' if torch.cuda.is_available() else 'cpu'
    model_id, adapter = resolve_adapter(args.model, args.adapter)
    print('model %s adapter %s device %s pool %d items'
          % (model_id, adapter or '-', device, len(pool)), file=sys.stderr)
    tokenizer, model = load_model(model_id, adapter, device)
    template_kwargs = _qwen3_kwargs(tokenizer, model_id)
    if template_kwargs:
        print('Qwen3 prompt: enable_thinking=False, leading think block stripped', file=sys.stderr)

    out_dir = _path(args.out)
    per_seed = []
    for seed in seeds:
        subset = sample_items(pool, args.n, seed)
        items_path = out_dir / ('items-%d.jsonl' % seed)
        _write_jsonl(items_path, subset)
        print('seed %d: %d items' % (seed, len(subset)), file=sys.stderr)
        outputs = generate(tokenizer, model, subset, device, args.batch, args.max_new_tokens,
                           template_kwargs=template_kwargs, strip_thinking=bool(template_kwargs))
        _write_jsonl(out_dir / ('outputs-%d.jsonl' % seed), outputs)
        report = score_outputs(subset, outputs)
        report['seed'] = seed
        per_seed.append(report)

    summary = summarize(per_seed, seeds, model_id, adapter)
    text = json.dumps(summary, ensure_ascii=False, indent=2)
    (out_dir / 'report.json').write_text(text + '\n', encoding='utf-8')
    print(text)
    return 0


if __name__ == '__main__':
    sys.exit(main())
