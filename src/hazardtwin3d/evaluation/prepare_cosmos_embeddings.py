"""Prepare task instruction embeddings separately from the policy and simulator."""
import argparse
import json
import pickle
from pathlib import Path
import sys


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--cosmos-root', type=Path, default=(Path.home() / "VLA/cosmos-policy"))
    p.add_argument('--dataset', type=Path, required=True)
    p.add_argument('--output', type=Path, required=True)
    p.add_argument('--t5-model', required=True, help='Local google-t5/t5-11b directory')
    p.add_argument('--device', default='cpu', help='CPU avoids competing for policy VRAM; cuda supported')
    args = p.parse_args()
    sys.path.insert(0, str(args.cosmos_root))
    from cosmos_policy._src.predict2.inference.get_t5_emb import CosmosT5TextEncoder
    rows = [json.loads(line) for line in (args.dataset / 'meta/tasks.jsonl').read_text(encoding='utf-8-sig').splitlines() if line.strip()]
    encoder = CosmosT5TextEncoder(model_name=args.t5_model, device=args.device, local_files_only=True)
    cache = {}
    if args.output.exists():
        with args.output.open('rb') as f:
            cache = pickle.load(f)
    for prompt in dict.fromkeys(row['instruction'] for row in rows):
        if prompt not in cache:
            cache[prompt] = encoder.encode_prompts(prompt).cpu()
            print(f'Encoded {len(cache)} instructions', flush=True)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    temporary = args.output.with_suffix(args.output.suffix + '.tmp')
    with temporary.open('wb') as f:
        pickle.dump(cache, f)
    temporary.replace(args.output)


if __name__ == '__main__':
    main()
