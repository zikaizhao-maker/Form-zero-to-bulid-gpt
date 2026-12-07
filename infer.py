"""Local inference for text completion or structured record extraction."""

import argparse
from pathlib import Path

import torch

from data import FIELDS, ROOT, make_prompt
from model import BOS, decode, encode, generate, load_checkpoint


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoint", type=Path)
    parser.add_argument("--device", choices=("cpu", "cuda"), default="cpu")
    modes = parser.add_subparsers(dest="mode", required=True)
    complete = modes.add_parser("complete")
    complete.add_argument("prefix")
    complete.add_argument("--max-new-tokens", type=int, default=120)
    complete.add_argument("--temperature", type=float, default=0.8)
    complete.add_argument("--top-k", type=int, default=20)
    complete.add_argument("--seed", type=int, default=2026)
    extract = modes.add_parser("extract")
    for field in FIELDS:
        extract.add_argument(f"--{field}", required=True)
    extract.add_argument("--field", choices=FIELDS, required=True)
    extract.add_argument("--style", choices=("get", "only", "unseen"), default="get")
    args = parser.parse_args()
    if args.device == "cuda" and not torch.cuda.is_available():
        parser.error("CUDA unavailable. This command also supports --device cpu.")
    torch.set_num_threads(2)
    default = ROOT / "results" / ("pretrain.pt" if args.mode == "complete" else "sft.pt")
    model = load_checkpoint(args.checkpoint or default, args.device)
    if args.mode == "complete":
        if not args.prefix:
            parser.error("The text prefix must not be empty.")
        tokens, _ = generate(model, encode(args.prefix), args.max_new_tokens,
                             temperature=args.temperature, top_k=args.top_k, seed=args.seed)
        print(args.prefix + decode(tokens))
    else:
        record = {key: getattr(args, key) for key in FIELDS}
        prompt = make_prompt(record, args.field, args.style)
        prefix = [BOS] + encode(prompt)
        if len(prefix) + 12 > model.config.context:
            parser.error("The record is too long for the context window.")
        tokens, _ = generate(model, prefix, 12)
        print(decode(tokens))


if __name__ == "__main__":
    main()
