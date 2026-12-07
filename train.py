"""Train the three experimental conditions and evaluate held-out data."""

import argparse
from collections import defaultdict
from dataclasses import asdict
import json
import math
from pathlib import Path
import platform
import sys
from time import perf_counter

import torch

from data import CORPUS_SHA256, ROOT, collate, make_examples, split_corpus, supervised_pair
from model import BOS, IGNORE, Config, GPT, decode, encode, generate, load_checkpoint

RESULTS = ROOT / "results"
SEED = 2026


def write_json(path, payload):
    path.write_text(json.dumps(payload, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")


def corpus_tensors(device):
    return {
        name: torch.tensor(list(part), device=device)
        for name, part in split_corpus().items()
    }


def corpus_batches(tokens, context, batch_size):
    # Each scored target occurs once. The final block can be shorter.
    windows = tokens.unfold(0, context + 1, context)
    for batch in windows.split(batch_size):
        yield batch[:, :-1], batch[:, 1:]
    tail = tokens[windows.size(0) * context:]
    if tail.numel() > 1:
        yield tail[:-1][None, :], tail[1:][None, :]


def task_batches(pairs, context, device, batch_size):
    for start in range(0, len(pairs), batch_size):
        yield collate(pairs[start:start + batch_size], context, device)


@torch.inference_mode()
def mean_loss(model, batches):
    model.eval()
    total_loss, token_count = 0.0, 0
    for inputs, targets in batches:
        count = int((targets != IGNORE).sum())
        total_loss += count * float(model(inputs, targets))
        token_count += count
    return total_loss / token_count


def save_model(path, model):
    temp = path.with_suffix(".tmp")
    torch.save({"config": asdict(model.config), "model": model.state_dict()}, temp)
    temp.replace(path)


def train(args, device):
    is_pretrain = args.stage == "pretrain"
    if args.stage == "sft":
        model = load_checkpoint(args.output / "pretrain.pt", device)
    else:
        model = GPT().to(device)
    context = model.config.context
    steps = args.steps or (1800 if is_pretrain else 850)
    batch_size = args.batch_size
    interval = args.eval_every
    rate = 0.00065 if is_pretrain else 0.00055
    optimizer = torch.optim.AdamW(model.parameters(), lr=rate, betas=(0.9, 0.95), weight_decay=0.01)
    warmup = min(60, max(1, steps // 10))
    sampler = torch.Generator(device=device if is_pretrain else "cpu").manual_seed(SEED + 1)

    if is_pretrain:
        parts = corpus_tensors(device)
        tokens = parts["train"]
        offsets = torch.arange(context + 1, device=device)

        def training_batch():
            starts = torch.randint(len(tokens) - context, (batch_size,), generator=sampler, device=device)
            windows = tokens[starts[:, None] + offsets]
            return windows[:, :-1], windows[:, 1:]

        def validation_batches():
            return corpus_batches(parts["val"], context, batch_size)

    else:
        examples = make_examples()
        train_pairs = [supervised_pair(row) for row in examples["train"]]
        val_pairs = [supervised_pair(row) for row in examples["val"]]
        # Shuffle once per epoch so each complete epoch sees every example.
        def sft_batches():
            while True:
                indices = torch.randperm(len(train_pairs), generator=sampler).tolist()
                pairs = [train_pairs[index] for index in indices]
                yield from task_batches(pairs, context, device, batch_size)

        shuffled_batches = sft_batches()

        def training_batch():
            return next(shuffled_batches)

        def validation_batches():
            return task_batches(val_pairs, context, device, batch_size)

    timer = perf_counter()
    initial = mean_loss(model, validation_batches())
    print(f"{args.stage}: step 0, val loss = {initial:.5f}", flush=True)
    history = [{"step": 0, "train_loss": None, "val_loss": initial}]
    best_loss, best_step, running_steps = math.inf, 0, 0
    running_loss = torch.zeros((), device=device)
    model.train()
    for step in range(1, steps + 1):
        if step <= warmup:
            scale = step / warmup
        else:
            fraction = (step - warmup) / (steps - warmup)
            scale = 0.15 + 0.85 * (1 + math.cos(math.pi * fraction)) / 2
        optimizer.param_groups[0]["lr"] = rate * scale
        inputs, targets = training_batch()
        optimizer.zero_grad(set_to_none=True)
        loss = model(inputs, targets)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        optimizer.step()
        running_loss += loss.detach()
        running_steps += 1
        if step % interval == 0 or step == steps:
            train_loss = float(running_loss / running_steps)
            val_loss = mean_loss(model, validation_batches())
            history.append({"step": step, "train_loss": train_loss, "val_loss": val_loss})
            if val_loss < best_loss:
                best_loss, best_step = val_loss, step
                save_model(args.output / f"{args.stage}.pt", model)
            running_loss.zero_()
            running_steps = 0
            model.train()
            print(f"{args.stage}: step {step}/{steps}, train {train_loss:.5f}, val {val_loss:.5f}", flush=True)
    metadata = {
        "stage": args.stage,
        "seed": SEED,
        "device": str(device),
        "device_name": torch.cuda.get_device_name(device) if device.type == "cuda" else platform.processor(),
        "system": platform.platform(),
        "python": platform.python_version(),
        "torch": str(torch.__version__),
        "cpu_threads": torch.get_num_threads(),
        "elapsed_seconds": perf_counter() - timer,
        "parameters": sum(parameter.numel() for parameter in model.parameters()),
        "config": asdict(model.config),
        "steps": steps,
        "batch_size": batch_size,
        "peak_lr": rate,
        "warmup_steps": warmup,
        "best_val_loss": best_loss,
        "best_step": best_step,
        "history": history,
    }
    write_json(args.output / f"{args.stage}_history.json", metadata)


def text_samples(initial, pretrained, test):
    paragraphs = [row for row in test.decode("utf-8").split("\n\n") if "\n" in row]
    rows = []
    for paragraph_index in (10, 120, 220):
        paragraph = paragraphs[paragraph_index]
        prefix = paragraph[: min(len(paragraph) - 1, 36)]
        params = dict(temperature=0.8, top_k=20, seed=SEED + paragraph_index)
        before, _ = generate(initial, encode(prefix), 160, **params)
        after, _ = generate(pretrained, encode(prefix), 160, **params)
        rows.append({"prefix": prefix, "random_init": decode(before), "pretrained": decode(after)})
    return rows


def task_scores(models, datasets):
    scores, predictions = {}, []
    for name, model in models.items():
        scores[name] = {}
        for split in ("test", "unseen"):
            examples = datasets[split]
            groups = defaultdict(lambda: {"correct": 0, "total": 0})
            for example in examples:
                tokens, ended = generate(model, [BOS] + encode(example.prompt), 12)
                answer = decode(tokens)
                correct = ended and tokens == encode(example.answer)
                result = asdict(example)
                result.update(model=name, split=split, prediction=answer, eos=ended, correct=correct)
                predictions.append(result)
                for key in ("overall", example.field, example.style):
                    groups[key]["correct"] += int(correct)
                    groups[key]["total"] += 1
            scores[name][split] = dict(groups)
            summary = groups["overall"]
            print(f"{name:8s} {split:6s} {summary['correct']}/{summary['total']}", flush=True)
    return scores, predictions


def evaluate(args, device):
    initial = GPT().to(device).eval()
    models = {name: load_checkpoint(args.output / f"{name}.pt", device) for name in ("pretrain", "sft", "scratch")}
    raw = split_corpus()
    corpus = corpus_tensors(device)
    language = {}
    for name, model in {"random_init": initial, **models}.items():
        loss = mean_loss(model, corpus_batches(corpus["test"], model.config.context, args.batch_size))
        language[name] = {"test_loss": loss, "test_ppl": math.exp(loss)}
    datasets = make_examples()
    scores, predictions = task_scores(models, datasets)
    write_json(args.output / "evaluation.json", {
        "corpus_sha256": CORPUS_SHA256,
        "corpus_bytes": {name: len(part) for name, part in raw.items()},
        "language_model": language,
        "sft_sizes": {split: len(rows) for split, rows in datasets.items()},
        "task": scores,
        "samples": text_samples(initial, models["pretrain"], raw["test"]),
    })
    with (args.output / "predictions.jsonl").open("w", encoding="utf-8", newline="\n") as stream:
        for row in predictions:
            stream.write(json.dumps(row, ensure_ascii=False) + "\n")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage", choices=("pretrain", "sft", "scratch", "evaluate"))
    parser.add_argument("--device", choices=("auto", "cpu", "cuda"), default="auto")
    parser.add_argument("--steps", type=int)
    parser.add_argument("--batch-size", type=int, default=48)
    parser.add_argument("--eval-every", type=int, default=100)
    parser.add_argument("--threads", type=int, default=4)
    parser.add_argument("--output", type=Path, default=RESULTS)
    args = parser.parse_args()
    if min(args.batch_size, args.eval_every, args.threads) < 1 or (args.steps is not None and args.steps < 1):
        parser.error("Steps, batch size, evaluation interval and threads must be positive.")
    if args.device == "cuda" and not torch.cuda.is_available():
        parser.error("CUDA unavailable. Install a CUDA build of PyTorch or choose cpu.")
    device = torch.device(
        "cuda" if args.device == "cuda" or (args.device == "auto" and torch.cuda.is_available()) else "cpu"
    )
    torch.set_num_threads(args.threads)
    torch.manual_seed(SEED)
    args.output.mkdir(parents=True, exist_ok=True)
    print(f"PyTorch {torch.__version__} / {device} / Python {sys.version.split()[0]}", flush=True)
    if args.stage == "evaluate":
        evaluate(args, device)
    else:
        train(args, device)


if __name__ == "__main__":
    main()
