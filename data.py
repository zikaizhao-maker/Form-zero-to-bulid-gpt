"""Public pretraining corpus and reproducible supervised records."""

from dataclasses import asdict, dataclass
from hashlib import sha256
from itertools import permutations, product
import json
from pathlib import Path
from urllib.request import urlopen

import torch

from model import BOS, EOS, IGNORE, PAD, encode

ROOT = Path(__file__).resolve().parent
DATA_DIR = ROOT / "data"
CORPUS = DATA_DIR / "tinyshakespeare.txt"
URL = "https://raw.githubusercontent.com/karpathy/char-rnn/master/data/tinyshakespeare/input.txt"
CORPUS_SHA256 = "86c4e6aa9db7c042ec79f339dcb96d42b0075e16b8fc2e86bf0ca57e2dc565ed"
FIELDS = {
    "city": ("oslo", "tokyo", "rome", "lima", "delhi", "paris", "cairo", "seoul"),
    "fruit": ("pear", "apple", "mango", "plum", "lime", "peach", "kiwi", "grape"),
    "color": ("red", "blue", "gold", "pink", "gray", "green", "black", "white"),
}
ORDERS = tuple(permutations(FIELDS))


def split_corpus():
    raw = CORPUS.read_bytes()
    if sha256(raw).hexdigest() != CORPUS_SHA256:
        raise ValueError(f"Unexpected SHA-256 for {CORPUS}.")
    # Move nominal 90% / 95% cuts to the next complete line.
    boundaries = [raw.index(b"\n", int(len(raw) * f)) + 1 for f in (0.90, 0.95)]
    cuts = [0, *boundaries, len(raw)]
    return {
        split: raw[start:end]
        for split, start, end in zip(("train", "val", "test"), cuts, cuts[1:])
    }


@dataclass(frozen=True)
class Example:
    record_id: str
    field: str
    style: str
    prompt: str
    answer: str


def make_prompt(record, field, style="get"):
    if style == "get":
        fields = ", ".join(f"{key}={value}" for key, value in record.items())
        return f"Record: {fields}\nGet {field}.\nAnswer: "
    if style == "only":
        fields = " / ".join(f"{key}={value}" for key, value in record.items())
        return f"Data: {fields}\nReturn only the {field}.\nAnswer: "
    if style == "unseen":
        fields = " | ".join(f"{key}: {value}" for key, value in record.items())
        return f"Entry [{fields}]\nWhich value is the {field}?\nAnswer: "
    raise ValueError(f"Unknown prompt style: {style}")


def make_examples():
    datasets = {split: [] for split in ("train", "val", "test", "unseen")}
    field_names = tuple(FIELDS)
    for indices in product(range(8), repeat=3):
        residue = sum(indices) % 8
        if residue == 7:
            split = "test"
        elif residue == 6:
            split = "val"
        else:
            split = "train"
        values = {k: FIELDS[k][i] for k, i in zip(field_names, indices)}
        record_id = "-".join(map(str, indices))
        for field_index, field in enumerate(field_names):
            # Vary field order across records, requested fields and wording.
            order_index = (indices[0] + 2 * indices[1] + indices[2] + field_index) % 6
            for style_offset, style in enumerate(("get", "only", "unseen")):
                if style == "unseen" and split != "test":
                    continue
                order = ORDERS[(order_index + style_offset) % len(ORDERS)]
                record = {key: values[key] for key in order}
                example = Example(record_id, field, style, make_prompt(record, field, style), values[field])
                destination = "unseen" if style == "unseen" else split
                datasets[destination].append(example)
    return datasets


def supervised_pair(example):
    prompt = [BOS] + encode(example.prompt)
    answer = encode(example.answer) + [EOS]
    return (prompt + answer)[:-1], [IGNORE] * (len(prompt) - 1) + answer


def collate(pairs, context, device):
    length = max(len(ids) for ids, _ in pairs)
    if length > context:
        raise ValueError(f"An example needs {length} positions, with context {context}.")
    inputs = [ids + [PAD] * (length - len(ids)) for ids, _ in pairs]
    targets = [labels + [IGNORE] * (length - len(labels)) for _, labels in pairs]
    return torch.tensor(inputs, device=device), torch.tensor(targets, device=device)


def main():
    DATA_DIR.mkdir(exist_ok=True)
    if not CORPUS.exists():
        with urlopen(URL, timeout=30) as response:
            raw = response.read()
        if sha256(raw).hexdigest() != CORPUS_SHA256:
            raise ValueError("Downloaded corpus did not match the recorded SHA-256.")
        CORPUS.write_bytes(raw)
    print("Pretraining bytes:", {key: len(part) for key, part in split_corpus().items()})
    for key, examples in make_examples().items():
        with (DATA_DIR / f"sft_{key}.jsonl").open("w", encoding="utf-8", newline="\n") as stream:
            for example in examples:
                stream.write(json.dumps(asdict(example), ensure_ascii=False) + "\n")
        print(f"SFT {key}: {len(examples)}")


if __name__ == "__main__":
    main()
