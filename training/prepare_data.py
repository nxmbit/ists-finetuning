"""Build the same train/validation split for every model, seed and chunk mode."""

from __future__ import annotations

import argparse
import json
import random
from collections import Counter, defaultdict
from dataclasses import dataclass
from pathlib import Path
from typing import TypedDict

from evaluate_ists import (
    CHUNK_MODES,
    DOMAINS,
    ROOT,
    Pair,
    load_pairs,
    load_training_examples,
    normalize_sentence_pair,
    score_conflict,
)
from ists_converter import parse_wa


class Split(TypedDict):
    """IDs shared by all runs, with the reason for each excluded example."""

    split_seed: int
    chunks: str
    excluded: dict[str, str]
    train: list[str]
    validation: list[str]


@dataclass
class Example:
    """Keep the original annotation for scoring and the compact JSON target for SFT."""

    domain: str
    pair: Pair
    target: str

    @property
    def key(self) -> str:
        """Disambiguate sentence IDs that restart at 1 in every category."""
        return f"{self.domain}/{self.pair.id}"

    def conversation(self, instructions: str) -> dict[str, list[dict[str, str]]]:
        """Match evaluate_ists.completion and separate the supervised assistant turn."""
        return {
            "prompt": [
                {"role": "system", "content": instructions},
                {"role": "user", "content": self.pair.message()},
            ],
            "completion": [{"role": "assistant", "content": self.target}],
        }


def instructions_for(chunks: str) -> str:
    """Read the exact system prompt used by the benchmark."""
    path = ROOT / "prompts" / "training" / chunks / "sft.json.txt"
    return path.read_text(encoding="utf-8").strip()


def validation_keys(examples: list[Example], seed: int) -> set[str]:
    """Choose a grouped 10% holdout closest to the category's relation counts."""
    groups: dict[tuple[str, str], list[str]] = defaultdict(list)
    counts = {}
    total: Counter[str] = Counter()
    for example in examples:
        groups[normalize_sentence_pair(*example.pair.raw)].append(example.key)
        rows = json.loads(example.target)["alignments"]
        counts[example.key] = Counter(row["label"].split("_")[0] for row in rows)
        total.update(counts[example.key])

    size = round(len(examples) * 0.1)
    rng = random.Random(seed)
    candidates = list(groups.values())
    best_error = float("inf")
    best: set[str] = set()
    for _ in range(128):
        rng.shuffle(candidates)
        selected: set[str] = set()
        observed: Counter[str] = Counter()
        for group in candidates:
            if len(selected) + len(group) > size:
                continue
            selected.update(group)
            for key in group:
                observed.update(counts[key])
            if len(selected) == size:
                break
        error = sum((observed[label] - n * 0.1) ** 2 / n for label, n in total.items())
        if len(selected) == size and error < best_error:
            best, best_error = selected, error
    if not best:
        raise ValueError("Could not construct a grouped validation split")
    return best


def prepare(chunks: str, split_seed: int = 42) -> tuple[list[Example], list[Example], Split]:
    """Filter overlaps and contradictory targets before splitting each category once."""
    test = {normalize_sentence_pair(*pair.raw) for domain in DOMAINS
            for pair in load_pairs(domain, "system", None)}
    train, validation, excluded = [], [], {}
    for domain in DOMAINS:
        examples = []
        for record in load_training_examples(domain, chunks):
            pair = Pair(**record)
            key = f"{domain}/{pair.id}"
            if normalize_sentence_pair(*pair.raw) in test:
                excluded[key] = "test overlap"
                continue
            annotation, = parse_wa(pair.gold)
            if annotation.context != pair.context():
                raise ValueError(f"{key}: annotation and input sentences differ")
            conflict = score_conflict(annotation)
            if conflict:
                excluded[key] = conflict
                continue
            target = json.dumps(annotation.prediction_dict(), separators=(",", ":"))
            examples.append(Example(domain, pair.indexed(chunks), target))

        held_out = validation_keys(examples, split_seed)
        for example in examples:
            if example.key in held_out:
                validation.append(example)
            else:
                train.append(example)

    split: Split = {
        "split_seed": split_seed, "chunks": chunks, "excluded": excluded,
        "train": [row.key for row in train], "validation": [row.key for row in validation],
    }
    return train, validation, split


def main() -> None:
    """Export inspectable JSONL files without loading a model or installing PyTorch."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--chunks", choices=CHUNK_MODES, default="system")
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()
    output = args.output or ROOT / "training_runs" / "data" / args.chunks
    train, validation, split = prepare(args.chunks)
    instructions = instructions_for(args.chunks)
    output.mkdir(parents=True, exist_ok=True)
    (output / "split.json").write_text(json.dumps(split, indent=2), encoding="utf-8")
    for name, rows in (("train", train), ("validation", validation)):
        with (output / f"{name}.jsonl").open("w", encoding="utf-8") as file:
            for row in rows:
                print(json.dumps(row.conversation(instructions), ensure_ascii=False), file=file)
    print(f"{output}: {len(train)} train, {len(validation)} validation, {len(split['excluded'])} excluded")


if __name__ == "__main__":
    main()
