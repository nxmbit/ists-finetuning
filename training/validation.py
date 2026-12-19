"""Measure pooled validation F1 using the same conversion rules and Perl scripts as the benchmark."""

import json
from dataclasses import replace
from pathlib import Path

from evaluate_ists import prediction, score, write_text
from ists_converter import json_to_wa
from training.prepare_data import Example


def score_replies(examples: list[Example], replies: dict[str, str], directory: Path) -> dict[str, float]:
    """Renumber category-local IDs for pooled scoring and keep failed pairs as empty predictions."""
    directory.mkdir(parents=True, exist_ok=True)
    pairs, blocks, errors = [], [], {}
    for number, example in enumerate(examples, start=1):
        pair = replace(example.pair, id=number)
        gold = json_to_wa(pair.context(), json.loads(example.target))
        pairs.append(replace(pair, gold=gold))
        try:
            block = prediction(pair, replies[example.key], "json")
        except ValueError as exc:
            errors[example.key] = str(exc)
            block = json_to_wa(pair.context(), {"alignments": []}) + "\n"
        blocks.append(block)

    path = directory / "predictions.wa"
    write_text(path, "\n".join(blocks))
    write_text(directory / "replies.json", json.dumps(replies, ensure_ascii=False, indent=2))
    write_text(directory / "review.json", json.dumps(errors, indent=2))
    metrics = {key: float(value) for key, value in score(pairs, path).items() if key.startswith("f1_")}
    metrics.update(invalid=len(errors), pairs=len(pairs))
    write_text(directory / "metrics.json", json.dumps(metrics, indent=2))
    return metrics
