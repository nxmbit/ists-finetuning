"""Rank a saved training grid by best pooled validation F1 Type + Score (no penalty)."""

from __future__ import annotations

import argparse
import json
import os
from dataclasses import asdict, dataclass, replace
from itertools import product
from pathlib import Path

import yaml

from training.config import METRIC, Method


@dataclass(frozen=True)
class Grid:
    """Ordered Cartesian product of method settings, with a shared training seed."""

    seed: int
    parameters: dict[str, list[int | float]]
    max_parallel: int | None = None

    def expand(self, base: Method) -> list[Method]:
        """Validate all candidates before creating a directory or allocating GPUs."""
        if type(self.seed) is not int or not 0 <= self.seed < 2**32:
            raise ValueError("Grid seed must be an unsigned 32-bit integer")
        if self.max_parallel is not None and (type(self.max_parallel) is not int or self.max_parallel < 1):
            raise ValueError("max_parallel must be a positive integer")
        allowed = set(asdict(base)) - {"method", "effective_batch_size"}
        if base.method == "full":
            allowed -= {"rank", "alpha_multiplier", "dropout"}
        if not isinstance(self.parameters, dict) or not self.parameters:
            raise ValueError("Provide at least one grid parameter")
        for key, values in self.parameters.items():
            if key not in allowed or not isinstance(values, list) or not values:
                raise ValueError(f"Expected a nonempty list for one of {sorted(allowed)}, got {key}")
        trials = [replace(base, **dict(zip(self.parameters, values)))
                  for values in product(*self.parameters.values())]
        if len(set(trials)) != len(trials):
            raise ValueError("The grid contains duplicate trials")
        return trials


def prepare_grid(
    path: Path, args: argparse.Namespace, base: Method, world_size: int, *, dry_run: bool,
) -> tuple[Path, list[int], int | None]:
    """Freeze resolved methods so queued jobs cannot pick up edits to the source YAML."""
    grid = Grid(**yaml.safe_load(path.read_text(encoding="utf-8")))
    trials = grid.expand(base)
    root = args.output or Path("training_runs/pilots") / Path(args.model).name / args.chunks / path.stem
    plan = root.resolve() / "grid.json"
    settings = {key: getattr(args, key) for key in (
        "model", "revision", "chunks", "target_modules", "max_new_tokens", "batch_size", "fsdp", "cpu",
    )}
    settings.update(seed=grid.seed, world_size=world_size, smoke=False, benchmark_steps=None)
    if "ISTS_KERNEL_BUILDS" in os.environ:
        settings["kernel_builds"] = json.loads(os.environ["ISTS_KERNEL_BUILDS"])
    manifest = {
        "settings": settings, "chat_template": str(args.chat_template) if args.chat_template else None,
        "max_parallel": grid.max_parallel, "parameters": list(grid.parameters),
        "trials": [asdict(trial) for trial in trials],
    }
    pending = list(range(len(trials)))
    if args.resume:
        if json.loads(plan.read_text(encoding="utf-8")) != manifest:
            raise ValueError("Grid settings changed. Use the original settings or a new --output")
        pending = [i for i in pending if not (root / f"trial-{i}" / "summary.json").exists()]
    elif root.exists() and any(root.iterdir()):
        raise ValueError(f"{root} is not empty. Use --resume or choose another --output")
    print(f"{args.model} / {base.method} / {args.chunks}, seed {grid.seed}, plan {plan}")
    for i, trial in enumerate(trials):
        params = " ".join(f"{key}={getattr(trial, key)}" for key in grid.parameters)
        alpha = f" alpha={trial.alpha}" if trial.rank else ""
        print(f"trial-{i} {params}{alpha}" + (" [complete]" if i not in pending else ""))
    if not dry_run and not args.resume:
        plan.parent.mkdir(parents=True, exist_ok=True)
        with plan.open("x", encoding="utf-8") as file:
            json.dump(manifest, file, indent=2)
    return plan, pending, grid.max_parallel


def report(root: Path) -> None:
    """Check run identity and split consistency before announcing a winner."""
    plan = json.loads((root / "grid.json").read_text(encoding="utf-8"))
    results: list[tuple[int, float, str]] = []
    reference = None
    for i, method in enumerate(plan["trials"]):
        directory = root / f"trial-{i}"
        if not (directory / "summary.json").exists():
            print(f"trial-{i} incomplete")
            continue
        run = json.loads((directory / "run.json").read_text(encoding="utf-8"))
        summary = json.loads((directory / "summary.json").read_text(encoding="utf-8"))
        expected = {**plan["settings"], **method}
        if any(run.get(key) != value for key, value in expected.items()):
            raise ValueError(f"{directory} settings differ from grid.json")
        identity = (run["data_sha256"], run["chat_template_sha256"], summary["train_pairs"], summary["validation_pairs"])
        if reference is not None and identity != reference:
            raise ValueError(f"{directory} used different examples, prompt or chat template")
        reference = identity
        score = summary[METRIC]
        if type(score) not in (int, float) or not 0 <= score <= 1 or not summary["best_checkpoint"]:
            raise ValueError(f"{directory} has no valid best validation score or checkpoint")
        results.append((i, score, Path(summary["best_checkpoint"]).name))
    results.sort(key=lambda result: -result[1])  # Stable ties follow the declared order.
    print(f"Best pooled validation {METRIC}")
    for i, score, checkpoint in results:
        params = " ".join(f"{key}={plan['trials'][i][key]}" for key in plan["parameters"])
        print(f"trial-{i} {score:.6f} {params} {checkpoint}")
    if len(results) != len(plan["trials"]):
        print(f"{len(results)}/{len(plan['trials'])} complete. No winner yet.")
        return
    winner = results[0][0]
    print(f"Winner: trial-{winner} ({root / f'trial-{winner}' / 'best'})")
    print(yaml.safe_dump(plan["trials"][winner], sort_keys=False).rstrip())


def main() -> None:
    """Report a complete or in-progress grid without loading model weights."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path, help="Grid output directory")
    args = parser.parse_args()
    try:
        report(args.root)
    except (OSError, KeyError, TypeError, ValueError) as exc:
        parser.error(str(exc))


if __name__ == "__main__":
    main()
