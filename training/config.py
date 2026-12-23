"""Validate training settings before allocating GPUs or importing PyTorch."""

from __future__ import annotations

import argparse
import json
import math
import os
from dataclasses import dataclass
from pathlib import Path
from typing import Literal

import yaml

from evaluate_ists import CHUNK_MODES

CONFIGS = Path(__file__).parent / "configs"
METRIC = "f1_type_score_no_penalty"


@dataclass(frozen=True)
class Method:
    """Hyperparameters shared across models and hardware profiles."""

    method: Literal["full", "lora", "qlora"]
    learning_rate: float
    epochs: int
    effective_batch_size: int
    warmup: float
    weight_decay: float
    rank: int | None = None
    dropout: float = 0.0
    alpha_multiplier: int = 2

    def __post_init__(self) -> None:
        """Validate both individual runs and every expanded grid trial."""
        if self.method not in ("lora", "qlora", "full"):
            raise ValueError("Choose lora, qlora or full in the YAML file")
        if self.method == "full" and self.rank is not None:
            raise ValueError("Full fine-tuning does not use a rank")
        for key in ("epochs", "effective_batch_size", "alpha_multiplier", "rank"):
            value = getattr(self, key)
            if key == "rank" and self.method == "full":
                continue
            if type(value) is not int or value < 1:
                raise ValueError(f"{key} must be a positive integer")
        for key in ("learning_rate", "weight_decay", "warmup", "dropout"):
            value = getattr(self, key)
            if isinstance(value, str):  # PyYAML reads scientific notation such as 1e-4 as text.
                value = float(value)
                object.__setattr__(self, key, value)
            if type(value) not in (int, float) or not math.isfinite(value) or value < 0:
                raise ValueError(f"{key} must be a finite nonnegative number")
        if not self.learning_rate or self.warmup > 1 or self.dropout >= 1:
            raise ValueError("Require learning_rate > 0, warmup <= 1 and dropout < 1")

    @property
    def alpha(self) -> int | None:
        """Scale LoRA alpha with the trial rank."""
        return self.rank * self.alpha_multiplier if self.rank is not None else None


def arguments(
    argv: list[str] | None = None, *, world_size: int | None = None,
) -> tuple[argparse.Namespace, Method]:
    """Read the method defaults and allow a small learning-rate/rank sweep."""
    parser = argparse.ArgumentParser(description=__doc__, allow_abbrev=False)
    parser.add_argument("--model", required=True, help="HF model ID or local checkpoint")
    parser.add_argument("--revision", help="Hugging Face revision for both model and tokenizer")
    parser.add_argument("--target-modules", help="Comma-separated LoRA layer names, default all linear layers")
    parser.add_argument("--chat-template", type=Path, help="Optional Jinja template for a custom checkpoint")
    parser.add_argument("--config", type=Path, default=CONFIGS / "lora.yaml")
    parser.add_argument("--chunks", choices=CHUNK_MODES, default="system")
    parser.add_argument("--seed", type=int, default=42, help="Training seed, independent of the split")
    parser.add_argument("--learning-rate", type=float)
    parser.add_argument("--rank", type=int, help="LoRA rank, scaled by the configured alpha_multiplier")
    parser.add_argument("--epochs", type=int)
    parser.add_argument("--batch-size", type=int, default=2, help="Examples per device")
    parser.add_argument("--effective-batch-size", type=int, help="Global batch after gradient accumulation")
    parser.add_argument("--fsdp", action="store_true", help="Shard a full or LoRA run across CUDA GPUs with FSDP2")
    parser.add_argument("--max-new-tokens", type=int, default=1024, help="Generation limit for validation")
    parser.add_argument("--output", type=Path, help="Run directory, defaults to training_runs/<model>/...")
    parser.add_argument("--wandb", choices=("offline", "online"),
                        help="Log to W&B under the run directory or sync live to WANDB_PROJECT (default off)")
    parser.add_argument("--resume", action="store_true", help="Continue from the last saved epoch")
    parser.add_argument("--trial-plan", type=Path, help=argparse.SUPPRESS)
    parser.add_argument("--trial-index", type=int, help=argparse.SUPPRESS)
    test = parser.add_mutually_exclusive_group()
    test.add_argument("--smoke", action="store_true", help="One step and validation")
    test.add_argument("--benchmark-steps", type=int, help="Time N optimizer steps without validation or checkpoints")
    parser.add_argument("--cpu", action="store_true", help="FP32 plumbing test with a tiny model")
    args = parser.parse_args(argv)
    if args.trial_plan:
        plan = json.loads(args.trial_plan.read_text(encoding="utf-8"))
        index = args.trial_index if args.trial_index is not None else int(os.environ["SLURM_ARRAY_TASK_ID"])
        if not 0 <= index < len(plan["trials"]):
            parser.error("Slurm array index outside the grid")
        config = plan["trials"][index]
        args.seed = plan["settings"]["seed"]
        args.output = args.trial_plan.parent / f"trial-{index}"
        args.resume = args.resume and (args.output / "run.json").exists()
    else:
        config = yaml.safe_load(args.config.read_text(encoding="utf-8"))
        for key in ("learning_rate", "rank", "epochs", "effective_batch_size"):
            value = getattr(args, key)
            if value is not None:
                config[key] = value
    method = Method(**config)
    if method.method == "full" and args.target_modules:
        parser.error("Full fine-tuning does not use LoRA target modules")
    if min(args.max_new_tokens, args.batch_size) <= 0:
        parser.error("Batch size and token limit must be positive")
    if args.cpu and method.method == "qlora":
        parser.error("QLoRA requires CUDA")
    if args.fsdp and (args.cpu or method.method == "qlora"):
        parser.error("Use FSDP2 with CUDA and full or LoRA training. For QLoRA use DDP.")
    if args.benchmark_steps is not None and (args.benchmark_steps < 1 or args.resume):
        parser.error("Use a positive --benchmark-steps without --resume")
    if world_size is None:
        world_size = int(os.environ.get("WORLD_SIZE", 1))
    if method.effective_batch_size % (args.batch_size * world_size):
        parser.error("effective_batch_size must be divisible by batch_size times the number of processes")
    if args.fsdp and world_size < 2:
        parser.error("--fsdp needs torchrun with at least two GPUs")
    return args, method
