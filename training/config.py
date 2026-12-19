"""Validate training settings before allocating GPUs or importing PyTorch."""

from __future__ import annotations

import argparse
import os
from dataclasses import dataclass
from pathlib import Path
from typing import Literal

import yaml

from evaluate_ists import CHUNK_MODES

CONFIGS = Path(__file__).parent / "configs"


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


def arguments(
    argv: list[str] | None = None, *, world_size: int | None = None,
) -> tuple[argparse.Namespace, Method]:
    """Read the method defaults and allow a small learning-rate/rank sweep."""
    parser = argparse.ArgumentParser(description=__doc__, allow_abbrev=False)
    parser.add_argument("--model", required=True, help="HF model ID or local checkpoint")
    parser.add_argument("--target-modules", help="Comma-separated LoRA layer names, default all linear layers")
    parser.add_argument("--chat-template", type=Path, help="Optional Jinja template for a custom checkpoint")
    parser.add_argument("--config", type=Path, default=CONFIGS / "lora.yaml")
    parser.add_argument("--chunks", choices=CHUNK_MODES, default="system")
    parser.add_argument("--seed", type=int, default=42, help="Training seed, independent of the split")
    parser.add_argument("--learning-rate", type=float)
    parser.add_argument("--rank", type=int, help="LoRA rank, with alpha = 2 * rank")
    parser.add_argument("--epochs", type=int)
    parser.add_argument("--batch-size", type=int, default=2, help="Examples per device")
    parser.add_argument("--effective-batch-size", type=int, help="Global batch after gradient accumulation")
    parser.add_argument("--fsdp", action="store_true", help="Shard a full or LoRA run across CUDA GPUs with FSDP2")
    parser.add_argument("--max-new-tokens", type=int, default=1024, help="Generation limit for validation")
    parser.add_argument("--output", type=Path, help="Run directory, defaults to training_runs/<model>/...")
    parser.add_argument("--wandb", choices=("offline", "online"),
                        help="Log to W&B under the run directory or sync live to WANDB_PROJECT (default off)")
    parser.add_argument("--resume", action="store_true", help="Continue from the last saved epoch")
    test = parser.add_mutually_exclusive_group()
    test.add_argument("--smoke", action="store_true", help="One step and validation")
    test.add_argument("--benchmark-steps", type=int, help="Time N optimizer steps without validation or checkpoints")
    parser.add_argument("--cpu", action="store_true", help="FP32 plumbing test with a tiny model")
    args = parser.parse_args(argv)
    config = yaml.safe_load(args.config.read_text(encoding="utf-8"))
    if config["method"] not in ("lora", "qlora", "full"):
        parser.error("Choose lora, qlora or full in the YAML file")
    for key in ("learning_rate", "rank", "epochs", "effective_batch_size"):
        value = getattr(args, key)
        if value is not None:
            config[key] = value
    if config["method"] == "full" and ("rank" in config or args.target_modules):
        parser.error("Full fine-tuning does not use LoRA rank or target modules")
    if min(args.max_new_tokens, args.batch_size, config["epochs"], config["learning_rate"],
           config.get("rank", 1), config["effective_batch_size"]) <= 0:
        parser.error("Batch sizes, rank, learning rate, epochs and token limit must be positive")
    if args.cpu and config["method"] == "qlora":
        parser.error("QLoRA requires CUDA")
    if args.fsdp and (args.cpu or config["method"] == "qlora"):
        parser.error("Use FSDP2 with CUDA and full or LoRA training. For QLoRA use DDP.")
    if args.benchmark_steps is not None and (args.benchmark_steps < 1 or args.resume):
        parser.error("Use a positive --benchmark-steps without --resume")
    if world_size is None:
        world_size = int(os.environ.get("WORLD_SIZE", 1))
    if config["effective_batch_size"] % (args.batch_size * world_size):
        parser.error("effective_batch_size must be divisible by batch_size times the number of processes")
    if args.fsdp and world_size < 2:
        parser.error("--fsdp needs torchrun with at least two GPUs")
    return args, Method(**config)
