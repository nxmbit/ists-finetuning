"""Launch one training run locally or submit it to Slurm. Extra arguments go to training.train."""

from __future__ import annotations

import argparse
import os
import shlex
import sys
from dataclasses import dataclass
from pathlib import Path
from typing import Literal

import yaml

from training.config import arguments


@dataclass(frozen=True)
class Hardware:
    """Describe one node's allocation and the microbatch used on each GPU."""

    gpus: int
    strategy: Literal["single", "ddp", "fsdp"]
    batch_size: int
    effective_batch_size: int | None = None

    def __post_init__(self) -> None:
        """Reject contradictory profiles before requesting an allocation."""
        if self.strategy not in ("single", "ddp", "fsdp"):
            raise ValueError("strategy must be single, ddp or fsdp")
        if self.gpus < 1 or self.batch_size < 1:
            raise ValueError("gpus and batch_size must be positive")
        if (self.gpus == 1) != (self.strategy == "single"):
            raise ValueError("Use single for one GPU and ddp or fsdp for multiple GPUs")
        if self.effective_batch_size is not None:
            if self.effective_batch_size < 1 or self.effective_batch_size % (self.gpus * self.batch_size):
                raise ValueError("effective_batch_size must be a positive multiple of gpus * batch_size")


def command(
    hardware: Hardware, training_args: list[str], *, slurm: bool, pilot: bool = False, seeds: int | None = None,
) -> list[str]:
    """Use the same Python environment and GPU count for local and Slurm jobs."""
    python = os.environ.get("ISTS_PYTHON", sys.executable) if slurm else sys.executable
    cmd = [python]
    if hardware.gpus > 1:
        cmd.extend(["-m", "torch.distributed.run", "--standalone", "--local-addr=127.0.0.1",
                    "--nnodes=1", f"--nproc-per-node={hardware.gpus}"])
    options = ["--batch-size", str(hardware.batch_size)]
    if hardware.strategy == "fsdp":
        options.append("--fsdp")
    if hardware.effective_batch_size is not None:
        options.extend(["--effective-batch-size", str(hardware.effective_batch_size)])
    options.extend(training_args)
    _, method = arguments(options, world_size=hardware.gpus)
    if pilot and method.method == "full":
        raise ValueError("The rank pilot requires LoRA or QLoRA")
    cmd.extend(["-m", "training.train", *options])
    if slurm:
        mode = "pilot" if pilot else "train"
        jobs = 4 if pilot else seeds
        array = [f"--array=0-{jobs - 1}"] if jobs else []
        return ["sbatch", f"--gres=gpu:{hardware.gpus}", *array, "slurm/train.sh", mode, *cmd]
    return cmd


def main(argv: list[str] | None = None) -> None:
    """Print the exact command and optionally replace this process with the launcher."""
    parser = argparse.ArgumentParser(description=__doc__, allow_abbrev=False)
    parser.add_argument("--hardware", type=Path, required=True)
    parser.add_argument("--slurm", action="store_true", help="Submit via sbatch using SBATCH_* settings")
    array = parser.add_mutually_exclusive_group()
    array.add_argument("--seeds", type=int, help="Submit N independent Slurm jobs starting with seed 42")
    array.add_argument("--pilot", action="store_true", help="Run the four Slurm adapter trials")
    parser.add_argument("--dry-run", action="store_true", help="Print the command without running it")
    args, extra = parser.parse_known_args(argv)
    if args.seeds is not None and args.seeds < 1:
        parser.error("--seeds must be positive")
    if args.pilot or args.seeds:
        if not args.slurm:
            parser.error("--pilot and --seeds require --slurm")
        if any(opt.split("=")[0] in ("--seed", "--output") for opt in extra):
            parser.error("Array jobs assign their own seed and output directory")
    if any(opt.split("=")[0] in ("--fsdp", "--batch-size", "--effective-batch-size") for opt in extra):
        parser.error("Set strategy and batch sizes in the hardware profile")
    try:
        hardware = Hardware(**yaml.safe_load(args.hardware.read_text(encoding="utf-8")))
        cmd = command(hardware, extra, slurm=args.slurm, pilot=args.pilot, seeds=args.seeds)
    except (OSError, ValueError, TypeError, yaml.YAMLError) as exc:
        parser.error(str(exc))
    print(shlex.join(cmd), flush=True)
    if args.dry_run:
        return
    if not args.slurm and hardware.strategy == "single" and "--cpu" not in extra:
        # Keep Trainer from using every local GPU via DataParallel.
        visible = os.environ.get("CUDA_VISIBLE_DEVICES", "0")
        os.environ["CUDA_VISIBLE_DEVICES"] = visible.split(",")[0]
    os.execvp(cmd[0], cmd)


if __name__ == "__main__":
    main()
