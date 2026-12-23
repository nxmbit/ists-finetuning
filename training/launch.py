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
from training.grid import prepare_grid


@dataclass(frozen=True)
class Experiment:
    """Bind a model and revision to reusable profiles relative to the repository root."""

    model: str
    chunks: str
    config: str
    hardware: str
    revision: str | None = None
    grid: str | None = None
    wandb: str | None = None
    hub_kernels: dict[str, int] | None = None

    def options(self, extra: list[str]) -> list[str]:
        """Keep model identity and method consistent with the named experiment."""
        if self.hub_kernels is not None and (
            not isinstance(self.hub_kernels, dict) or any(
                not isinstance(repo, str) or not repo.strip() or type(version) is not int or version < 1
                for repo, version in self.hub_kernels.items()
            )
        ):
            raise ValueError("hub_kernels must map repository IDs to positive integer versions")
        for key in ("model", "chunks", "config", "hardware", "revision", "grid", "wandb"):
            value = getattr(self, key)
            if value is None and key in ("revision", "grid", "wandb"):
                continue
            if not isinstance(value, str) or not value.strip():
                raise ValueError(f"Experiment {key} must be a nonempty string")
        flags = {opt.split("=")[0] for opt in extra}
        conflicts = flags & {"--model", "--revision", "--config", "--chunks"}
        if conflicts:
            raise ValueError(f"Set {', '.join(sorted(conflicts))} in the experiment YAML")
        options = ["--model", self.model, "--chunks", self.chunks, "--config", self.config]
        if self.revision:
            options.extend(["--revision", self.revision])
        if self.wandb and "--wandb" not in flags:
            options.extend(["--wandb", self.wandb])
        return [*options, *extra]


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
    hardware: Hardware, training_args: list[str], *, slurm: bool, seeds: int | None = None,
    grid: Path | None = None, dry_run: bool = False, single_job: bool = False,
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
    args, method = arguments(options, world_size=hardware.gpus)
    mode = ["seeds", str(args.seed)] if seeds else ["train"]
    array = [f"--array=0-{seeds - 1}"] if seeds else []
    if grid:
        if not slurm or seeds or args.smoke or args.benchmark_steps:
            raise ValueError("A grid requires --slurm and full trials without --seeds, --smoke or --benchmark-steps")
        if any(opt.split("=")[0] in ("--seed", "--rank", "--learning-rate", "--epochs") for opt in training_args):
            raise ValueError("Set the seed and hyperparameters in the grid and method YAML files")
        plan, pending, max_parallel = prepare_grid(grid, args, method, hardware.gpus, dry_run=dry_run)
        if not pending:
            return []
        indices = ",".join(map(str, pending))
        if single_job:
            mode = ["serial", str(plan.parent), indices]
        else:
            mode = ["grid"]
            if not args.resume:
                indices = f"0-{len(pending) - 1}"
            if max_parallel:
                indices += f"%{max_parallel}"
            array = [f"--array={indices}"]
        options.extend(["--trial-plan", str(plan)])
    cmd.extend(["-m", "training.train", *options])
    if slurm:
        return ["sbatch", f"--gres=gpu:{hardware.gpus}", *array, "slurm/train.sh", *mode, *cmd]
    return cmd


def main(argv: list[str] | None = None) -> None:
    """Print the exact command and optionally replace this process with the launcher."""
    parser = argparse.ArgumentParser(description=__doc__, allow_abbrev=False)
    parser.add_argument("--experiment", type=Path, help="Model-specific experiment YAML")
    parser.add_argument("--hardware", type=Path, help="Hardware profile, overrides the experiment default")
    parser.add_argument("--slurm", action="store_true", help="Submit via sbatch using SBATCH_* settings")
    parser.add_argument("--single-job", action="store_true", help="Run the grid sequentially in one Slurm allocation")
    array = parser.add_mutually_exclusive_group()
    array.add_argument("--seeds", type=int, help="Submit N independent Slurm jobs starting with --seed (default 42)")
    array.add_argument("--grid", type=Path, help="Submit the combinations in a grid YAML as a Slurm array")
    array.add_argument("--pilot", dest="grid", action="store_const",
                       const=Path(__file__).parent / "grids/pilot.yaml", help="Original four-trial grid")
    parser.add_argument("--dry-run", action="store_true", help="Print the command without running it")
    args, extra = parser.parse_known_args(argv)
    if args.experiment:
        try:
            experiment = Experiment(**yaml.safe_load(args.experiment.read_text(encoding="utf-8")))
            extra = experiment.options(extra)
        except (OSError, ValueError, TypeError, yaml.YAMLError) as exc:
            parser.error(str(exc))
        args.hardware = args.hardware or Path(experiment.hardware)
        if experiment.grid:
            if args.grid or args.seeds is not None:
                parser.error("This experiment already specifies a grid")
            if not any(opt.split("=")[0] in ("--smoke", "--benchmark-steps") for opt in extra):
                args.grid = Path(experiment.grid)
    if not args.hardware:
        parser.error("Provide --hardware or --experiment")
    if args.single_job and not (args.slurm and args.grid and args.experiment):
        parser.error("--single-job requires --slurm and an experiment with a grid")
    if args.seeds is not None and args.seeds < 1:
        parser.error("--seeds must be positive")
    if args.seeds:
        if not args.slurm:
            parser.error("--seeds requires --slurm")
        if any(opt.split("=")[0] == "--output" for opt in extra):
            parser.error("Multi-seed jobs assign their own output directories")
    if any(opt.split("=")[0] in ("--fsdp", "--batch-size", "--effective-batch-size") for opt in extra):
        parser.error("Set strategy and batch sizes in the hardware profile")
    try:
        hardware = Hardware(**yaml.safe_load(args.hardware.read_text(encoding="utf-8")))
        if args.single_job and not args.dry_run:
            from training.preflight import check_inputs

            check_inputs(experiment.model, experiment.revision, experiment.chunks, experiment.hub_kernels)
        cmd = command(hardware, extra, slurm=args.slurm, grid=args.grid, seeds=args.seeds,
                      dry_run=args.dry_run, single_job=args.single_job)
        if not cmd:
            print("All grid trials are complete.")
            return
        if args.experiment and args.slurm:
            suffix = "%A_%a" if (args.grid and not args.single_job) or args.seeds else "%j"
            cmd[1:1] = [f"--job-name={args.experiment.stem}", f"--output=slurm-%x-{suffix}.out"]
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
