"""Exercise the Slurm grid without a scheduler, a model or PyTorch."""

from __future__ import annotations

import importlib.util
import io
import json
import os
import subprocess
import sys
import tempfile
import unittest
from contextlib import redirect_stderr, redirect_stdout
from pathlib import Path
from unittest.mock import Mock, call, patch


class KernelSetupTests(unittest.TestCase):
    def test_install_once_then_reuse(self) -> None:
        """A missing version triggers one download and an offline recheck."""
        from training.preflight import check_inputs

        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "snapshot" / "build" / "cuda-variant"
            path.mkdir(parents=True)
            (path / "metadata.json").write_text('{"digest":{"files":{"module.so":"hash"}}}')
            (path / "module.so").write_bytes(b"test")
            kernels = Mock()
            kernels.install_kernel.side_effect = [ValueError("missing version"), path, path, path]
            with patch.dict(sys.modules, kernels=kernels), patch.dict(os.environ, HF_HUB_OFFLINE="0"), \
                    patch("training.preflight.check_model"), patch("training.preflight.instructions_for"), \
                    patch("training.preflight.prepare", return_value=([], [], {})), redirect_stdout(io.StringIO()):
                for _ in range(2):
                    check_inputs("model", None, "system", {"org/operation": 7})
                    self.assertEqual(os.environ["USE_HUB_KERNELS"], "1")
                    self.assertEqual(os.environ["HF_HUB_OFFLINE"], "1")
                    build = json.loads(os.environ["ISTS_KERNEL_BUILDS"])["org/operation"]
                    self.assertEqual(build, {"version": 7, "snapshot": "snapshot", "variant": "cuda-variant"})
            self.assertEqual(kernels.install_kernel.call_args_list, [
                call("org/operation", version=7, backend="cuda", local_files_only=offline)
                for offline in (True, False, True, True)
            ])

    def test_incomplete_download_stops_preflight(self) -> None:
        """A cached metadata file alone cannot authorize an offline job."""
        from training.preflight import prepare_kernel

        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp)
            (path / "metadata.json").write_text('{"digest":{"files":{"missing.so":"hash"}}}')
            kernels = Mock()
            kernels.install_kernel.return_value = path
            with patch.dict(sys.modules, kernels=kernels), redirect_stdout(io.StringIO()), \
                    self.assertRaisesRegex(FileNotFoundError, "missing.so"):
                prepare_kernel("org/operation", 7)
            self.assertEqual(kernels.install_kernel.call_count, 3)


class SlurmEnvironmentTests(unittest.TestCase):
    def test_offline_hub_kernels(self) -> None:
        """Select built-in operations offline and preserve explicit kernel settings."""
        for offline, override, expected in (
            ("1", None, "0"), ("True", None, "0"), ("1", "1", "1"), ("0", None, "unset"), (None, None, "unset"),
        ):
            with self.subTest(offline=offline, override=override):
                env = {"PATH": os.environ["PATH"], "SLURM_SUBMIT_DIR": str(Path.cwd())}
                if offline is not None:
                    env["HF_HUB_OFFLINE"] = offline
                if override is not None:
                    env["USE_HUB_KERNELS"] = override
                worker = ["bash", "slurm/train.sh", "grid", "bash", "-c", 'echo "${USE_HUB_KERNELS-unset}"']
                self.assertEqual(subprocess.check_output(worker, env=env, text=True).strip(), expected)


@unittest.skipUnless(importlib.util.find_spec("yaml"), "requires PyYAML")
class GridTests(unittest.TestCase):
    def setUp(self) -> None:
        """Use a non-default model and an output path containing whitespace."""
        temp = tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.root = Path(temp.name) / "trial group"
        self.grid = Path("training/grids/lora.yaml")
        self.options = ["--model", "org/another-model", "--revision", "abc", "--chunks", "golden",
                        "--output", str(self.root), "--wandb", "offline"]

    def launch(self, *extra: str, dry: bool = False) -> list[str]:
        """Build the same command that would be sent to sbatch."""
        from training.launch import Hardware, command

        with redirect_stdout(io.StringIO()):
            return command(Hardware(4, "fsdp", 1), self.options + list(extra),
                           slurm=True, grid=self.grid, dry_run=dry)

    def test_named_experiment(self) -> None:
        """A single profile selects the model and grid, or one smoke job."""
        import yaml
        from training.launch import main

        profile = Path("training/experiments/gemma-4-31B-it-system-lora-grid.yaml")
        experiment = yaml.safe_load(profile.read_text())
        self.assertEqual(experiment["config"], "training/configs/gemma-4-31B-it-lora.yaml")
        self.assertEqual(experiment["grid"], "training/grids/gemma-4-31B-it-lora-grid.yaml")
        args = ["--slurm", "--experiment", str(profile), "--output", str(self.root), "--dry-run"]
        with redirect_stdout(io.StringIO()) as output:
            main(args)
        preview = output.getvalue()
        self.assertIn(f"--job-name={profile.stem} --output=slurm-%x-%A_%a.out", preview)
        self.assertIn("--model google/gemma-4-31B-it --chunks system", preview)
        self.assertIn(f"--config {experiment['config']}", preview)
        self.assertIn("--revision 842da3794eaa0b77d5f08bae87a17459d91ff475", preview)
        self.assertIn("--gres=gpu:4 --array=0-5%1", preview)
        self.assertIn("--wandb offline", preview)
        self.assertEqual(preview.count(" learning_rate="), 6)
        with redirect_stdout(io.StringIO()) as output:
            main([*args, "--smoke", "--rank", "32", "--seed", "100"])
        self.assertIn("--output=slurm-%x-%j.out", output.getvalue())
        self.assertNotIn("--array", output.getvalue())
        self.assertIn("--smoke --rank 32 --seed 100", output.getvalue())
        self.assertFalse(self.root.exists())
        for conflict in (["--model", "different"], ["--revision=x"], ["--seeds", "5"]):
            with redirect_stderr(io.StringIO()), self.assertRaises(SystemExit):
                main([*args, *conflict])

    def test_serial_job(self) -> None:
        """A failure ends the allocation and a restart omits finished trials."""
        from training.launch import main

        profile = "training/experiments/gemma-4-31B-it-system-lora-grid.yaml"
        args = ["--slurm", "--experiment", profile, "--output", str(self.root), "--single-job"]
        with patch("training.preflight.check_inputs") as check, patch("os.execvp") as submit, \
                redirect_stdout(io.StringIO()):
            main(args)
            check.assert_called_once()
            self.assertEqual(check.call_args.args[-1], {"kernels-community/activation": 2})
            job = submit.call_args.args[1]
        self.assertIn("--gres=gpu:4", job)
        self.assertIn("--output=slurm-%x-%j.out", job)
        self.assertFalse(any(arg.startswith("--array") for arg in job))
        self.assertIn("0,1,2,3,4,5", job)
        self.assertNotIn("--smoke", job)
        params = job[job.index("training.train") + 1:]
        worker = """
from training.config import arguments
import json
args, method = arguments()
print("worker", args.output.name, flush=True)
if args.trial_index == 1:
    raise SystemExit(17)
plan = json.loads(args.trial_plan.read_text())
(args.output / "best").mkdir(parents=True)
run = dict(**plan["settings"], **plan["trials"][args.trial_index], data_sha256="data", chat_template_sha256="template")
(args.output / "run.json").write_text(json.dumps(run))
summary = dict(f1_type_score_no_penalty=0.4, best_checkpoint="checkpoint-1", train_pairs=10, validation_pairs=2)
(args.output / "summary.json").write_text(json.dumps(summary))
"""
        start = job.index("slurm/train.sh")
        cmd = ["bash", *job[start:start + 4], sys.executable, "-c", worker, *params]
        env = dict(os.environ, SLURM_SUBMIT_DIR=str(Path.cwd()), WORLD_SIZE="4")
        result = subprocess.run(cmd, env=env, text=True, capture_output=True)
        self.assertEqual(result.returncode, 17, result.stderr)
        self.assertIn("worker trial-0", result.stdout)
        self.assertIn("worker trial-1", result.stdout)
        self.assertNotIn("worker trial-2", result.stdout)
        with patch("training.preflight.check_inputs"), patch("os.execvp") as submit, redirect_stdout(io.StringIO()):
            main([*args, "--resume"])
            self.assertIn("1,2,3,4,5", submit.call_args.args[1])

    def test_missing_shard_stops_submission(self) -> None:
        """A missing file should cost no Slurm allocation and leave no partial plan."""
        from training.launch import main

        model = self.root.parent / "weights"
        model.mkdir()
        (model / "config.json").write_text("{}")
        (model / "model.safetensors.index.json").write_text('{"weight_map":{"layer":"missing.safetensors"}}')
        profile = self.root.parent / "experiment.yaml"
        profile.write_text(f"model: {model}\nchunks: system\nconfig: training/configs/lora.yaml\n"
                           "hardware: training/hardware/single-1.yaml\ngrid: training/grids/lora.yaml\n")
        with patch("os.execvp") as submit, redirect_stderr(io.StringIO()) as errors, self.assertRaises(SystemExit):
            main(["--experiment", str(profile), "--slurm", "--single-job", "--output", str(self.root)])
        self.assertIn("missing.safetensors", errors.getvalue())
        submit.assert_not_called()
        self.assertFalse(self.root.exists())

    def test_other_experiment(self) -> None:
        """Allow another model, no pinned revision and an alternate hardware profile."""
        from training.launch import main

        profile = self.root.parent / "custom-model.yaml"
        profile.write_text("model: org/custom-model\nchunks: golden\nconfig: training/configs/qlora.yaml\n"
                           "hardware: training/hardware/single-1.yaml\ngrid: training/grids/lora.yaml\n")
        with redirect_stdout(io.StringIO()) as output:
            main(["--slurm", "--experiment", str(profile), "--output", str(self.root),
                  "--hardware", "training/hardware/ddp-2.yaml", "--dry-run"])
        self.assertIn("org/custom-model / qlora / golden", output.getvalue())
        self.assertIn("--gres=gpu:2 --array=0-5%1", output.getvalue())
        self.assertNotIn("--revision", output.getvalue())

    def test_grid_workers(self) -> None:
        """Simulate Slurm passing each index and run the real worker argument parser."""
        command = self.launch(dry=True)
        self.assertIn("--array=0-5%1", command)
        self.assertIn("--gres=gpu:4", command)
        self.assertFalse(self.root.exists())
        self.assertEqual(self.launch(), command)
        inspect = """
from training.config import arguments
args, method = arguments()
print(args.model, args.revision, args.chunks, args.seed, args.output.name, args.wandb,
      method.rank, method.alpha, method.learning_rate, method.epochs, method.effective_batch_size)
"""
        params = command[command.index("training.train") + 1:]
        for index in range(6):
            env = dict(os.environ, SLURM_SUBMIT_DIR=str(Path.cwd()), SLURM_ARRAY_TASK_ID=str(index), WORLD_SIZE="4")
            worker = ["bash", "slurm/train.sh", "grid", sys.executable, "-c", inspect, *params]
            output = subprocess.check_output(worker, env=env, text=True)
            rank = (16, 32)[index // 3]
            rate = (0.0001, 0.00015, 0.0002)[index % 3]
            self.assertEqual(output.strip(), f"org/another-model abc golden 100 trial-{index} offline "
                                             f"{rank} {rank * 2} {rate} 3 16")

    def test_custom_grid(self) -> None:
        """A different method, grid size, seed and concurrency need no script changes."""
        from training.config import arguments
        from training.launch import Hardware, command

        self.grid = self.root.parent / "custom.yaml"
        self.grid.write_text("seed: 5\nmax_parallel: 2\nparameters:\n  alpha_multiplier: [1, 3]\n  rank: [8]\n  learning_rate: [5e-5]\n")
        params = self.options + ["--config", "training/configs/qlora.yaml"]
        with redirect_stdout(io.StringIO()):
            job = command(Hardware(2, "ddp", 1), params, slurm=True, grid=self.grid)
        self.assertIn("--array=0-1%2", job)
        self.grid.unlink()
        with patch.dict(os.environ, SLURM_ARRAY_TASK_ID="1"):
            args, method = arguments(job[job.index("training.train") + 1:], world_size=2)
        self.assertEqual((args.seed, method.method, method.alpha, method.learning_rate), (5, "qlora", 24, 5e-5))

    def test_seed_array(self) -> None:
        """Ordinary seed arrays retain independent seeds with a configurable start."""
        from training.launch import Hardware, command

        for extra, expected in (([], 46), (["--seed", "100"], 104)):
            job = command(Hardware(1, "single", 1), ["--model", "tiny", *extra], slurm=True, seeds=5)
            mode = job.index("slurm/train.sh")
            env = dict(os.environ, SLURM_SUBMIT_DIR=str(Path.cwd()), SLURM_ARRAY_TASK_ID="4")
            worker = ["bash", *job[mode:mode + 3], "echo"]
            self.assertEqual(subprocess.check_output(worker, env=env, text=True).strip(), f"--seed {expected}")

    def test_reject_invalid_trials(self) -> None:
        """Fail before any files are written, even for an invalid final candidate."""
        self.grid = self.root.parent / "invalid.yaml"
        for dimension in ("rank: [4, 0]", "rank: [1, 1]", "method: [full]", "dropout: [1.5]",
                          "learning_rate: []", "learning_rate: [.nan]", "typo: [1]"):
            self.grid.write_text(f"seed: 1\nparameters:\n  {dimension}\n")
            with self.subTest(dimension=dimension), self.assertRaises(ValueError):
                self.launch()
        for option in (["--smoke"], ["--benchmark-steps", "2"], ["--seed", "42"], ["--rank", "8"]):
            with self.assertRaises(ValueError):
                self.launch(*option)
        self.assertFalse(self.root.exists())

    def test_report_and_resume(self) -> None:
        """Skip completed jobs, preserve trial order on ties and refuse mixed data."""
        from training.config import METRIC, arguments
        from training.grid import report

        self.launch()
        plan = json.loads((self.root / "grid.json").read_text())
        for i, method in enumerate(plan["trials"]):
            directory = self.root / f"trial-{i}"
            directory.mkdir()
            run = dict(**method, **plan["settings"], data_sha256="data", chat_template_sha256="template")
            (directory / "run.json").write_text(json.dumps(run))
            if i == 4:
                with redirect_stdout(io.StringIO()) as output:
                    report(self.root)
                self.assertIn("4/6 complete", output.getvalue())
                self.assertNotIn("Winner", output.getvalue())
                resumed = self.launch("--resume")
                self.assertIn("--array=4,5%1", resumed)
                for index in ("4", "5"):
                    with patch.dict(os.environ, SLURM_ARRAY_TASK_ID=index):
                        args, _ = arguments(resumed[resumed.index("training.train") + 1:], world_size=4)
                    self.assertEqual(args.resume, index == "4")
            summary = {METRIC: 0.8 if i in (2, 4) else 0.6, "best_checkpoint": "checkpoint-7",
                       "train_pairs": 20, "validation_pairs": 2}
            (directory / "summary.json").write_text(json.dumps(summary))
        with redirect_stdout(io.StringIO()) as output:
            report(self.root)
        self.assertIn("Winner: trial-2", output.getvalue())
        self.assertEqual(self.launch("--resume"), [])
        with self.assertRaises(ValueError):
            self.launch()
        with self.assertRaises(ValueError):
            self.launch("--resume", "--max-new-tokens", "10")
        run["data_sha256"] = "changed"
        (directory / "run.json").write_text(json.dumps(run))
        with self.assertRaisesRegex(ValueError, "different examples"):
            report(self.root)
