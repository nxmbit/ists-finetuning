"""Exercise the Slurm inference launcher without a network, GPU or vLLM installation."""

import io
import json
import os
import signal
import subprocess
import tempfile
import unittest
from contextlib import redirect_stderr, redirect_stdout
from pathlib import Path
from unittest.mock import Mock, patch

import evaluate_ists
from slurm import inference


@patch.dict(os.environ, {"SLURM_GPUS_ON_NODE": "2"})
class InferenceTests(unittest.TestCase):
    def test_preview(self) -> None:
        """Render the actual corrected prompts and SFT baseline without creating run directories."""
        with tempfile.TemporaryDirectory() as tmp, patch("subprocess.Popen") as start:
            for mode, counts in [("--smoke", [18, 3]), ("--full", [6564, 1094])]:
                with redirect_stdout(io.StringIO()) as output:
                    inference.main([mode, "--model", "example/model", "--dry-run", "--output", tmp,
                                    "--wandb", "offline"])
                preview = output.getvalue()
                self.assertIn("--tensor-parallel-size 2", preview)
                self.assertIn("--host 127.0.0.1", preview)
                self.assertIn("one-shot.json.txt / images", preview)
                self.assertIn("eight-shot.ists.txt / headlines", preview)
                for count in counts:
                    self.assertIn(f"Pending calls: {count}. No requests sent.", preview)
            self.assertEqual(list(Path(tmp).iterdir()), [])
            start.assert_not_called()

    def test_matching_sampling(self) -> None:
        """Use identical decoding for the corrected benchmark and indexed baseline."""
        args = inference.arguments(["--smoke", "--model", "example/model", "--revision", "fixed"])
        command = inference.server_command(args)
        for flag in ("--revision", "--tokenizer-revision"):
            self.assertEqual(command[command.index(flag) + 1], "fixed")
        corrected, sft = [evaluate_ists.arguments(opts) for opts in inference.evaluations(args, Path("run"))]
        self.assertEqual(corrected.prompt_dir, Path("prompts/corrected/system"))
        self.assertEqual(sft.prompt, Path("prompts/training/system/sft.json.txt"))
        self.assertNotEqual(corrected.run_dir, sft.run_dir)
        for options in (corrected, sft):
            self.assertEqual((options.seed, options.few_shot_seed, options.domain, options.limit), (42, 42, "all", 1))
            self.assertEqual((options.temperature, options.max_tokens, options.thinking), (0, 1024, "off"))
        with redirect_stderr(io.StringIO()), self.assertRaises(SystemExit):
            inference.arguments(["--full", "--model", "example/model", "--gpus", "4"])

    def test_model_is_required(self) -> None:
        """Reject omitted, empty and whitespace-only model arguments before starting vLLM."""
        for options in ([], ["--model", ""], ["--model", "   "]):
            with self.subTest(options=options), redirect_stderr(io.StringIO()), self.assertRaises(SystemExit):
                inference.arguments(["--smoke", *options])

    @patch("slurm.inference.build_opener")
    def test_model_discovery(self, opener: Mock) -> None:
        """Wait through connection refusal and reject a wrong checkpoint or failed server."""
        args = inference.arguments(["--smoke", "--model", "example/model"])
        process = Mock()
        process.poll.return_value = None
        api = opener.return_value.open
        api.side_effect = [
            ConnectionRefusedError(),
            io.BytesIO(json.dumps({"data": [{"id": args.model}]}).encode()),
            io.BytesIO(b'{"data":[{"id":"other"}]}'),
        ]
        with patch("time.sleep"):
            inference.wait_for_model(process, args, "test-key")
            self.assertEqual(api.call_args.args[0].get_header("Authorization"), "Bearer test-key")
            with self.assertRaisesRegex(RuntimeError, "Expected"):
                inference.wait_for_model(process, args, "test-key")
        process.poll.return_value = 1
        with self.assertRaisesRegex(RuntimeError, "exited"):
            inference.wait_for_model(process, args, "test-key")

    @patch("os.killpg")
    @patch("subprocess.Popen")
    def test_shutdown(self, start: Mock, kill: Mock) -> None:
        """Terminate workers on cancellation and force shutdown after the grace period."""
        server = start.return_value
        server.wait.side_effect = [subprocess.TimeoutExpired("vllm", 20), 0]
        with tempfile.TemporaryDirectory() as tmp, self.assertRaises(SystemExit):
            with inference.background(["vllm"], Path(tmp) / "log"):
                inference.terminate(signal.SIGTERM, None)
        self.assertTrue(start.call_args.kwargs["start_new_session"])
        self.assertEqual([call.args for call in kill.call_args_list], [
            (server.pid, signal.SIGTERM), (server.pid, signal.SIGKILL),
        ])

    @patch("slurm.inference.socket.socket")
    @patch("subprocess.check_output", return_value="1.0")
    @patch("slurm.inference.background")
    @patch("slurm.inference.wait_for_model")
    @patch("slurm.inference.benchmark")
    def test_resume_revision(self, run: Mock, ready: Mock, start: Mock, version: Mock, probe: Mock) -> None:
        """Refuse to mix checkpoint revisions even if the served model ID is unchanged."""
        with tempfile.TemporaryDirectory() as tmp, redirect_stdout(io.StringIO()):
            options = ["--smoke", "--model", "example/model", "--output", tmp, "--suite", "corrected"]
            inference.main([*options, "--revision", "first"])
            inference.main([*options, "--revision", "first"])
            with self.assertRaisesRegex(ValueError, "Server settings differ"):
                inference.main([*options, "--revision", "other"])
            self.assertEqual(ready.call_count, 2)
            self.assertEqual(run.call_count, 2)
            self.assertNotIn(os.environ["OPENAI_API_KEY"], (Path(tmp) / "smoke/server.json").read_text())
