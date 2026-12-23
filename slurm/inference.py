"""Run the corrected System Chunks benchmark and SFT baseline on one vLLM node."""

from __future__ import annotations

import argparse
import json
import os
import secrets
import shlex
import shutil
import signal
import socket
import subprocess
import sys
import time
from contextlib import ExitStack, contextmanager
from pathlib import Path
from tempfile import TemporaryDirectory
from types import FrameType
from typing import Any, Iterator, TYPE_CHECKING
from urllib.error import HTTPError
from urllib.request import ProxyHandler, Request, build_opener

import evaluate_ists as evaluator

if TYPE_CHECKING:
    import wandb

HOST = "127.0.0.1"


def arguments(argv: list[str] | None = None) -> argparse.Namespace:
    """Derive tensor parallelism from the allocation, or preview a requested GPU count."""
    parser = argparse.ArgumentParser(description=__doc__, allow_abbrev=False)
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument("--smoke", action="store_true", help="One pair per category and prompt")
    mode.add_argument("--full", action="store_true", help="All official test pairs")
    parser.add_argument("--suite", choices=["corrected", "sft", "both"], default="both")
    parser.add_argument("--dry-run", action="store_true", help="Preview commands and render prompts without a server")
    parser.add_argument("--model", required=True, help="Hub ID or local checkpoint directory")
    parser.add_argument("--revision", help="Pinned Hub commit for model and tokenizer")
    parser.add_argument("--vllm", default=os.getenv("ISTS_VLLM", ".venv-vllm/bin/vllm"))
    parser.add_argument("--gpus", type=int, default=os.getenv("SLURM_GPUS_ON_NODE"))
    parser.add_argument("--port", type=int, default=8000)
    parser.add_argument("--startup-timeout", type=int, default=1200, help="Seconds to wait for the requested model")
    parser.add_argument("--workers", type=int, default=8)
    parser.add_argument("--max-model-len", type=int, default=16384)
    parser.add_argument("--max-tokens", type=int, default=1024)
    parser.add_argument("--thinking", choices=["off", "default"], default="off")
    parser.add_argument("--output", type=Path, help="Parent for separate smoke/ and full/ directories")
    parser.add_argument("--wandb", choices=["offline", "online"], help="Log inference metrics to W&B (default off)")
    args = parser.parse_args(argv)
    if not args.model.strip():
        parser.error("--model must be a non-empty Hub ID or local checkpoint directory")
    if not args.gpus or args.gpus < 1:
        parser.error("Provide --gpus outside Slurm or request GPUs with sbatch --gres=gpu:N")
    if "SLURM_GPUS_ON_NODE" in os.environ and str(args.gpus) != os.environ["SLURM_GPUS_ON_NODE"]:
        parser.error("--gpus must match SLURM_GPUS_ON_NODE")
    if not 1 <= args.port <= 65535 or min(args.workers, args.startup_timeout, args.max_tokens) < 1:
        parser.error("Use a valid port and positive workers, startup timeout and token limit")
    if args.max_tokens >= args.max_model_len:
        parser.error("--max-model-len must leave space for the prompt")
    return args


def server_command(args: argparse.Namespace) -> list[str]:
    """Bind the checkpoint to loopback and use the same number of GPUs as Slurm."""
    command = [
        args.vllm, "serve", args.model, "--host", HOST, "--port", str(args.port),
        "--tensor-parallel-size", str(args.gpus), "--max-model-len", str(args.max_model_len),
        "--dtype", "bfloat16", "--generation-config", "vllm",
    ]
    if args.revision:
        command.extend(["--revision", args.revision, "--tokenizer-revision", args.revision])
    return command


def evaluations(args: argparse.Namespace, output: Path) -> Iterator[list[str]]:
    """Share decoding settings while keeping prompt selection and caches independent."""
    common = [
        "--model", args.model, "--base-url", f"http://{HOST}:{args.port}/v1", "--domain", "all",
        "--temperature", "0", "--seed", "42", "--few-shot-seed", "42",
        "--workers", str(args.workers), "--max-tokens", str(args.max_tokens),
    ]
    if args.thinking != "default":
        common.extend(["--thinking", args.thinking])
    if args.smoke:
        common.extend(["--limit", "1"])
    if args.suite in ("corrected", "both"):
        yield [*common, "--prompt-dir", "prompts/corrected/system", "--run-dir", str(output / "corrected")]
    if args.suite in ("sft", "both"):
        yield [*common, "--prompt", "prompts/training/system/sft.json.txt", "--run-dir", str(output / "sft")]


@contextmanager
def background(command: list[str], log: Path) -> Iterator[subprocess.Popen[bytes]]:
    """Stop the process group on success, failed startup, evaluation errors or cancellation."""
    with log.open("ab") as stream:
        process = subprocess.Popen(command, stdout=stream, stderr=subprocess.STDOUT, start_new_session=True)
        try:
            yield process
        finally:
            try:
                os.killpg(process.pid, signal.SIGTERM)
                process.wait(timeout=20)
            except subprocess.TimeoutExpired:
                os.killpg(process.pid, signal.SIGKILL)
            except ProcessLookupError:
                pass
            process.wait()


def wait_for_model(process: subprocess.Popen[bytes], args: argparse.Namespace, key: str) -> None:
    """Reject an unrelated listener and fail promptly if vLLM exits during startup."""
    deadline = time.monotonic() + args.startup_timeout
    request = Request(f"http://{HOST}:{args.port}/v1/models", headers={"Authorization": f"Bearer {key}"})
    opener = build_opener(ProxyHandler({}))
    while time.monotonic() < deadline:
        if process.poll() is not None:
            raise RuntimeError(f"vLLM exited with status {process.returncode}. Check the server log.")
        try:
            with opener.open(request, timeout=3) as response:
                models = [item["id"] for item in json.load(response)["data"]]
            if args.model not in models:
                raise RuntimeError(f"Expected {args.model}, found {models}. Check --port.")
            return
        except HTTPError as exc:
            if exc.code != 503:
                raise RuntimeError(f"Model discovery returned HTTP {exc.code}. Check --port.") from exc
        except OSError:
            pass
        time.sleep(1)
    raise RuntimeError(f"vLLM startup exceeded {args.startup_timeout}s. Check the server log.")


def benchmark(options: list[str], run: wandb.Run | None = None) -> None:
    """Report new replies per wall second and count truncated outputs including cached replies."""
    args = evaluator.arguments(options)
    directory = args.run_dir
    cached = sum(1 for _ in directory.glob("**/raw/*.json"))
    start = time.monotonic()
    if run is None:
        evaluator.run(args)
    else:
        tracked_evaluation(args, run)
    elapsed = time.monotonic() - start
    pairs = truncated = invalid = 0
    for path in directory.glob("**/replies.jsonl"):
        with path.open(encoding="utf-8") as replies:
            for line in replies:
                row = json.loads(line)
                pairs += 1
                truncated += row["finish_reason"] == "length"
                invalid += row["error"] is not None
    print(f"{directory.name}: {pairs} replies, {truncated} truncated, {invalid} failed conversion. "
          f"{pairs - cached} new in {elapsed:.1f}s ({(pairs - cached) / elapsed:.2f} replies/s including scoring).")
    if run is not None:
        run.summary.update({
            f"{directory.name}/pairs": pairs, f"{directory.name}/truncated": truncated,
            f"{directory.name}/invalid": invalid, f"{directory.name}/elapsed_seconds": elapsed,
            f"{directory.name}/new_replies": pairs - cached,
        })


def tracked_evaluation(args: argparse.Namespace, run: wandb.Run) -> None:
    """Track newly saved replies and completed category scores without uploading model responses."""
    import wandb

    suite = args.run_dir.name
    start = time.monotonic()
    initial_completed: int | None = None
    last_log = start
    tokens = {"prompt_tokens": 0, "completion_tokens": 0}
    reported = {key: 0 for key in tokens}
    rows: list[dict[str, Any]] = []

    def report_progress(completed: int, total: int, usage: dict[str, Any] | None) -> None:
        """Log initial progress and flush cumulative counts every five seconds or at completion."""
        nonlocal initial_completed, last_log
        now = time.monotonic()
        first = initial_completed is None
        if first:
            initial_completed = completed
        for key in tokens:
            value = (usage or {}).get(key)
            if isinstance(value, int) and value >= 0:
                tokens[key] += value
                reported[key] += 1
        if not first and completed < total and now - last_log < 5:
            return
        assert initial_completed is not None
        elapsed = max(now - start, 1e-6)
        new = completed - initial_completed
        metrics = {
            "completed": completed, "total": total, "remaining": total - completed,
            "fraction": completed / total, "new_replies": new,
            "replies_per_second": new / elapsed,
        }
        for key in tokens:
            if reported[key]:
                metrics[f"new_{key}"] = tokens[key]
                metrics[f"{key}_per_second"] = tokens[key] / elapsed
                metrics[f"{key}_reported"] = reported[key]
        run.log({f"{suite}/progress/{key}": value for key, value in metrics.items()})
        last_log = now

    def report_result(prompt: evaluator.Prompt, row: dict[str, str | int | None]) -> None:
        """Publish the five F1 scores and failure counts after their CSV is saved."""
        record = {"prompt": prompt.path.stem, **{
            key: float(value) if key.startswith("f1_") and value is not None else value
            for key, value in row.items()
        }}
        rows.append(record)
        columns = list(record)
        prefix = f"{suite}/{record['prompt']}/{row['domain']}"
        metrics = {f"{prefix}/{key}": value for key, value in record.items()
                   if key.startswith("f1_") or key in ("pairs", "invalid", "json_conversion_failed", "malformed_json", "repaired")
                   if value is not None}
        metrics[f"{suite}/category_results"] = wandb.Table(
            columns=columns, data=[[result.get(key) for key in columns] for result in rows],
        )
        run.log(metrics)

    evaluator.run(args, on_progress=report_progress, on_result=report_result)


def main(argv: list[str] | None = None) -> None:
    """Run a single server for the selected suites and protect the resume configuration."""
    args = arguments(argv)
    parent = args.output or Path("benchmark_results") / Path(args.model).name
    output = parent / ("smoke" if args.smoke else "full")
    command = server_command(args)
    print(shlex.join(command))
    if args.dry_run:
        with TemporaryDirectory() as tmp:
            for options in evaluations(args, output):
                print(shlex.join([sys.executable, "evaluate_ists.py", *options]))
                preview = evaluator.arguments([*options, "--prepare-only"])
                preview.run_dir = Path(tmp) / preview.run_dir.name
                evaluator.run(preview)
        return

    if not shutil.which("perl"):
        raise RuntimeError("Perl is required to score the benchmark")
    # Avoid accepting another job's server even if it advertises the same model.
    with socket.socket() as probe:
        probe.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
        probe.bind((HOST, args.port))
    with ExitStack() as stack:
        evaluator.lock_directory(stack, output)
        manifest = output / "server.json"
        version = subprocess.check_output([args.vllm, "--version"], text=True).strip().splitlines()[-1]
        settings = {"command": command, "vllm_version": version}
        if manifest.exists() and json.loads(manifest.read_text()) != settings:
            raise ValueError("Server settings differ from server.json. Choose a new --output.")
        evaluator.write_text(manifest, json.dumps(settings, indent=2))
        job = os.getenv("SLURM_JOB_ID", str(os.getpid()))
        run = None
        if args.wandb:
            try:
                import wandb
            except ImportError as exc:
                raise RuntimeError("Install the tracking dependencies with uv sync --locked --group tracking") from exc
            run = stack.enter_context(wandb.init(
                project=os.getenv("WANDB_PROJECT", "ists-finetuning"),
                group=f"{Path(args.model).name}/system/{output.name}",
                name=f"{Path(args.model).name}/{output.name}/{job}",
                job_type="inference", mode=args.wandb, dir=str(output.resolve()),
                config={
                    "server": settings, "model": args.model, "revision": args.revision,
                    "suite": args.suite, "smoke": args.smoke, "gpus": args.gpus,
                    "workers": args.workers, "max_tokens": args.max_tokens, "thinking": args.thinking,
                    "temperature": 0, "seed": 42, "few_shot_seed": 42, "slurm_job_id": job,
                },
                settings=wandb.Settings(console="off", disable_git=True),
                save_code=False,
            ))
            if args.wandb == "offline":
                executable = Path(sys.executable).with_name("wandb")
                print(f"Live sync: {shlex.quote(str(executable))} beta sync --live "
                      f"{shlex.quote(str(Path(run.dir).parent))}", flush=True)
            else:
                print(f"W&B run: {run.url}", flush=True)
        log = output / f"vllm-{job}.log"
        print(f"vLLM {version} log: {log}")
        if shutil.which("nvidia-smi"):
            stack.enter_context(background([
                "nvidia-smi", "--query-gpu=timestamp,index,name,memory.used,memory.total,utilization.gpu",
                "--format=csv", "--loop=2",
            ], output / f"gpu-{job}.csv"))
        key = secrets.token_urlsafe(32)
        bypass = ",".join(filter(None, (os.getenv("no_proxy") or os.getenv("NO_PROXY"), HOST)))
        os.environ.update(VLLM_API_KEY=key, OPENAI_API_KEY=key, NO_PROXY=bypass, no_proxy=bypass)
        server = stack.enter_context(background(command, log))
        wait_for_model(server, args, key)
        for options in evaluations(args, output):
            benchmark(options, run)


def terminate(signum: int, frame: FrameType | None) -> None:
    """Unwind the server context when Slurm terminates the job."""
    raise SystemExit(128 + signum)


if __name__ == "__main__":
    signal.signal(signal.SIGTERM, terminate)
    try:
        main()
    except (OSError, RuntimeError, ValueError, subprocess.CalledProcessError) as exc:
        sys.exit(str(exc))
