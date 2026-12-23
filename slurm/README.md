# System Chunks inference on Slurm

Run from the repository root. One job starts vLLM on the compute node's
loopback interface, waits for the requested model, runs `evaluate_ists.py`
and stops the server. No SSH tunnel or external API key is needed.
For training jobs see the [training guide](../training/README.md).

| Suite | Prompts | Smoke requests | Full requests |
|---|---|---:|---:|
| `corrected` | Zero-, one- and eight-shot, each in iSTS and JSON | 18 | 6,564 |
| `sft` | Indexed JSON baseline from `prompts/training/system/sft.json.txt` | 3 | 1,094 |
| `both` (default) | Both suites in sequence, sharing one server | 21 | 7,658 |

## Local preview

```bash
MODEL=google/gemma-4-31B-it
uv run --locked --python 3.12 python -m slurm.inference --model "$MODEL" --gpus 2 --smoke --dry-run
uv run --locked --python 3.12 python -m slurm.inference --model "$MODEL" --gpus 2 --full --dry-run
```

These previews render prompts in temporary directories, print the example IDs
and count requests. They do not load weights, start a server or submit jobs.
Two GPUs are an example. Check the allocation, GPU memory, BF16 support and
shared storage before choosing a count.

## Prepare the cluster

Keep the checkout, environments, model snapshot and output on storage visible
to the compute node. Use a compatible CPU architecture, Python 3.12, uv and
Perl. Configure the Slurm grant and any storage overrides in
`slurm/cluster.env`, then source that file before setup. The script
synchronizes both environments with their own lockfiles and runs
`flashinfer download-kernels` where available to install matching kernels
without initializing the vLLM serving CLI on the login node.

```bash
source slurm/cluster.env
bash slurm/setup_inference.sh
```

The [vLLM project](vllm/pyproject.toml) declares vLLM and CUDA 13.0
PyTorch wheels for Linux x86-64 and Python 3.12. uv resolves exact package
versions in the lockfile. The current lock uses vLLM 0.33.0. Use
`uv lock --project slurm/vllm --upgrade --python 3.12` to deliberately
refresh the dependencies and test the updated environment.

The evaluator uses `.venv`. If `SCRATCH` is set, the default storage root
for vLLM and download caches is `$SCRATCH/ists`. Set `ISTS_STORAGE_ROOT`
to a shared storage location on clusters that use different paths.
Without either variable, vLLM uses `.venv-vllm` in the checkout.
Individual paths can be overridden with `ISTS_VLLM_ENV`, `UV_CACHE_DIR`
and `HF_HOME`. Both setup and Slurm jobs read the same defaults.

The evaluator environment includes the lightweight `tracking` dependency
group, which installs W&B without the training dependencies. To enable it in
an existing checkout without synchronizing vLLM or downloading weights, run
`uv sync --locked --group tracking --python 3.12`.

The default lock was chosen for Athena's CUDA 13.2-capable driver and
also works with compatible CUDA 13.0 drivers on other clusters. Check
the driver on the target GPU node before installing. uv's automatic
PyTorch backend detection is available with `uv pip`, while `uv sync`
uses the sources recorded in the project lock. If the driver needs a
different CUDA build, select compatible indexes and versions using
the [vLLM installation guide](https://docs.vllm.ai/en/stable/getting_started/installation/gpu/).
Keep a separate project and lock for that build and set
`ISTS_VLLM_PROJECT` and `ISTS_VLLM_ENV` to its paths. The same setup and
inference scripts work with either environment. Use the same software
versions for comparisons where the hardware permits.

### Stage the model

On a networked node, accept any model access terms and log into Hugging Face
if needed. Then run the setup script with model downloading enabled.

```bash
source slurm/inference_env.sh
"$ISTS_VLLM_ENV/bin/hf" auth login
bash slurm/setup_inference.sh --model "$MODEL"
```

The download uses the Hub cache and prints the model arguments with the
exact resolved revision. Pass `--revision COMMIT` to download a specified
commit. Keep the revision fixed for subsequent runs. Setup installs
precompiled kernels outside the project lock according to the installed
vLLM and FlashInfer versions. The inference environment sync is inexact
to retain these packages on subsequent setup runs.
An existing model snapshot can also be used with `--model /path/to/snapshot`.

## Submit a smoke job

Copy `slurm/cluster.env.example` to `slurm/cluster.env` once. Set the account,
partition, wall time, CPU and RAM to match your grant. Set `ISTS_PYTHON` and
`ISTS_VLLM` if the compute node needs different executable paths.

```bash
source slurm/cluster.env
HF_HUB_OFFLINE=1 sbatch --gres=gpu:2 slurm/inference.sh --smoke \
    --model "${MODEL:?Set MODEL}" --revision "${MODEL_REVISION:?Set MODEL_REVISION}"
```

Set `MODEL` and `MODEL_REVISION` from the setup output. For a local
snapshot, pass its actual path using `--model` and omit `--revision`.
Choose the number of GPUs according to the model and available resources.
Two A100 40 GB GPUs are the initial Gemma inference configuration on
Athena. A single H100 96 GB GPU may suffice on Lem.

The launcher takes the tensor parallel size from `SLURM_GPUS_ON_NODE`.
It uses BF16, a 16,384-token context, eight workers, temperature 0, seed 42,
few-shot seed 42 and up to 1,024 completion tokens. It requests thinking off
through [Gemma's chat template](https://docs.vllm.ai/projects/recipes/en/stable/Google/Gemma4.html).
Missing reasoning counts alone do not verify that thinking is off.
Use `--thinking default` to omit the request. Other controls include
`--port`, `--startup-timeout`, `--workers`, `--max-model-len` and `--max-tokens`.

Smoke uses the first official pair per category and prompt. Use it to check
serving and conversion only. Keep model selection and tuning on validation
data. Check the following before committing to a full run.

- `slurm-<job>.out` reports conversion failures, length truncations and new
  replies per second including scoring. The smoke rate is only a rough check.
- `vllm-<job>.log` records startup and server throughput. If available,
  `nvidia-smi` samples visible device memory and utilization every two seconds
  in `gpu-<job>.csv`. These are device readings including reserved memory.
- Check `review.json`, `replies.jsonl` and `raw/` for format and length problems.
  Keep the same decoding settings for the SFT baseline and fine-tuned models.

## Full run and resume

```bash
HF_HUB_OFFLINE=1 sbatch --gres=gpu:2 slurm/inference.sh --full \
    --model "${MODEL:?Set MODEL}" --revision "${MODEL_REVISION:?Set MODEL_REVISION}"
```

Use `--suite corrected` or `--suite sft` for one suite. The default output
parent is `benchmark_results/<model-directory-name>/`. Pass `--output PATH`
to change it. Under that parent, `smoke/` and `full/` each contain the server
logs, `server.json` and the selected suites. Point the
[results notebook](../notebooks/ists_results.ipynb) at `full/corrected/` or
`full/sft/` separately.

Repeat the same submission after interruption. The launcher checks the server
command and version, and the evaluator checks the prompts, data and inference
settings before reusing cached replies. Keep the port and model path fixed.
Use a fresh `--output` when changing the protocol. Copy the complete output
parent back for analysis. Git ignores the default output and cluster settings.

## Monitor inference with W&B

Tracking is off by default. Add `--wandb offline` or `--wandb online`
to the job arguments. Each Slurm job produces one inference run in the default
`ists-finetuning` project, which can be overridden with `WANDB_PROJECT`.
Resubmissions produce new W&B runs and keep the existing reply cache.

The dashboard records completed, remaining and newly fetched replies per
suite, request throughput, and input and generation token throughput when
the server reports token usage. W&B samples available system metrics,
including GPU utilization and memory. As each category finishes, the run
logs its five F1 scores, conversion counts and a table of completed categories
for each suite. Raw model replies and the evaluators' local files remain
in the benchmark directory.

For nodes without direct W&B connectivity, log in on the login node and
submit with offline tracking.

```bash
.venv/bin/wandb login
source slurm/cluster.env
HF_HUB_OFFLINE=1 sbatch --gres=gpu:2 slurm/inference.sh --full \
    --model "${MODEL:?Set MODEL}" --revision "${MODEL_REVISION:?Set MODEL_REVISION}" \
    --wandb offline
```

Once the job starts, find the command beginning with `Live sync:` in
`slurm-<job>.out`. Run the printed W&B command on the login node, which
can access the same output directory. It uploads tracking data while the
job continues. The W&B run is saved under the benchmark's `wandb/`
directory, so a completed offline run can also be synced later with
`.venv/bin/wandb sync /path/to/offline-run`.

Use `--wandb online` if W&B is reachable from the GPU node and you have
logged in. The launcher prints the run's dashboard URL.
