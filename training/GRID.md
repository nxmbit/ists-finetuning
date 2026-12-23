# Selecting LoRA hyperparameters

The [Gemma experiment](experiments/gemma-4-31B-it-system-lora-grid.yaml)
pins the model ID, revision, chunk mode and W&B mode. Gemma has its own
[LoRA settings](configs/gemma-4-31B-it-lora.yaml) and
[search grid](grids/gemma-4-31B-it-lora-grid.yaml). The grid overrides
the method's rank and learning rate for each trial. The
[hardware profile](hardware/fsdp-4.yaml) can be shared across models.
Paths are relative to the repository root. The experiment filename identifies
the Slurm job and its log files. The launcher reads the model ID from the YAML.

For another model, copy and rename all three files. In the new experiment,
update `model`, `revision`, `config` and `grid`. Omit `revision` for a local
checkpoint. The generic `configs/lora.yaml` and `grids/lora.yaml` remain
available for direct CLI runs. Editing them has no effect on Gemma.
Use the same weights and chat template for base inference and training.
The existing `--chat-template` and `--target-modules` options also work with a grid.

Each candidate starts from the base weights. Gemma's LoRA configuration
runs three complete epochs with global batch 16 and alpha equal to twice
the rank. With [four GPUs](hardware/fsdp-4.yaml) each GPU processes one
example per microbatch and accumulates gradients over four microbatches.

| Trial IDs | Rank | Alpha | Learning rates in task order |
|---|---:|---:|---|
| 0, 1, 2 | 16 | 32 | 0.0001, 0.00015, 0.0002 |
| 3, 4, 5 | 32 | 64 | 0.0001, 0.00015, 0.0002 |

All trials use training seed 100. Split seed 42 keeps the same 1,634 training
and 182 validation pairs. Each epoch is scored on pooled validation F1
Type + Score (no penalty). An exact tie favors the earlier epoch within
a trial and then the earlier trial in YAML order across trials. Keep all
1,094 test pairs for final comparisons. Use fresh training seeds 42–46
for the selected configuration. Transferring its rank and learning rate to
QLoRA compares methods under matched settings. QLoRA is not tuned separately
in this protocol.

## Run the grid in one Slurm allocation

From the repository root on the login node, with `slurm/cluster.env` configured
and the model cached, run the following command. The first launch needs
internet access on the login node to install any missing kernels.

```bash
bash slurm/grid.sh
```

The script selects the only YAML in `training/experiments/`. When there are
several, pass the desired path or set `ISTS_EXPERIMENT` in `slurm/cluster.env`.
The script uses the storage locations from inference, syncs the locked training
environment with uv, and checks Perl, the data split, the prompt, the presence
of the model shards and the configured CUDA kernels. It installs missing
kernels in shared storage and verifies that the training environment can
resolve them offline before submitting. A failed check stops before submission.

The job starts trial 0 as a full run. Each trial starts a fresh process group
on the same allocation. After each training process exits successfully, the
worker checks for the export directory and summary and prints the validation
ranking. A training or scoring failure stops the job. A separate smoke run is
optional. GPU memory, FSDP and actual kernel execution are first tested by
training.

**The time limit covers all trials together.** Slurm may take longer to
schedule a longer allocation. If time runs out, wait for the job to stop and
use `--resume`. This requests a new allocation, skips completed trials, and
restarts interrupted training from the last saved epoch when available.
Work since that checkpoint may repeat. Keep the experiment, code and cache
unchanged while running or resuming.

| Task | Command |
|---|---|
| Preview the plan without submitting or testing the GPU | `bash slurm/grid.sh --dry-run` |
| Check the queue | `squeue -u "$USER"` |
| Read completed scores | `bash slurm/grid.sh --report` |
| Resume after a failure or timeout | `bash slurm/grid.sh --resume` |

The log is `slurm-<experiment>-<job-id>.out`. Results default to
`$ISTS_STORAGE_ROOT/training_runs/<experiment>/`. The plan is in
`grid.json` and each `trial-<index>/` contains its own validation outputs,
checkpoints and offline W&B run. The report checks run settings, data and
chat template hashes and prints the winner after all trials finish.

## Setup for a fresh checkout

Set the account, partition and time limit in a local `slurm/cluster.env`.
Use `ISTS_STORAGE_ROOT` to specify shared storage on a cluster without
`SCRATCH`. The default is `$SCRATCH/ists`. An explicit `ISTS_PYTHON` selects
a prepared training interpreter and skips uv sync. Stage the model and
its tokenizer at the pinned revision in the shared Hugging Face cache.

### Kernel installation on the cluster

The one-job launcher reads `hub_kernels` from the experiment. Gemma requests
`kernels-community/activation` v2 to match the
[Transformers mapping](https://github.com/huggingface/transformers/blob/v5.27.1/src/transformers/integrations/hub_kernels.py).
The training environment selects a CUDA build for its installed PyTorch.
The launcher checks the local cache first, including on resume. It downloads
only when the requested version or build is missing or incomplete.

By default, the cache is `$ISTS_STORAGE_ROOT/kernels`. To place it elsewhere,
export `KERNELS_CACHE` in `slurm/cluster.env` with a path visible to both
login and compute nodes. The cache survives code updates. An older
`benchmark_results/kernel-cache` directory is ignored unless explicitly selected.

The launcher records the resolved kernel snapshot and build variant in
`grid.json` and each `run.json`. Compute jobs use `HF_HUB_OFFLINE=1`.
Changing the build between submissions will prevent resuming the same
experiment. To run with built-in operations, copy the experiment under
a new name and remove `hub_kernels`.

### Optional independent Slurm tasks

The low-level launcher still supports an array. This gives each trial its
own time limit and queue wait. For this mode, set up the environment manually.

```bash
source slurm/cluster.env
source slurm/inference_env.sh
export UV_PROJECT_ENVIRONMENT="${ISTS_STORAGE_ROOT:?Set a shared storage root}/venv-training"
uv sync --locked --group training --python 3.12
source "$UV_PROJECT_ENVIRONMENT/bin/activate"
export ISTS_PYTHON="$UV_PROJECT_ENVIRONMENT/bin/python"
export HF_HUB_OFFLINE=1
EXPERIMENT=training/experiments/gemma-4-31B-it-system-lora-grid.yaml
RUN="$ISTS_STORAGE_ROOT/training_runs/$(basename "$EXPERIMENT" .yaml)-array"
launch=(python -m training.launch --slurm --experiment "$EXPERIMENT")
"${launch[@]}" --output "$RUN" --dry-run
```

Remove `--dry-run` to submit the array. The default `max_parallel: 1` limits
concurrency to one task. Logs are `slurm-<experiment>-<array-job-id>_<index>.out`.
The low-level launcher uses the kernel environment variables for arrays.
Use `--smoke --rank 32 --seed 100 --output "$RUN-smoke"` with
`"${launch[@]}"` for a separate one-step job if desired.

## Reusing the launcher

- Use `--hardware` or `--wandb` to override those experiment defaults.
  These overrides apply to the low-level launcher.
- Copy the grid YAML to change `seed`, `max_parallel` and `parameters`.
  Each parameter takes a list. The launcher evaluates the Cartesian product.
  Omit `max_parallel` to let Slurm determine concurrency.
- Sweep `learning_rate`, `epochs`, `weight_decay` or `warmup`. For LoRA
  and QLoRA you can also sweep `rank`, `dropout` and `alpha_multiplier`.
  Keep fixed values in the method YAML. For alpha equal to rank, use
  `alpha_multiplier: 1`. Set batch sizes in the hardware and method files.
- Without an experiment file, pass `--model`, `--grid` and optionally
  `--revision`. Select the method with `--config` and the GPU strategy with `--hardware`.
  QLoRA supports single GPU or DDP. Full fine-tuning needs a grid without
  adapter parameters. Select System or Gold Chunks with `--chunks system`
  or `--chunks golden` in a checkout with the corresponding prompt.
- The legacy `--pilot` selects [the original four combinations](grids/pilot.yaml).
  Without `--output` the default grid directory is
  `training_runs/pilots/<model>/<chunks>/<grid-name>/`.
