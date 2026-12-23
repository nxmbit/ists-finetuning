# Fine-tuning language models for SemEval 2016 iSTS

Does fine-tuning help a language model find corresponding phrases in two
English sentences, identify their relationship and score their similarity?
We compare each model before and after fine-tuning and measure how much
training time and GPU memory LoRA, QLoRA and full fine-tuning require.

The [original assignment](materials/tresc.txt) covers two versions of
Interpretable Semantic Textual Similarity (iSTS). This experiment focuses on
**System Chunks**, where the model splits each sentence into phrases.
The code also supports **Gold Chunks**, where the input supplies the phrase
boundaries. The training plan below covers System Chunks only.

**Current status.** The [first-stage report](latex/main.pdf) covers the original
prompt experiments. The next step is to run the corrected Gemma prompt
benchmark and SFT baseline on the cluster. The training pipeline has passed
local CPU checks. GPU memory use, validation and checkpoint saving still
need verification.

## What the model predicts

This pair comes from the Images training set, record 268. The input numbers
words independently in each sentence. The model chooses the phrase boundaries.

```text
Sentence 1
1:A 2:close-up 3:of 4:a 5:brown 6:horse 7:.

Sentence 2
1:A 2:close-up 3:of 4:a 5:horse 6:.
```

The reference answer groups the words into four alignments.

```json
{
  "alignments": [
    {"source_indices": [3, 4, 5, 6], "target_indices": [3, 4, 5], "label": "SPE1", "score": 4},
    {"source_indices": [1, 2], "target_indices": [1, 2], "label": "EQUI", "score": 5},
    {"source_indices": [7], "target_indices": [], "label": "NOALI", "score": 0},
    {"source_indices": [], "target_indices": [6], "label": "NOALI", "score": 0}
  ]
}
```

“Of a brown horse” is more specific than “of a horse”, so the first entry
gets `SPE1`. “A close-up” means the same thing in both sentences (`EQUI`).
The reference leaves each period unaligned (`NOALI`). The
[converter](ists_converter/) restores the original words and writes the
SemEval `.wa` format for scoring. It preserves the optional `_FACT` and `_POL`
modifiers for differences in factuality and sentiment.

## Run a local check

Use Python 3.12, [uv](https://docs.astral.sh/uv/) and Perl. Run these commands
from the repository root on Linux or macOS. The preview prepares one input per
category without a GPU, an API key or a model server.

```bash
uv run --locked --python 3.12 python evaluate_ists.py \
    --model preview --prompt prompts/training/system/sft.json.txt \
    --domain all --limit 1 --prepare-only
```

The evaluator prints the run directory under `benchmark_results/` and reports
three pending calls. Inspect `run.json` and each category's `prompt.txt`.
To run the tests, including the bundled Perl scorers, use

```bash
uv run --locked --python 3.12 python -m unittest discover -s tests
```

Add `--group training` after `uv run` to include the optional CPU training tests.

## Data

The [data preparation code](training/prepare_data.py) removes four training
pairs that overlap with the test set and 16 with inconsistent relation types
and scores. It groups duplicate pairs together and holds out about 10% of each
category for validation. The split seed stays at 42 across training runs.

| Category | Original training pairs | Excluded | Train | Validation | Official test |
|---|---:|---:|---:|---:|---:|
| Answers-students | 330 | 3 | 294 | 33 | 344 |
| Images | 750 | 7 | 669 | 74 | 375 |
| Headlines | 756 | 10 | 671 | 75 | 375 |
| **Total** | **1,836** | **20** | **1,634** | **182** | **1,094** |

Each run trains on all three categories together. To inspect the conversations,
split IDs and reasons for exclusions in `training_runs/data/system/`, run

```bash
uv run --locked --python 3.12 python -m training.prepare_data --chunks system
```

## Experimental design

### Measuring the effect of fine-tuning

1. Evaluate each original checkpoint with the [System Chunks training prompt](prompts/training/system/sft.json.txt).
   Use the same prompt, word numbering, chat template and decoding settings for
   the corresponding fine-tuned model. The filename `sft.json.txt` enables
   numbering in the evaluator. The prompt contains no worked examples.
2. Train on the reference JSON answers. Compute loss only on the assistant
   answer and the end-of-turn token. After each epoch, generate validation
   answers and select the checkpoint with the highest pooled F1 Type + Score
   (no penalty). Use validation results for hyperparameter selection.
3. Freeze the configuration and run five training seeds (42–46). Evaluate the
   selected checkpoint from each run on the same official test pairs. Record
   training time, peak GPU memory and trainable parameter count alongside F1.

The first-stage report proposes **Gemma 4 31B IT** and
**Qwen3.8-27B**. The third model and the candidate for full fine-tuning depend
on measured GPU memory and runtime. The current training prompt linked above
supersedes the draft in the report.

| Planned method | Models | Seeds per model | Training runs |
|---|---:|---:|---:|
| LoRA | 3 | 5 | 15 |
| QLoRA | 3 | 5 | 15 |
| Full fine-tuning, if resources permit | 1 | 5 | 5 |
| **Planned total** | | | **35** |

This count excludes pilot runs and inference. For a first check, preview a
single Slurm job with the four-GPU FSDP2 profile. The command prints what
would be submitted.

```bash
uv run --locked --group training --python 3.12 python -m training.launch \
    --experiment training/experiments/gemma-4-31B-it-system-lora-grid.yaml \
    --slurm --smoke --rank 32 --seed 100 --dry-run
```

The [Gemma experiment](training/experiments/gemma-4-31B-it-system-lora-grid.yaml)
pins the model revision and links to Gemma's own
[LoRA settings](training/configs/gemma-4-31B-it-lora.yaml) and
[search grid](training/grids/gemma-4-31B-it-lora-grid.yaml).
The grid runs six validation trials with seed 100. Follow the
[grid guide](training/GRID.md) to set up separate files for another model.
On a prepared login node, `bash slurm/grid.sh` runs the grid in one allocation.
The first trial counts toward the search. Use `bash slurm/grid.sh --report`
to check scores and `bash slurm/grid.sh --resume` after a stopped job.
See the [training guide](training/README.md) for cluster configuration,
memory checks, five-seed jobs, W&B and resuming.
The launcher supports one node. Use single GPU or DDP for QLoRA.

### Comparing prompts and reference models

The separate [prompt benchmark](prompts/README.md) compares zero, one and
eight examples in two output formats, iSTS and JSON. For each category, the
evaluator selects a fixed set of examples from that category's training data
and records their IDs and seed. It filters duplicates, test overlaps and
inconsistent scores. Use `--prompt-dir prompts/corrected/system --domain all`
for all six variants (6,564 requests per model before retries).

The [historical benchmark](prompts/system/) follows the work of
[Jacyna and colleagues](materials/Jacyna/). GPT-6.1 Sol completed all seven
original variants, Claude Opus 5.5 completed only eight-shot iSTS, and
Gemma 4 31B IT completed five variants. The original eight-shot prompt reused
Answers-students test pairs 1–8 across all categories. Keep these results
separate from the corrected benchmark and the fine-tuning comparison.

## Run inference on Slurm

The [single-node inference launcher](slurm/README.md) starts vLLM, runs the
six corrected System Chunks prompts and the separate SFT baseline, then stops
the server. Preview both suites locally without a GPU, Slurm or model weights.
The GPU count is an example.

```bash
uv run --locked --python 3.12 python -m slurm.inference \
    --model google/gemma-4-31B-it --gpus 2 --smoke --dry-run
```

The smoke job makes 21 requests. Replace `--smoke` with `--full` to preview
all 7,658 requests. Follow the [cluster setup and submission guide](slurm/README.md)
before running on a GPU node.

## Evaluate a served model

Serve the model through an OpenAI-compatible endpoint such as vLLM or a
LiteLLM proxy. Set `OPENAI_API_KEY` if the endpoint requires authentication.
Replace `base-model` with the server's model alias. This command requests
all 1,094 test pairs.

```bash
export OPENAI_BASE_URL=http://localhost:8000/v1
uv run --locked --python 3.12 python evaluate_ists.py \
    --model base-model --prompt prompts/training/system/sft.json.txt \
    --domain all --temperature 0 --max-tokens 1024 --workers 8 \
    --run-dir benchmark_results/base-system
```

Use a distinct model alias and run directory for each checkpoint. Repeat the
same command to resume an interrupted run. Set `--reasoning-effort` or
`--thinking` when supported and keep it fixed across comparisons. If omitted,
report the server default as unspecified.

## Scoring and reproducibility

The [Perl scorers](scripts/) report alignment F1 (F1 A), F1 Type, F1 Score
and F1 Type + Score. The primary metric uses `evalF1_no_penalty.pl`, which
still penalizes score differences. The supplementary `evalF1_penalty.pl`
relaxes two type comparisons. Report each category separately and pool the
three categories by rescoring their combined records with unique IDs.

- Keep `run.json` and `results.csv` with the category folders. Use category
  and pair ID together to match predictions across runs.
- Preserve `raw/`, `replies.jsonl`, `gold.wa` and `predictions.wa` for rescoring.
  A reply that fails conversion counts as an empty prediction. Inspect
  `review.json` and `malformed/` for causes. Put manual edits in `repairs/` and
  report repaired results separately.
- The assignment requires significance testing across experiments. The test
  and correction for multiple comparisons are still open. Check the scoring
  protocol before adding results to the [comparison workbook](results/summary_v5.3.xlsx).

## Repository guide

Git ignores `training_runs/` and `benchmark_results/`. Transfer them separately
when moving experiments to another computer.

| Path | Purpose |
|---|---|
| [data/](data/) | Original SemEval sentence pairs, chunks and reference alignments |
| [evaluate_ists.py](evaluate_ists.py) | Inference, reply caching, conversion and scoring |
| [training/](training/) and [slurm/](slurm/) | Data preparation, training, validation and job submission |
| [Colab notebook](notebooks/colab_ists_eval.ipynb) | Serve and evaluate a local model with vLLM |
| [Results notebook](notebooks/ists_results.ipynb) | Per-category and pooled scores for saved runs |
| [latex/](latex/) | Polish project report and build instructions |
| [materials/](materials/) | Assignment, previous projects and reference papers |
