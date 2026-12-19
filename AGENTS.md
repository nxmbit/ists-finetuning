# iSTS fine-tuning

## Scope

Measure how fine-tuning affects phrase alignment, relation types and similarity
scores for full English sentence pairs from SemEval 2016 iSTS.

Paweł's runs use **System Chunks** (`system`), where the model splits each
sentence into phrases. Preserve **Gold Chunks** (`golden`) support in shared
code. The team assignment also covers this mode with bracketed phrases as input.

See `README.md` for the System Chunks plan (35 training runs if one model
receives full fine-tuning) and `materials/tresc.txt` for the original assignment.
Treat the papers, prompts and code in `materials/` as references. Use the
project's own training and evaluation scripts for experiments.

## Working conventions

- Use `uv` and the checked-in `uv.lock`. Keep GPU dependencies in the
  `training` group so evaluation can run without PyTorch. Perl must be on PATH.
- Use Python type annotations and concise docstrings for functions and methods.
  Keep model IDs, hardware profiles and cluster settings configurable.
- Keep `data/` unchanged. Keep credentials, `slurm/cluster.env`,
  `benchmark_results/` and `training_runs/` out of Git. Transfer prior runs separately.
- The report is in Polish. Use “adnotacja” and “kategoria danych” in the report.
  Build it with `make -C latex`. Git tracks `latex/main.tex` and `latex/main.pdf`.
  The report includes `prompts/corrected/system/zero-shot.ists.txt` directly.

## Choose the right prompt

- **Fine-tuning comparison.** Use `prompts/training/system/sft.json.txt` for the
  base model, training, validation and the fine-tuned model. Keep the same
  chat template and generation settings for the before/after comparison.
  The evaluator uses the filename `sft.json.txt` to enable `Pair.indexed()`.
  The prompt has no worked examples. Each training target supplies the JSON.
- **Prompt benchmark.** `prompts/corrected/system/` contains zero-, one- and
  eight-shot prompts in iSTS and JSON. Follow `prompts/README.md`. Pick examples
  once per category from its training data. Exclude test overlaps, duplicates
  and inconsistent type–score pairs. Keep the selection seed and example IDs.
- **Historical runs.** `prompts/system/` and `prompts/golden/` reproduce the
  earlier protocol. The original System Chunks eight-shot prompt reused
  Answers-students test pairs 1–8 across categories. Keep those results
  separate from corrected runs and from the fine-tuning comparison.

## Data and training

`training/prepare_data.py` removes four test overlaps and 16 inconsistent
annotations from 1,836 training pairs. The fixed split (seed 42) gives 1,634
training and 182 validation pairs across three categories. Keep duplicate
pairs together and the split fixed across training seeds. Reserve the 1,094
test pairs for final evaluation. The counts are 344 for `answers-students`,
375 for `images` and 375 for `headlines`.

Launch with `python -m training.launch` as described in `training/README.md`. Method settings live in
`training/configs/`, GPU count and strategy in `training/hardware/`, and
cluster settings in a local copy of `slurm/cluster.env.example`. The launcher
supports one node. LoRA and full fine-tuning support single GPU, DDP and
FSDP2. QLoRA supports single GPU and DDP. W&B is off by default. Use
`--wandb offline` for local logging or `--wandb online` for live uploads.

Compute loss on the assistant answer and end-of-turn token. Choose checkpoints
by pooled validation F1 Type + Score (no penalty). Compare LoRA and QLoRA,
plus full fine-tuning on smaller models when resources permit. The assignment
requires five seeds per experiment and statistical significance testing.
`--slurm --seeds 5` schedules seeds 42–46. Keep per-pair predictions for paired
comparisons. The statistical test and multiple-comparison procedure remain open.

## Evaluation and reporting

- `evaluate_ists.py` uses the OpenAI SDK with `OPENAI_BASE_URL` and, when needed,
  `OPENAI_API_KEY`. Pass `--domain all` for a full run. Without it, only
  eight-shot prompts default to all three categories.
- Record the model, prompt, chunk mode, seed, scorer versions and decoding
  settings. Use either `--reasoning-effort` or `--thinking` when supported.
  Omitting both uses the server default. Missing reasoning
  token counts do not establish that thinking was off.
- Use the public API of `ists_converter/` for JSON and `.wa` conversion.
  Keep legacy formats in `ists_converter/jacyna.py`. Each `alignments` entry
  has `source_indices`, `target_indices`, `label` and `score`. Word IDs start
  at 1 in each sentence. Preserve grouped alignments and optional `_FACT`
  and `_POL` suffixes. For `NOALI`, use one empty array and score 0 in JSON,
  and 0 on the missing side with score `NIL` in `.wa`.
- Resume evaluation with matching settings and the same `--run-dir`. Keep
  `raw/` intact. A failed conversion contributes an empty prediction for that
  pair. Count JSON syntax errors as a subset of conversion failures. Manual corrections
  belong in `repairs/` and must be disclosed when reporting rescored results.
- Retain `run.json`, `results.csv` and each category's `prompt.txt`,
  `replies.jsonl`, `gold.wa`, `predictions.wa` and `review.json`. Pair IDs
  restart in each category. Match records by category and ID.
- Report F1 A (`f1_ali`), F1 Type, F1 Score and both F1 Type + Score variants.
  The primary scorer is `scripts/evalF1_no_penalty.pl`. It retains empty
  sentence records and still penalizes score differences. The supplementary
  `scripts/evalF1_penalty.pl` relaxes two type comparisons.
- For pooled F1, renumber and combine the sentence records, then run the
  scorers again as in `notebooks/ists_results.ipynb`. Averaging category F1
  values gives a different statistic. Check protocol compatibility before
  comparing with `materials/Jacyna/nlp.xlsx` or `results/summary_v5.3.xlsx`.

## Local checks

Run from the repository root. The first command skips tests whose optional
training dependencies are absent. The second runs the full suite on CPU.

```bash
uv run --locked --python 3.12 python -m unittest discover -s tests
uv run --locked --group training --python 3.12 python -m unittest discover -s tests
```

Preview the inputs and the Slurm command without contacting a model or
submitting a job. Use a fresh run directory if the preview settings change.

```bash
uv run --locked --python 3.12 python evaluate_ists.py --model preview --domain all \
    --prompt prompts/training/system/sft.json.txt --limit 1 --prepare-only
uv run --locked --group training --python 3.12 python -m training.launch \
    --model google/gemma-4-31B-it --chunks system --hardware training/hardware/fsdp-4.yaml \
    --config training/configs/lora.yaml --slurm --smoke --dry-run
```

A dry run checks arguments only. Validate GPU memory, distributed training and
checkpoint saving on the target hardware before estimating a full run.
