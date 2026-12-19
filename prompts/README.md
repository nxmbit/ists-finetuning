# Prompt protocol

This document is the source of truth for the corrected iSTS prompt instructions.
The prompt files for each chunk mode and output format must follow these rules.

## Running the corrected benchmark

Use `prompts/corrected/system` or `prompts/corrected/golden` for the six new variants.
The original prompts are kept in `prompts/system` and `prompts/golden` for the historical runs.
The separate `prompts/training/` prompts use numbered words for the base vs fine-tuned comparison.

```bash
uv run python evaluate_ists.py --model gpt-6.1-sol \
    --prompt-dir prompts/corrected/system --domain all \
    --run-dir benchmark_results/gpt-6.1-sol-corrected-system --prepare-only
```

Set `OPENAI_BASE_URL` and, if required, `OPENAI_API_KEY` before preparing a run.
Inspect `<prompt>/<domain>/prompt.txt` and the selected IDs in `run.json`.
Repeat without `--prepare-only` to send requests. A complete run makes 6 × 1094
requests per model and chunk mode, before any retries.

For a supported proxy model, set `--reasoning-effort` to a supported level.
For vLLM templates that accept `enable_thinking`, use `--thinking on` or `--thinking off`.
Omit both to leave the choice to the server. Keep this choice fixed between runs
that compare prompts. Use a fresh directory when changing prompts or generation settings.

Each category has a `replies.jsonl` file with the original content, optional repair,
error and reported reasoning token count per pair. A missing count is stored as null.
Use the category and pair ID together to match predictions for statistical tests.
The files `gold.wa` and `predictions.wa` contain the same IDs. The column `f1_ali`
in `results.csv` is F1 A. The results notebook also computes pooled F1 A.

## Sentence names and relation direction

Call the input sentences **Sentence 1** and **Sentence 2** consistently.

- `SPE1`: the aligned chunk in Sentence 1 is MORE specific than the chunk in Sentence 2.
- `SPE2`: the aligned chunk in Sentence 2 is MORE specific than the chunk in Sentence 1.

Use the other labels as follows: `EQUI` for equivalent meanings, `OPPO` for opposing meanings, including antonyms and negation. Use `SIMI` for
similar meanings when none of `EQUI`, `OPPO`, `SPE1`, or `SPE2` applies. Use
`REL` for related meanings when none of `EQUI`, `OPPO`, `SPE1`, `SPE2`, or
`SIMI` applies. Use `NOALI` when a chunk has no counterpart in the other
sentence.

## Chunk modes

- **GoldChunks:** the bracketed spans mark the supplied chunks. Preserve those
  boundaries exactly. Brackets are delimiters, not words or token positions.
- **SysChunks:** first split each sentence into short, meaningful phrases and
  then align those phrases. Never treat an entire sentence as one chunk.

- One chunk can match several chunks. A group of chunks can also match another group. Put all the word IDs for one match in a single entry.
- A chunk may appear in multiple alignments if it has different semantic relationships with other chunks.
- Include every chunk. Give each chunk with no match its own NOALI entry.

## Scores

Use one integer per aligned pair:

| Score | Meaning |
| ---: | --- |
| 5 | Equivalent meaning (`EQUI` only) |
| 4 | Very similar meaning |
| 3 | Similar meaning |
| 2 | Slightly similar meaning |
| 1 | Very little similarity or relatedness |

`EQUI` must always have score 5, and only `EQUI` may have score 5. `OPPO`,
`SPE1`, `SPE2`, `SIMI`, and `REL` use scores 1–4. `NOALI` is not an aligned
pair and receives no similarity score: encode it as `NIL` in iSTS, or as score
`0` with an empty index array on the missing side in canonical JSON.

## Output

Each prompt specifies a single output format. Both formats use one-based word
IDs, numbered independently in each sentence, with every ID written out.

**iSTS.** Return only the `<sentence>...</sentence>` block. List Sentence 1 in
`<source>` and Sentence 2 in `<translation>`. Put their IDs on the left and
right of `<==>`, respectively. Omit file comments and use three fields per
alignment. These two rows illustrate both directions of `NOALI`.

```text
3 <==> 0 // NOALI // NIL
0 <==> 2 // NOALI // NIL
```

**JSON.** Return only an object containing the `alignments` array. In each
entry, `source_indices` refers to Sentence 1 and `target_indices` to Sentence 2.
Use integer arrays, a single `label` string and an integer `score`. For
`NOALI`, the missing side is `[]` and `score` is 0.

## Few-shot examples

For each domain (`headlines`, `images`, `answers-students`), use a fixed,
deterministically selected set of examples from that domain's training split.
Use the same set for every test pair in that domain. Exclude training pairs
whose normalized sentence pair also occurs in that domain's test split. Never
select a test example or the pair currently being evaluated. Skip duplicate pairs and
examples whose type and score contradict the rubric above. Preserve the
selected example IDs and selection seed in the run artifacts.

Present each example as `Example N`, `Sentence 1`, `Sentence 2`, and `Correct
answer`, using the same output format requested from the model. Do not paste raw
`.wa` blocks or their file-only comments into a prompt.

The 1-shot and 8-shot variants use one and eight examples respectively;
zero-shot uses none. The number of examples and all other instructions must be
consistent between iSTS and JSON variants.

## Extended relation modifiers

The [SemEval 2016 annotation guidelines, pp. 4–7](https://alt.qcri.org/semeval2016/task2/data/uploads/annotationguidelinesinterpretablests2016v2.2.pdf)
allow two optional suffixes, `_FACT` for differences in factuality and
`_POL` for differences in sentiment. The base label determines the score.
