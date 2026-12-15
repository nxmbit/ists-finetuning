# Prompt protocol

This document is the source of truth for the corrected iSTS prompt instructions.
The prompt files for each chunk mode and output format must follow these rules.

## Sentence names and relation direction

Call the input sentences **Sentence 1** and **Sentence 2** consistently.

- `SPE1`: the aligned chunk in Sentence 1 is MORE specific than the chunk in Sentence 2.
- `SPE2`: the aligned chunk in Sentence 2 is MORE specific than the chunk in Sentence 1.

Use the other labels as follows: `EQUI` for equivalent meanings, `OPPO` for opposing meanings, including antonyms and negation. Use `SIMI` for
similar meanings when none of `EQUI`, `OPPO`, `SPE1`, or `SPE2` applies. Use
`REL` for related meanings when none of `EQUI`, `OPPO`, `SPE1`, `SPE2`, or
`SIMI` applies. Use `NOALI` when a chunk has no counterpart in the other
sentence.
Preserve the optional `FACT` and `POL` modifiers with the base label when they
apply (for example, `EQUI_FACT` or `OPPO_POL`).

## Chunk modes

- **GoldChunks:** the bracketed spans mark the supplied chunks. Preserve those
  boundaries exactly. Brackets are delimiters, not words or token positions.
- **SysChunks:** first split each sentence into short, meaningful phrases and
  then align those phrases. Never treat an entire sentence as one chunk.

Every aligned pair receives exactly one relation type and one score. Include
every chunk that has no counterpart as a `NOALI` alignment.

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

Return only the requested `<sentence>...</sentence>` block, with no prose,
Markdown fences, or reasoning. Use the iSTS structure and write every word
index explicitly (`8 9 10`, never `8-10`). For `NOALI`, put the indices of
the unaligned chunk on its side and `0` on the empty side. The prompt template shows both directions:

```text
3 4 <==> 0 // NOALI // NIL
0 <==> 5 6 // NOALI // NIL
```

The sentence block must contain one type and one score per alignment. Do not
include `.wa` file comments such as `// Sentence 1 text` unless they are part
of the required output schema.

## Few-shot examples

For each domain (`headlines`, `images`, `answers-students`), use a fixed,
deterministically selected set of examples from that domain's training split.
Use the same set for every test pair in that domain. Exclude training pairs
whose normalized sentence pair also occurs in that domain's test split. Never
select a test example or the pair currently being evaluated. Preserve the
selected example IDs and selection seed in the run artifacts.

Present each example as `Example N`, `Sentence 1`, `Sentence 2`, and `Correct
answer`, using the same output format requested from the model. Do not paste raw
`.wa` blocks or their file-only comments into a prompt.

The 1-shot and 8-shot variants use one and eight examples respectively;
zero-shot uses none. The number of examples and all other instructions must be
consistent between iSTS and JSON variants.

## Extended relation modifiers

When a prompt or output format supports extended labels, preserve the `FACT`
and `POL` modifiers with their base relation (for example `EQUI_FACT` or
`OPPO_POL`). Do not silently strip them. This is required for training and
export; confirm the evaluator's accepted representation before scoring such
outputs.
