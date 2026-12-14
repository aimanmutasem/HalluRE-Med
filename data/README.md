# RE Benchmarks

This directory contains the two benchmark files used in **HalluRE-Med**.

| File | Rows | Description |
|---|---|---|
| `unified_RE_benchmark.jsonl` | 6,401 | Unified relation-extraction benchmark (one JSON object per source row). |
| `re_hallu_benchmark.jsonl` | 17,653 | HalluRE-Med hallucination benchmark (relation hallucination, incompleteness, overgeneration, context-induced). |

`MANIFEST.json` gives the SHA-256 of each file.

## Revision R2: corrected, format-normalised release

An earlier export of these files (previously linked from Google Drive) let the
*storage format* reveal a record's class: clean rows had no argument roles,
hallucinated rows always did, and relation order differed between the two.
The files here supersede that export. They were regenerated with
`scripts/normalize_release.py`, so clean and hallucinated records share one
storage format: conventional argument roles and argument/relation order in
both files. Labels, argument sets, text, context, entities and provenance are
unchanged (the RE-track gold is identical in all 6,401 rows), except that 59
LLM-generated DDI context-induced relations are stored in mention order.
`MANIFEST.json` also records the SHA-256 of the previous export.

DDI `NON` annotations remain in `unified_RE_benchmark.jsonl` as gold negative
annotation. They mark drug pairs the DDI annotators judged the sentence not to
describe as interacting; they do not establish that the drugs cannot interact.
`run_hallu_detection.py` never shows them to an evaluated model.
