# RE Benchmarks

This directory contains the two benchmark files used in **HalluRE-Med**.

| File | Rows | Description |
|---|---|---|
| `unified_RE_benchmark.jsonl` | 6,401 | Unified relation-extraction benchmark (one JSON object per source row). |
| `re_hallu_benchmark.jsonl` | 17,653 | HalluRE-Med hallucination benchmark (relation hallucination, incompleteness, overgeneration, context-induced). |

`MANIFEST.json` gives the SHA-256 of each file.



## Note on DDI `NON` annotations

DDI `NON` pairs remain in `unified_RE_benchmark.jsonl` as gold negative annotation from the source corpus, used only to select overgeneration targets (pairs the DDI annotators judged the sentence not to describe as interacting; this does not establish that the drugs cannot interact). They are never shown to a model: `render_record()` in `scripts/run_hallu_detection.py` omits them for all records, so on the evaluation prompts their presence does not separate clean from hallucinated records. They are also excluded from the end-to-end RE gold set by default (`--ddi_include_non` is off).
