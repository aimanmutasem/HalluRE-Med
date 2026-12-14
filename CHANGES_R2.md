# Changes for revision R2 (Reviewer 3, Major Comment 1)

## Problem
In the earlier public export, a record's format revealed its class in the
hallucination-detection track:

| Cue | Clean rows | Hallucinated rows |
|---|---|---|
| Argument roles | empty | filled (`arg1/arg2`, `e1/e2`, `span`, `entity1/entity2`) |
| DDI `NON` relations | shown | never present |
| Position of the overgeneration relation | n/a | always last |
| Relation order in storage | 86% canonical | 62% canonical |
| DDI argument order | always mention order | 59 context-induced relations reversed |

`render_record()` in `run_hallu_detection.py` copied stored roles, every
label (including `NON`) and the stored order straight into the prompt.

## Fix
* `scripts/hallure_canon.py` (new): one canonical relation view for all
  scripts. `NON` hidden; roles derived from dataset convention and argument
  position (CHEMPROT chemical = `arg1`; DDI `e1/e2` in mention order;
  BioRED `entity1/entity2` in inventory order; DCE all `span`); relations
  sorted by argument position, then label.
* `scripts/run_hallu_detection.py`: `render_record()` renders relations
  only through the canonical view; the old path (stored roles, NON, stored
  order) is removed from the pipeline. New self-tests: same relations give
  byte-identical prompts whatever the stored roles, `NON` or order.
* `scripts/validate_re_hallu.py`: gold and modified relations are compared
  in the canonical view. Before this, a gold relation with an empty role
  never matched the same relation with a filled role, so the CHANGE_SUMMARY
  shown to validators reported removals and additions instead of a single
  relabel.
* `scripts/generate_re_hallu.py`: fills empty roles on load (the structural
  validator requires roles) and emits relations in canonical form.
* `scripts/normalize_release.py` (new): rewrites both data files into one
  storage format and writes `data/MANIFEST.json`. Originals kept in
  `data/original/`.
* `scripts/audit_leakage.py` (new): single-cue rules and grouped-CV
  classifier probes on the exact rendered prompts. Holds the only copy of
  the pre-revision renderer (`legacy`), used solely to reproduce the leak.

## Verification on the real files
* Released files, legacy rendering: role rule acc/F1 1.000; NON rule
  acc 0.862, F1 0.914 (reproduces the reviewer exactly).
* Canonical rendering: role rule and NON rule at the class prior.
* RE-track gold (run_e2e_llm.py extraction) identical in all 6,401 rows.
* All 24,054 detection prompts byte-identical whether built from the
  released or the normalised files.
* Only content-level change: 59 DDI context-induced relations put in
  mention order (DDI labels are undirected).

## Not changed
* `run_e2e_llm.py` (RE track): never shows stored relations to a model.
* Prompt files, labels, arguments, text, entities and provenance.

## Remaining structural cues (measured, not format)
* 23.8% of clean rows (DDI rows whose only relations are `NON`) show an
  empty relation list; no hallucinated instance is empty. "Empty -> clean"
  scores accuracy 0.797, balanced accuracy 0.619.
* Hallucinated instances come from relation-richer rows (mean 4.27 vs 2.77
  relations, 10.3 vs 7.8 entities). A count-based probe reaches ROC-AUC
  0.74.
* Context is non-empty for every instance in both classes: no context cue.

## Further changes (Reviewer 3, R2 Comments 3-9)
* `scripts/bootstrap_c3.py` (new): balanced accuracy and paired,
  document-clustered bootstrap 95% CIs (2,000 replicates, stratified by
  corpus; each source row kept with its variants, DDI sentences grouped by
  document) for all-instance accuracy, BA, F1, type macro-F1 and strict RE
  macro-F1. Outputs in `outputs/c3/`.
* Type classification is scored as the paper states (top-1 label, all
  instances, abstentions as errors). The earlier Table XIII used decided
  instances with multi-label credit; only UltraMedical-8B changes materially
  (0.153 -> 0.122). See `outputs/c3/table13_top1_all_instances.csv`.
* Oracle-setting precision/recall for Table VII: `outputs/c4/`.
* `scripts/run_e2e_llm.py`: the diagnostic slices (gold-relation density,
  text length) now use strict scoring, like every reported RE number; per-row
  outputs also carry `tp_strict`/`fp_strict`/`fn_strict`. Strict vs. lenient
  Table VIII: `outputs/c5/`.
* `scripts/generate_re_hallu.py`: the per-category targets (5,281 / 3,087 /
  4,815 / 4,470) reproduce the released benchmark exactly; a target `<= 0`
  now disables the cap (previously `0` returned a single instance for the
  rule-based categories).
* Wording: DDI `NON` pairs are described as unsupported by the source
  sentence, not as "certified" non-interacting.
