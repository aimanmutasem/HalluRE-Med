#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Leakage audit for the HalluRE-Med detection track.

Answers Reviewer 3 (R2, Major Comment 1): can the class of a record be read
off its *format*, without judging its content?

The audit builds the exact evaluation set used by run_hallu_detection.py
(same build_eval_set, seed and negative ratio), renders every instance with
the exact render_record() the models see, and then measures, on the
rendered prompts only:

  1. the reviewer's two rules
       - role rule : predict "hallucinated" iff any argument role is non-empty
       - NON rule  : predict "hallucinated" iff no NON relation is shown
     plus two further single-cue rules we checked ourselves
       - empty rule   : predict "clean" iff the relation list is empty
       - context rule : predict "hallucinated" iff the context is non-empty
  2. surface-feature classifiers (logistic regression and gradient-boosted
     trees, 5-fold cross-validation grouped by source document so a source
     row and its variants never straddle folds) on two feature sets
       - format    : role presence/absence, NON presence, relation order
       - structure : format + relation/entity counts, empty-relation flag,
                     context presence/length, text length, dataset
     reporting ROC-AUC and balanced accuracy (0.5 = no information).
  3. the same classifiers for the four-way type task (macro-F1 against a
     majority-class and a stratified-chance reference).

Run it for --render_modes legacy (a reproduction of the pre-revision
prompts, kept only inside this script) and canonical (what
run_hallu_detection.py sends) to show the leak before and after the fix:

python scripts/audit_leakage.py \
    --unified_jsonl data/unified_RE_benchmark.jsonl \
    --hallu_jsonl   data/re_hallu_benchmark.jsonl \
    --out_dir       outputs/leakage_audit

scikit-learn is needed for part 2-3 only; the rules run without it.
"""

from __future__ import annotations

import argparse
import json
import math
import os
import sys
from collections import Counter, defaultdict
from typing import Any, Dict, List, Sequence

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import run_hallu_detection as rhd  # noqa: E402
from hallure_canon import is_canonical_order, negative_labels  # noqa: E402

FORMAT_FEATURES = ["any_nonempty_role", "any_empty_role", "has_negative_label",
                   "relations_in_canonical_order"]
STRUCTURE_FEATURES = FORMAT_FEATURES + ["n_relations", "empty_relations", "n_entities",
                                        "context_nonempty", "log_context_len", "log_text_len"]
DATASETS = ["CHEMPROT", "DDI", "DCE", "BIORED"]


def _legacy_payload(record: Dict[str, Any]) -> Dict[str, Any]:
    """Reproduction of the PRE-REVISION render_record() relation view, kept
    here only so the audit can show the leak Reviewer 3 reported. It copies
    stored roles (empty in the clean file), every label including DDI NON,
    and the stored relation order. The evaluation pipeline no longer
    contains this code path."""
    payload = json.loads(rhd.render_record(record, with_text=True)[0].split("\n\n[NOTE:")[0])
    payload["relations"] = [
        {"label": r.get("label", ""),
         "arguments": [{"role": a.get("role", ""), "entity_id": str(a.get("entity_id", ""))}
                       for a in (r.get("arguments") or [])]}
        for r in (record.get("relations") or [])[:80]]
    return payload


def rendered_payload(inst: rhd.Instance, render_mode: str) -> Dict[str, Any]:
    if render_mode == "legacy":
        return _legacy_payload(inst.record)
    if render_mode != "canonical":
        raise ValueError(f"render_mode must be legacy or canonical, got {render_mode!r}")
    txt, _ = rhd.render_record(inst.record, with_text=True)
    return json.loads(txt.split("\n\n[NOTE:")[0])


def features(inst: rhd.Instance, payload: Dict[str, Any]) -> Dict[str, float]:
    rels = payload.get("relations") or []
    args = [a for r in rels for a in (r.get("arguments") or [])]
    neg = negative_labels(inst.record)
    view = {"dataset": inst.dataset, "entities": inst.record.get("entities") or [],
            "mentions": inst.record.get("mentions") or [], "relations": rels}
    ctx = payload.get("context") or ""
    text = payload.get("text") or ""
    f = {
        "any_nonempty_role": float(any(a.get("role") for a in args)),
        "any_empty_role": float(any(not a.get("role") for a in args)),
        "has_negative_label": float(any(r.get("label") in neg for r in rels)),
        "relations_in_canonical_order": float(is_canonical_order(view)),
        "n_relations": float(len(rels)),
        "empty_relations": float(len(rels) == 0),
        "n_entities": float(len(payload.get("entities") or [])),
        "context_nonempty": float(bool(ctx.strip())),
        "log_context_len": math.log1p(len(ctx)),
        "log_text_len": math.log1p(len(text)),
    }
    for d in DATASETS:
        f[f"ds_{d}"] = float(inst.dataset == d)
    return f


def score(y: Sequence[int], pred: Sequence[int]) -> Dict[str, float]:
    tp = sum(1 for a, b in zip(y, pred) if a and b)
    fp = sum(1 for a, b in zip(y, pred) if not a and b)
    fn = sum(1 for a, b in zip(y, pred) if a and not b)
    tn = sum(1 for a, b in zip(y, pred) if not a and not b)
    n = len(y)
    prec = tp / (tp + fp) if tp + fp else 0.0
    rec = tp / (tp + fn) if tp + fn else 0.0
    spec = tn / (tn + fp) if tn + fp else 0.0
    f1 = 2 * prec * rec / (prec + rec) if prec + rec else 0.0
    return {"accuracy": round((tp + tn) / n, 4) if n else 0.0, "f1": round(f1, 4),
            "sensitivity": round(rec, 4), "specificity": round(spec, 4),
            "balanced_accuracy": round((rec + spec) / 2, 4)}


def rules(rows: List[Dict[str, Any]]) -> Dict[str, Dict[str, float]]:
    y = [r["y"] for r in rows]
    F = [r["f"] for r in rows]
    return {
        "always_hallucinated": score(y, [1] * len(y)),
        "role_rule (hallucinated iff any role non-empty)":
            score(y, [int(f["any_nonempty_role"] > 0) for f in F]),
        "NON_rule (hallucinated iff no NON shown)":
            score(y, [int(f["has_negative_label"] == 0) for f in F]),
        "empty_rule (clean iff no relations shown)":
            score(y, [int(f["empty_relations"] == 0) for f in F]),
        "context_rule (hallucinated iff context non-empty)":
            score(y, [int(f["context_nonempty"] > 0) for f in F]),
    }


def classifiers(rows: List[Dict[str, Any]], feat_names: List[str], seed: int,
                target: str = "y") -> Dict[str, Any]:
    try:
        import numpy as np
        from sklearn.ensemble import HistGradientBoostingClassifier
        from sklearn.linear_model import LogisticRegression
        from sklearn.metrics import balanced_accuracy_score, f1_score, roc_auc_score
        from sklearn.model_selection import GroupKFold
        from sklearn.pipeline import make_pipeline
        from sklearn.preprocessing import StandardScaler
    except ImportError:
        return {"skipped": "scikit-learn not installed"}

    X = np.array([[r["f"][k] for k in feat_names] for r in rows], dtype=float)
    y = np.array([r[target] for r in rows])
    groups = np.array([r["group"] for r in rows])
    binary = target == "y"
    models = {
        "logistic_regression": lambda: make_pipeline(
            StandardScaler(), LogisticRegression(max_iter=2000, class_weight="balanced")),
        "gradient_boosting": lambda: HistGradientBoostingClassifier(
            random_state=seed, class_weight="balanced"),
    }
    out: Dict[str, Any] = {}
    gkf = GroupKFold(n_splits=5)
    for name, make in models.items():
        pred = np.empty_like(y)
        proba = np.zeros(len(y), dtype=float)
        for tr, te in gkf.split(X, y, groups):
            m = make()
            m.fit(X[tr], y[tr])
            pred[te] = m.predict(X[te])
            if binary:
                proba[te] = m.predict_proba(X[te])[:, 1]
        if binary:
            out[name] = {"roc_auc": round(float(roc_auc_score(y, proba)), 4),
                         "balanced_accuracy": round(float(balanced_accuracy_score(y, pred)), 4)}
        else:
            out[name] = {"macro_f1": round(float(f1_score(y, pred, average="macro")), 4),
                         "balanced_accuracy": round(float(balanced_accuracy_score(y, pred)), 4)}
    if not binary:
        counts = Counter(y.tolist())
        maj = counts.most_common(1)[0][0]
        out["majority_class_reference"] = {
            "macro_f1": round(float(f1_score(y, np.array([maj] * len(y)), average="macro")), 4)}
        rng = np.random.default_rng(seed)
        labs, p = zip(*[(k, v / len(y)) for k, v in counts.items()])
        strat = rng.choice(np.array(labs, dtype=object), size=len(y), p=p)
        out["stratified_chance_reference"] = {
            "macro_f1": round(float(f1_score(y, strat.astype(y.dtype), average="macro")), 4)}
    return out


def audit(instances: List[rhd.Instance], render_mode: str, seed: int) -> Dict[str, Any]:
    rows = []
    for inst in instances:
        payload = rendered_payload(inst, render_mode)
        rows.append({"y": int(inst.is_hallucinated), "f": features(inst, payload),
                     "group": inst.source_id, "dataset": inst.dataset,
                     "category": inst.category})
    ds_feats = [f"ds_{d}" for d in DATASETS]
    res: Dict[str, Any] = {
        "n_instances": len(rows),
        "positive_prior": round(sum(r["y"] for r in rows) / len(rows), 4),
        "feature_prevalence_by_class": {
            cls: {k: round(sum(r["f"][k] for r in rows if r["y"] == v) /
                           max(1, sum(1 for r in rows if r["y"] == v)), 4)
                  for k in STRUCTURE_FEATURES}
            for cls, v in [("clean", 0), ("hallucinated", 1)]},
        "rules_overall": rules(rows),
        "rules_by_dataset": {d: rules([r for r in rows if r["dataset"] == d])
                             for d in DATASETS if any(r["dataset"] == d for r in rows)},
        "binary_classifier_format_features": classifiers(rows, FORMAT_FEATURES, seed),
        "binary_classifier_structure_features":
            classifiers(rows, STRUCTURE_FEATURES + ds_feats, seed),
    }
    pos = [r for r in rows if r["y"] == 1]
    cats = sorted({r["category"] for r in pos})
    for r in pos:
        r["cat_idx"] = cats.index(r["category"])
    res["type_classifier_format_features"] = classifiers(pos, FORMAT_FEATURES, seed, "cat_idx")
    res["type_classifier_structure_features"] = classifiers(
        pos, STRUCTURE_FEATURES + ds_feats, seed, "cat_idx")
    res["type_feature_means_by_category"] = {
        c: {k: round(sum(r["f"][k] for r in pos if r["category"] == c) /
                     max(1, sum(1 for r in pos if r["category"] == c)), 4)
            for k in STRUCTURE_FEATURES}
        for c in cats}
    return res


def to_markdown(report: Dict[str, Any]) -> str:
    L = ["# HalluRE-Med detection-track leakage audit", ""]
    for mode, res in report["modes"].items():
        L += [f"## render_mode = `{mode}`", "",
              f"Instances: {res['n_instances']}, positive prior {res['positive_prior']}", "",
              "| Rule | Acc. | F1 | Bal. acc. |", "|---|---|---|---|"]
        for k, v in res["rules_overall"].items():
            L.append(f"| {k} | {v['accuracy']} | {v['f1']} | {v['balanced_accuracy']} |")
        L += ["", "| Binary classifier | Features | ROC-AUC | Bal. acc. |", "|---|---|---|---|"]
        for fs in ["format", "structure"]:
            c = res[f"binary_classifier_{fs}_features"]
            for m, v in c.items():
                if isinstance(v, dict):
                    L.append(f"| {m} | {fs} | {v.get('roc_auc')} | {v.get('balanced_accuracy')} |")
        L += ["", "| Type classifier | Features | Macro-F1 | Bal. acc. |", "|---|---|---|---|"]
        for fs in ["format", "structure"]:
            c = res[f"type_classifier_{fs}_features"]
            for m, v in c.items():
                if isinstance(v, dict):
                    L.append(f"| {m} | {fs} | {v.get('macro_f1')} | {v.get('balanced_accuracy', '')} |")
        L.append("")
    return "\n".join(L)


def main() -> int:
    p = argparse.ArgumentParser(description="HalluRE-Med detection leakage audit.")
    p.add_argument("--unified_jsonl", required=True)
    p.add_argument("--hallu_jsonl", required=True)
    p.add_argument("--out_dir", default="outputs/leakage_audit")
    p.add_argument("--render_modes", default="legacy,canonical")
    p.add_argument("--negative_ratio", type=float, default=1.0)
    p.add_argument("--seed", type=int, default=42)
    args = p.parse_args()

    hallu = list(rhd.load_jsonl(args.hallu_jsonl))
    unified = list(rhd.load_jsonl(args.unified_jsonl))
    instances = rhd.build_eval_set(hallu, unified, args.negative_ratio, args.seed)
    report = {"config": vars(args), "modes": {}}
    for mode in [m.strip() for m in args.render_modes.split(",") if m.strip()]:
        print(f"auditing render_mode={mode} on {len(instances)} instances ...", flush=True)
        report["modes"][mode] = audit(instances, mode, args.seed)

    os.makedirs(args.out_dir, exist_ok=True)
    with open(os.path.join(args.out_dir, "leakage_audit.json"), "w", encoding="utf-8") as f:
        json.dump(report, f, indent=2)
    md = to_markdown(report)
    with open(os.path.join(args.out_dir, "leakage_audit.md"), "w", encoding="utf-8") as f:
        f.write(md)
    print(md)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
