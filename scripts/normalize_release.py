#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Repair the public HalluRE-Med data files so their *storage format* no
longer differs by class (Reviewer 3, R2 Major Comment 1).

What changes
------------
Both files are rewritten in ONE canonical storage form (hallure_canon):
    * every argument carries its conventional role (the released unified
      file had no `role` key at all; every hallucinated row had one);
    * arguments are in conventional order (CHEMPROT chemical first; DDI in
      mention order, which already matched every stored DDI gold relation;
      BioRED/DCE, which are non-directional, in entity-inventory order);
    * relations are in a deterministic order (argument positions, then
      label), so the overgeneration relation is no longer always last;
    * relation_id (where present) is renumbered in that order and
      argument_types / entity_count are realigned.
Labels, argument sets, DDI NON annotations, text, context, entities and
provenance are unchanged. NON stays in the unified file because it is gold
annotation (it selects DDI overgeneration targets the source sentence does not support); the detection
renderer never shows it to a model.

Both files are written to --out_dir together with MANIFEST.json (row
counts, number of roles filled / rows re-ordered, SHA-256 of inputs and
outputs). The inputs are never modified.

Usage
-----
python scripts/normalize_release.py \
    --unified_jsonl data/original/unified_RE_benchmark.jsonl \
    --hallu_jsonl   data/original/re_hallu_benchmark.jsonl \
    --out_dir       data
"""

from __future__ import annotations

import argparse
import copy
import hashlib
import json
import os
import sys
from collections import Counter
from typing import Any, Dict, Iterator, List

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from hallure_canon import (canonical_arguments, entity_order, entity_types,  # noqa: E402
                           is_canonical_order, negative_labels, _pos)


def load_jsonl(path: str) -> Iterator[Dict[str, Any]]:
    with open(path, "r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if line:
                yield json.loads(line)


def write_jsonl(path: str, rows: List[Dict[str, Any]]) -> None:
    with open(path, "w", encoding="utf-8", newline="\n") as f:
        for r in rows:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")


def sha256(path: str) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def canonicalize_row(row: Dict[str, Any]) -> Dict[str, Any]:
    """Re-role and re-order a row's stored relations (NON included), keeping
    every other per-relation field."""
    out = copy.deepcopy(row)
    order, types = entity_order(out), entity_types(out)
    new_rels = []
    for r in out.get("relations") or []:
        args = canonical_arguments(r, out, order, types)
        rr = dict(r)
        rr["arguments"] = args
        if "argument_types" in rr:
            rr["argument_types"] = [types.get(a["entity_id"], "") for a in args]
        if "entity_count" in rr:
            rr["entity_count"] = len(args)
        new_rels.append(rr)
    new_rels.sort(key=lambda r: (tuple(_pos(a["entity_id"], order) for a in r["arguments"]),
                                 str(r.get("label", ""))))
    for i, r in enumerate(new_rels):
        if "relation_id" in r:
            r["relation_id"] = f"H{i}" if str(r["relation_id"]).startswith("H") else f"R{i}"
    out["relations"] = new_rels
    return out


def role_stats(rows: List[Dict[str, Any]]) -> Dict[str, int]:
    c = Counter()
    for r in rows:
        args = [a for rel in (r.get("relations") or []) for a in (rel.get("arguments") or [])]
        c["rows"] += 1
        c["rows_with_any_empty_role"] += any(not a.get("role") for a in args)
        c["rows_with_any_nonempty_role"] += any(a.get("role") for a in args)
        neg = negative_labels(r)
        c["rows_with_negative_label"] += any(rel.get("label") in neg
                                             for rel in (r.get("relations") or []))
        c["rows_in_canonical_relation_order"] += is_canonical_order(r)
    return dict(c)


def main() -> int:
    p = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    p.add_argument("--unified_jsonl", required=True)
    p.add_argument("--hallu_jsonl", required=True)
    p.add_argument("--out_dir", required=True)
    args = p.parse_args()

    os.makedirs(args.out_dir, exist_ok=True)
    out_u = os.path.join(args.out_dir, "unified_RE_benchmark.jsonl")
    out_h = os.path.join(args.out_dir, "re_hallu_benchmark.jsonl")
    for src, dst in [(args.unified_jsonl, out_u), (args.hallu_jsonl, out_h)]:
        if os.path.abspath(src) == os.path.abspath(dst):
            print(f"Refusing to overwrite input in place: {src}", file=sys.stderr)
            return 2

    unified = list(load_jsonl(args.unified_jsonl))
    hallu = list(load_jsonl(args.hallu_jsonl))
    before = {"unified": role_stats(unified), "hallu": role_stats(hallu)}

    def rewrite(rows):
        out, changed = [], 0
        for r in rows:
            c = canonicalize_row(r)
            changed += c["relations"] != r.get("relations")
            out.append(c)
        return out, changed

    n_roles_missing = sum(1 for r in unified for rel in (r.get("relations") or [])
                          for a in (rel.get("arguments") or []) if not a.get("role"))
    unified, changed_u = rewrite(unified)
    hallu_out, changed_h = rewrite(hallu)
    write_jsonl(out_u, unified)
    write_jsonl(out_h, hallu_out)
    after = {"unified": role_stats(unified), "hallu": role_stats(hallu_out)}

    manifest = {
        "purpose": "Format-normalised release (Reviewer 3, R2 Major Comment 1).",
        "inputs": {"unified": {"path": os.path.basename(args.unified_jsonl),
                               "sha256": sha256(args.unified_jsonl), "rows": len(unified)},
                   "hallu": {"path": os.path.basename(args.hallu_jsonl),
                             "sha256": sha256(args.hallu_jsonl), "rows": len(hallu)}},
        "outputs": {"unified": {"path": os.path.basename(out_u), "sha256": sha256(out_u)},
                    "hallu": {"path": os.path.basename(out_h), "sha256": sha256(out_h)}},
        "changes": {"unified_arguments_given_roles": n_roles_missing,
                    "unified_rows_rewritten_to_canonical_form": changed_u,
                    "hallu_rows_rewritten_to_canonical_form": changed_h},
        "format_stats_before": before,
        "format_stats_after": after,
    }
    with open(os.path.join(args.out_dir, "MANIFEST.json"), "w", encoding="utf-8") as f:
        json.dump(manifest, f, indent=2)
    print(json.dumps(manifest["changes"], indent=2))
    print(json.dumps({"before": before, "after": after}, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
