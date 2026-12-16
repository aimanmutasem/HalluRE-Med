#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Canonical, class-agnostic view of a HalluRE-Med record.

Why this module exists
----------------------
Reviewer 3 (R2, Major Comment 1) found that the public release let the
*format* of a record reveal its class:

  * clean rows in unified_RE_benchmark.jsonl carried empty argument roles,
    while every row in re_hallu_benchmark.jsonl carried filled roles
    (arg1/arg2, e1/e2, span, entity1/entity2);
  * clean DDI rows carried explicit NON (negative-candidate) relations,
    while hallucinated rows never did (generate_re_hallu.py drops them by
    default);

and both differences survived render_record() in run_hallu_detection.py.
On top of those two, the generator always appends the overgeneration
relation as the *last* relation, so relation order is a third cue.

Every script that shows relations to a model or a human (detection,
validation, generation) now goes through canonical_relations() below, so a
clean record and a hallucinated record that carry the same relations
render byte-identically. The rules are:

  1. Negative-candidate labels (DDI NON) are never shown. They are gold
     *annotation* used to select overgeneration targets and are kept in the
     data files, but they are not relation claims and the detection prompt
     itself lists only MECHANISM/EFFECT/ADVISE/INT as valid DDI labels.
  2. Roles are re-derived from the dataset convention and the argument's
     position, never copied from the stored record:
        CHEMPROT  arg1 = the CHEMICAL argument, arg2 = the GENE argument
        DDI       e1/e2 in mention order (the DDI-2013 corpus convention)
        BIORED    entity1/entity2 in entity-inventory order (non-directional)
        DCE       every argument is "span", in entity-inventory order (n-ary)
  3. Relations are sorted by (argument positions in the entity inventory,
     label), so list position carries no information about construction.

This module has no third-party dependencies.
"""

from __future__ import annotations

from typing import Any, Dict, List, Optional, Sequence, Tuple

NEGATIVE_LABELS = {"DDI": {"NON"}}

DATASET_ROLE_SEQUENCE = {
    "CHEMPROT": ("arg1", "arg2"),
    "DDI": ("e1", "e2"),
    "BIORED": ("entity1", "entity2"),
    # DCE is n-ary: every argument carries the same role.
}
NARY_ROLE = {"DCE": "span"}

CHEMPROT_CHEMICAL_TYPES = {"CHEMICAL"}
CHEMPROT_GENE_TYPES = {"GENE-Y", "GENE-N", "GENE"}


def dataset_of(record: Dict[str, Any]) -> str:
    return str(record.get("dataset") or "").upper()


def negative_labels(record: Dict[str, Any]) -> set:
    return NEGATIVE_LABELS.get(dataset_of(record), set())


def entity_order(record: Dict[str, Any]) -> Dict[str, int]:
    """entity_id -> position in the record's entity inventory. Both classes
    copy the inventory verbatim from the same source row, so this order is
    identical for a clean row and every variant built from it."""
    order: Dict[str, int] = {}
    for i, e in enumerate(record.get("entities") or []):
        eid = str(e.get("entity_id", ""))
        if eid and eid not in order:
            order[eid] = i
    base = len(order)
    for j, m in enumerate(record.get("mentions") or []):
        mid = str(m.get("mention_id", ""))
        if mid and mid not in order:
            order[mid] = base + j
    return order


def entity_types(record: Dict[str, Any]) -> Dict[str, str]:
    out: Dict[str, str] = {}
    for e in record.get("entities") or []:
        out.setdefault(str(e.get("entity_id", "")), str(e.get("type", "")))
    for m in record.get("mentions") or []:
        out.setdefault(str(m.get("mention_id", "")), str(m.get("type", "")))
    return out


def _pos(eid: str, order: Dict[str, int]) -> Tuple[int, str]:
    # unknown ids sort after known ones, then by id, deterministically
    return (order.get(eid, 10 ** 9), eid)


def canonical_arguments(rel: Dict[str, Any], record: Dict[str, Any],
                        order: Optional[Dict[str, int]] = None,
                        types: Optional[Dict[str, str]] = None) -> List[Dict[str, str]]:
    """Arguments of one relation, re-ordered and re-roled by convention."""
    ds = dataset_of(record)
    order = order if order is not None else entity_order(record)
    types = types if types is not None else entity_types(record)
    ids = [str(a.get("entity_id", "")) for a in (rel.get("arguments") or [])
           if isinstance(a, dict)]

    if ds == "CHEMPROT" and len(ids) == 2:
        t0, t1 = types.get(ids[0], ""), types.get(ids[1], "")
        if t0 not in CHEMPROT_CHEMICAL_TYPES and t1 in CHEMPROT_CHEMICAL_TYPES:
            ids = [ids[1], ids[0]]
        elif not ((t0 in CHEMPROT_CHEMICAL_TYPES) ^ (t1 in CHEMPROT_CHEMICAL_TYPES)):
            ids = sorted(ids, key=lambda x: _pos(x, order))   # ambiguous: fall back
    else:
        ids = sorted(ids, key=lambda x: _pos(x, order))

    if ds in NARY_ROLE:
        roles = [NARY_ROLE[ds]] * len(ids)
    else:
        seq = DATASET_ROLE_SEQUENCE.get(ds, ("arg1", "arg2"))
        roles = [seq[i] if i < len(seq) else f"arg{i + 1}" for i in range(len(ids))]
    return [{"role": r, "entity_id": e} for r, e in zip(roles, ids)]


def canonical_relations(record: Dict[str, Any],
                        relations: Optional[Sequence[Dict[str, Any]]] = None,
                        drop_negative: bool = True) -> List[Dict[str, Any]]:
    """Class-agnostic relation list: {label, arguments[{role, entity_id}]},
    NON removed, roles by convention, deterministic order, exact duplicates
    collapsed."""
    rels = record.get("relations") if relations is None else relations
    neg = negative_labels(record) if drop_negative else set()
    order, types = entity_order(record), entity_types(record)
    out: List[Dict[str, Any]] = []
    seen = set()
    for r in rels or []:
        if not isinstance(r, dict):
            continue
        label = str(r.get("label", ""))
        if label in neg:
            continue
        args = canonical_arguments(r, record, order, types)
        key = (label, tuple(a["entity_id"] for a in args))
        if key in seen:
            continue
        seen.add(key)
        out.append({"label": label, "arguments": args})
    out.sort(key=lambda r: (tuple(_pos(a["entity_id"], order) for a in r["arguments"]),
                            r["label"]))
    return out


def relation_key(rel: Dict[str, Any]) -> Tuple:
    """Hashable identity of a canonical relation's arguments (roles included,
    which is safe because roles are now a function of position)."""
    return tuple((a["role"], a["entity_id"]) for a in rel["arguments"])


def fill_missing_roles(record: Dict[str, Any]) -> int:
    """In-place: give every stored argument with an empty role its
    conventional role. Labels, NON relations, argument order and every
    other field are left untouched. Returns the number of roles filled.
    Used to repair unified_RE_benchmark.jsonl and to make the generator and
    validator robust to it."""
    filled = 0
    order, types = entity_order(record), entity_types(record)
    for r in record.get("relations") or []:
        args = r.get("arguments") or []
        if not args or all(a.get("role") for a in args if isinstance(a, dict)):
            continue
        canon = {a["entity_id"]: a["role"]
                 for a in canonical_arguments(r, record, order, types)}
        for a in args:
            if isinstance(a, dict) and not a.get("role"):
                role = canon.get(str(a.get("entity_id", "")))
                if role:
                    a["role"] = role
                    filled += 1
    return filled


def is_canonical_order(record: Dict[str, Any]) -> bool:
    """True when the stored relation list (NON excluded) is already in
    canonical order (used by normalize_release.py to report format statistics)."""
    neg = negative_labels(record)
    stored = [r for r in (record.get("relations") or []) if r.get("label") not in neg]
    order, types = entity_order(record), entity_types(record)
    keys = [(tuple(_pos(a["entity_id"], order)
                   for a in canonical_arguments(r, record, order, types)),
             str(r.get("label", ""))) for r in stored]
    return keys == sorted(keys)


# ---------------------------------------------------------------------
def self_test() -> int:
    fails = 0

    def check(name, cond):
        nonlocal fails
        print(("PASS " if cond else "FAIL ") + name)
        fails += 0 if cond else 1

    ents = [{"entity_id": "e0", "type": "DRUG", "text": "A"},
            {"entity_id": "e1", "type": "DRUG", "text": "B"},
            {"entity_id": "e2", "type": "DRUG", "text": "C"}]
    clean = {"dataset": "DDI", "entities": ents, "relations": [
        {"label": "NON", "arguments": [{"role": "", "entity_id": "e1"},
                                       {"role": "", "entity_id": "e2"}]},
        {"label": "EFFECT", "arguments": [{"role": "", "entity_id": "e0"},
                                          {"role": "", "entity_id": "e1"}]}]}
    hallu = {"dataset": "DDI", "entities": ents, "relations": [
        {"relation_id": "H0", "label": "EFFECT", "polarity": "positive",
         "arguments": [{"role": "e1", "entity_id": "e0"}, {"role": "e2", "entity_id": "e1"}]}]}
    check("DDI: clean (empty roles + NON) == hallucinated (roles, no NON)",
          canonical_relations(clean) == canonical_relations(hallu))

    og = {"dataset": "DDI", "entities": ents, "relations": [
        {"label": "EFFECT", "arguments": [{"role": "e1", "entity_id": "e1"},
                                          {"role": "e2", "entity_id": "e2"}]},
        {"label": "ADVISE", "arguments": [{"role": "e1", "entity_id": "e0"},
                                          {"role": "e2", "entity_id": "e1"}]}]}
    check("appended relation is not left in last position",
          canonical_relations(og)[0]["label"] == "ADVISE")

    cp_ents = [{"entity_id": "T1", "type": "GENE-Y"}, {"entity_id": "T2", "type": "CHEMICAL"}]
    cp = {"dataset": "CHEMPROT", "entities": cp_ents, "relations": [
        {"label": "CPR:4", "arguments": [{"role": "", "entity_id": "T1"},
                                         {"role": "", "entity_id": "T2"}]}]}
    a = canonical_relations(cp)[0]["arguments"]
    check("CHEMPROT: arg1 is the chemical", a[0] == {"role": "arg1", "entity_id": "T2"})

    dce = {"dataset": "DCE", "entities": ents, "relations": [
        {"label": "POS", "arguments": [{"role": "", "entity_id": "e2"},
                                       {"role": "", "entity_id": "e0"}]}]}
    a = canonical_relations(dce)[0]["arguments"]
    check("DCE: n-ary span roles in inventory order",
          a == [{"role": "span", "entity_id": "e0"}, {"role": "span", "entity_id": "e2"}])

    import copy
    c2 = copy.deepcopy(clean)
    n = fill_missing_roles(c2)
    check("fill_missing_roles fills all 4 empty roles and keeps NON",
          n == 4 and any(r["label"] == "NON" for r in c2["relations"]))
    check("is_canonical_order flags the appended-last order", not is_canonical_order(og))
    print(f"{6 - fails}/6 checks passed.")
    return 1 if fails else 0


if __name__ == "__main__":
    raise SystemExit(self_test())
