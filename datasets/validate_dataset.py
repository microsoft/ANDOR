# Copyright (c) Microsoft Corporation.
# Licensed under the MIT license.
"""Validate a generated ANDOR composition-mode directory.

Checks invariants against the *written* files (not in-memory state), by
recomputing relevance from stored document attributes.

Usage:
    python validate_dataset.py <mode_dir> [<mode_dir> ...]
"""

from __future__ import annotations

import json
import os
import sys
from collections import defaultdict
from typing import Dict, List, Tuple

import numpy as np

import facet_core as fc
from categories import CATEGORY_ORDER


def _load_documents(path: str):
    ids: List[str] = []
    rows: List[np.ndarray] = []
    with open(path) as f:
        for line in f:
            rec = json.loads(line)
            ids.append(rec["id"])
            rows.append(fc.attributes_to_row(rec["attributes"]))
    if len(ids) != len(set(ids)):
        raise ValueError(f"duplicate document IDs in {path}")
    matrix = np.stack(rows).astype(np.int32)
    return ids, matrix


def _load_qrels(path: str) -> Dict[str, Dict[str, int]]:
    qrels: Dict[str, Dict[str, int]] = defaultdict(dict)
    with open(path) as f:
        for line in f:
            parts = line.rstrip("\n").split("\t")
            if len(parts) == 3:
                qid, did, grade = parts
            elif len(parts) == 4:  # TREC: qid 0 did grade
                qid, _, did, grade = parts
            else:
                raise ValueError(f"bad qrels line: {line!r}")
            if int(grade) not in (1, 2):
                raise ValueError(f"bad relevance grade in {line!r}")
            if did in qrels[qid]:
                raise ValueError(f"duplicate qrel row for {qid}/{did} in {path}")
            qrels[qid][did] = int(grade)
    return qrels


def _load_queries(path: str) -> List[dict]:
    out = []
    with open(path) as f:
        for line in f:
            out.append(json.loads(line))
    ids = [rec["id"] for rec in out]
    if len(ids) != len(set(ids)):
        raise ValueError(f"duplicate query IDs in {path}")
    return out


def validate_mode(mode_dir: str) -> Tuple[bool, List[str]]:
    errors: List[str] = []
    notes: List[str] = []

    ids, matrix = _load_documents(
        os.path.join(mode_dir, "corpus", "documents.jsonl")
    )
    n_docs = len(ids)
    notes.append(f"documents: {n_docs}")

    manifest = json.load(open(os.path.join(mode_dir, "manifest.json")))
    mode = manifest["mode"]

    # logical name -> (queries path, qrels path) under the subfolder layout
    querysets = {
        "test": ("test/queries.jsonl", "test/qrels.tsv"),
        "dense_train": ("dense/queries_train.jsonl", "dense/qrels_train.tsv"),
        "dense_dev": ("dense/queries_dev.jsonl", "dense/qrels_dev.tsv"),
        "sparse_train": ("sparse/queries_train.jsonl", "sparse/qrels_train.tsv"),
        "sparse_dev": ("sparse/queries_dev.jsonl", "sparse/qrels_dev.tsv"),
        "mixed_train": ("mixed/queries_train.jsonl", "mixed/qrels_train.tsv"),
        "mixed_dev": ("mixed/queries_dev.jsonl", "mixed/qrels_dev.tsv"),
    }

    # per-category value usage for composition disjointness (mode2)
    test_values: Dict[str, set] = defaultdict(set)
    train_values: Dict[str, set] = defaultdict(set)

    suite_maxpos: Dict[str, int] = {}
    suite_counts: Dict[str, int] = {}

    for name, (qrel_q, qrel_r) in querysets.items():
        qpath = os.path.join(mode_dir, qrel_q)
        rpath = os.path.join(mode_dir, qrel_r)
        if not os.path.exists(qpath):
            errors.append(f"missing {qpath}")
            continue
        queries = _load_queries(qpath)
        qrels = _load_qrels(rpath)
        suite_counts[name] = len(queries)
        query_ids = {rec["id"] for rec in queries}
        extra_qrels = set(qrels) - query_ids
        if extra_qrels:
            errors.append(f"[{name}] qrels contain {len(extra_qrels)} unknown query IDs")

        pos_counts = []
        for rec in queries:
            qid = rec["id"]
            cons = rec["constraints"]
            fq = fc.FacetQuery(query_id=qid, constraints=cons)
            recomputed = set(ids[i] for i in fc.relevant_ids(matrix, fq).tolist())
            stored = set(qrels.get(qid, {}).keys())
            # INV-1: qrels must equal recomputed relevance
            if recomputed != stored:
                errors.append(
                    f"[{name}] {qid}: qrels != recomputed "
                    f"(recomputed {len(recomputed)}, stored {len(stored)}, "
                    f"sym-diff {len(recomputed ^ stored)})"
                )
            # positive_ids field consistency
            if set(rec.get("positive_ids", [])) != recomputed:
                errors.append(f"[{name}] {qid}: positive_ids != recomputed")
            if rec.get("num_positives") != len(recomputed):
                errors.append(f"[{name}] {qid}: num_positives != recomputed")
            pos_counts.append(len(recomputed))

            # collect value usage
            for c, vals in cons.items():
                if name == "test":
                    test_values[c].update(vals)
                elif name.startswith("dense") or name.startswith("sparse"):
                    train_values[c].update(vals)

        if pos_counts:
            suite_maxpos[name] = max(pos_counts)
            notes.append(
                f"{name}: n={len(queries)}, positives "
                f"min={min(pos_counts)} max={max(pos_counts)} "
                f"mean={np.mean(pos_counts):.1f}"
            )

        # suite-specific checks
        if name == "test":
            if any(p != 2 for p in pos_counts):
                errors.append("[test] not all queries have exactly 2 positives")
            # distinct core pairs
            pairs = set()
            for rec in queries:
                cp = tuple(rec["meta"].get("core_pair", []))
                if cp in pairs:
                    errors.append(f"[test] duplicate core pair {cp}")
                pairs.add(cp)
        if name == "sparse_train" or name == "sparse_dev":
            if any(p != 2 for p in pos_counts):
                errors.append(f"[{name}] not all queries have exactly 2 positives")
        if name == "dense_train":
            band = manifest["suites"]["ANDOR-DenseTrain"]["positive_band"]
            oob = [p for p in pos_counts if not (band[0] <= p <= band[1])]
            if oob:
                errors.append(
                    f"[dense_train] {len(oob)} queries out of band {band}: "
                    f"e.g. {oob[:5]}"
                )

    # composition disjointness (mode2 only)
    if not mode.startswith("mode1"):
        overlap_cats = []
        for c in CATEGORY_ORDER:
            inter = test_values[c] & train_values[c]
            if inter:
                overlap_cats.append((c, sorted(inter)[:3]))
        if overlap_cats:
            errors.append(
                f"[composition] mode2 test/train value overlap in "
                f"{len(overlap_cats)} categories: e.g. {overlap_cats[:3]}"
            )
        else:
            notes.append("composition: mode2 test/train values fully disjoint")
    else:
        shared = sum(1 for c in CATEGORY_ORDER if test_values[c] & train_values[c])
        notes.append(f"composition: mode1 shares vocabulary "
                     f"({shared} categories overlap, expected)")

    # sign-rank label sanity
    if "test" in suite_maxpos:
        expect = 2 * suite_maxpos["test"] + 1
        got = manifest["suites"]["ANDOR-Core"]["sign_rank_upper_bound"]
        if expect != got:
            errors.append(f"[sign-rank] test label {got} != 2k+1={expect}")
        else:
            notes.append(f"sign-rank: ANDOR-Core 2k+1 = {got} (k=2)")

    # production invariants (enforced only for full-size 50k runs)
    if n_docs == 50000:
        required = {
            "test": 1000,
            "dense_train": 800,
            "sparse_train": 800,
            "mixed_train": 800,
        }
        bad = [
            f"{k}={suite_counts.get(k)} (need {v})"
            for k, v in required.items()
            if suite_counts.get(k) != v
        ]
        if bad:
            errors.append(f"[invariant] required counts violated: {', '.join(bad)}")
        else:
            notes.append(
                "invariant: 50000 docs, 1000 test, 800 train per regime "
                "(dense/sparse/mixed) -- OK"
            )

    ok = not errors
    print(f"\n=== {mode_dir} ({mode}) : {'PASS' if ok else 'FAIL'} ===")
    for n in notes:
        print("  -", n)
    for e in errors:
        print("  !!", e)
    return ok, errors


def main():
    dirs = sys.argv[1:]
    if not dirs:
        print("usage: validate_dataset.py <mode_dir> [...]")
        sys.exit(2)
    all_ok = True
    for d in dirs:
        ok, _ = validate_mode(d)
        all_ok = all_ok and ok
    print("\n" + ("ALL PASS" if all_ok else "VALIDATION FAILED"))
    sys.exit(0 if all_ok else 1)


if __name__ == "__main__":
    main()
