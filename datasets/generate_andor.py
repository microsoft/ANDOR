# Copyright (c) Microsoft Corporation.
# Licensed under the MIT license.
"""ANDOR generator (Variant A / Variant B).

Design:

  * Queries: g in [5,10] (weighted to 8-9). Each queried category accepts a
    WIDE OR-set A_c whose size is drawn from a per-g "ladder" (min 2, max 12).
  * Relevance INV-1 (unchanged): rel(Q,D)=1 iff for every queried category c,
    (D_c & A_c) != 0  -- AND across categories, OR within.
  * EXACT k=2: for every query we PLANT exactly 2 positive documents (each holds
    >=1 accepted value in every queried category) and then GLOBALLY verify that
    no other document (positive of another query / hard negative / distractor)
    satisfies all queried categories of ANY query. Row-sparse k=2 test matrix.
  * Hard negatives (heavy): for every TEST query we manufacture g-1 / g-2 / g-3
    near-misses. A level-j hard-neg satisfies g-j queried categories and MISSES
    j of them by placing ONLY wrong same-category values (all outside A_c); with
    OR width <= 12 there are always >= 8 wrong values, so wrong-value misses are
    always constructible (no empty-miss length cue). Padded with filler cats to
    a core-like category count.
  * Two DOC variants:
      A : every category holds exactly 1 value.
      B : every category holds 2..10 values (skewed small).
    Positives, hard negatives and distractors share the SAME category-count and
    (variant B) per-category value-count distributions, so role is not leaked by
    length / value-count.

Outputs the standard layout consumed by the eval/training pipeline:
    <out>/corpus/documents.jsonl
    <out>/test/{queries.jsonl,qrels.tsv,hard_negatives.tsv}
    <out>/train/{queries_train.jsonl,qrels_train.tsv,queries_dev.jsonl,qrels_dev.tsv}
    <out>/manifest.json

Optional ``--*-categories MIN MAX AVG`` and
``--*-attributes MIN MAX AVG`` arguments override the document or split-specific
count presets. AVG is the expected mean of the bounded integer sampler.
``--train-positives K [MAX]`` and ``--test-positives K [MAX]`` select an exact
positive count or inclusive range; dev uses the test setting.
"""

from __future__ import annotations

import argparse
import json
import os
import time
from functools import lru_cache
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import numpy as np

import facet_core as fc
from categories import CATEGORY_ORDER, NUM_CATEGORIES, NUM_VALUES_PER_CATEGORY

NUM_VALUES = NUM_VALUES_PER_CATEGORY

# g -> probability
G_PROBS = {5: 0.05, 6: 0.10, 7: 0.20, 8: 0.25, 9: 0.25, 10: 0.15}

# g -> per-category accept-size ladder (shuffled across the g categories), max 12
LADDER: Dict[int, Tuple[int, ...]] = {
    5:  (2, 3, 4, 5, 6),
    6:  (2, 3, 4, 5, 6, 8),
    7:  (2, 3, 4, 5, 6, 8, 10),
    8:  (2, 3, 4, 5, 6, 8, 10, 12),
    9:  (2, 3, 4, 5, 6, 7, 8, 10, 12),
    10: (2, 3, 4, 5, 6, 7, 8, 9, 10, 12),
}

# hard-neg schedule (g-1, g-2, g-3) counts, by variant and small/large g
HN_SCHED = {
    "A": {"small": (30, 8, 4), "large": (32, 8, 4)},
    "B": {"small": (24, 8, 4), "large": (28, 8, 4)},
}
HN_G_THRESHOLD = 8

# variant-B per-category value-count distribution (2..10, skewed small)
B_VALCOUNTS = np.array([2, 3, 4, 5, 6, 7, 8, 9, 10])
B_VALPROBS = np.array([.55, .25, .12, .05, .015, .0075, .004, .002, .0015])
B_VALPROBS = B_VALPROBS / B_VALPROBS.sum()

DOC_MIN_CATS = 15
DOC_MAX_CATS = 20
CountSpec = Tuple[int, int, float]


@lru_cache(maxsize=None)
def _count_distribution(spec: CountSpec) -> Tuple[np.ndarray, np.ndarray]:
    """Maximum-entropy integer distribution on [min, max] with the given mean."""
    lo, hi, mean = spec
    values = np.arange(lo, hi + 1, dtype=np.int64)
    if mean in (lo, hi):
        probs = np.zeros(values.size)
        probs[0 if mean == lo else -1] = 1
        return values, probs

    left, right = -100.0, 100.0
    for _ in range(80):
        slope = (left + right) / 2
        logits = slope * values
        weights = np.exp(logits - logits.max())
        probs = weights / weights.sum()
        if float(probs @ values) < mean:
            left = slope
        else:
            right = slope
    return values, probs


def sample_count(rng: np.random.Generator, spec: CountSpec) -> int:
    values, probs = _count_distribution(spec)
    return int(rng.choice(values, p=probs))


def sample_g(split: str, rng: np.random.Generator, cfg) -> int:
    spec = cfg[f"{split}_categories"]
    if spec is not None:
        return sample_count(rng, spec)
    gs = np.array(list(G_PROBS.keys()))
    ps = np.array(list(G_PROBS.values()))
    return int(rng.choice(gs, p=ps / ps.sum()))


def accept_sizes(g: int, split: str, rng: np.random.Generator, cfg) -> np.ndarray:
    spec = cfg[f"{split}_attributes"]
    if spec is not None:
        return np.array([sample_count(rng, spec) for _ in range(g)])
    if g not in LADDER:
        spec = (2, 12, 6.0)
        return np.array([sample_count(rng, spec) for _ in range(g)])
    sizes = np.array(LADDER[g], dtype=np.int64)
    rng.shuffle(sizes)
    return sizes


def n_cats_for_doc(rng: np.random.Generator, cfg) -> int:
    if cfg["doc_categories"] is not None:
        return sample_count(rng, cfg["doc_categories"])
    return int(rng.integers(DOC_MIN_CATS, DOC_MAX_CATS + 1))


def val_count_for_cat(variant: str, rng: np.random.Generator, cfg) -> int:
    if cfg["doc_attributes"] is not None:
        return sample_count(rng, cfg["doc_attributes"])
    if variant == "A":
        return 1
    return int(rng.choice(B_VALCOUNTS, p=B_VALPROBS))


# --------------------------------------------------------------------------- #
# query construction
# --------------------------------------------------------------------------- #

class AndorQuery:
    __slots__ = ("qid", "split", "suite", "cats", "accept", "g", "shopper_name")

    def __init__(self, qid, split, suite, cats, accept, shopper_name):
        self.qid = qid
        self.split = split
        self.suite = suite
        self.cats = cats                 # np.int64 array of category indices
        self.accept = accept             # dict: cat_idx -> int bitmask of accepted values
        self.g = int(cats.size)
        self.shopper_name = shopper_name

    def constraints(self) -> Dict[str, List[str]]:
        cons: Dict[str, List[str]] = {}
        for c in self.cats.tolist():
            cons[CATEGORY_ORDER[c]] = fc.mask_to_values(CATEGORY_ORDER[c], self.accept[c])
        return cons

    def facet_query(self) -> fc.FacetQuery:
        return fc.FacetQuery(query_id=self.qid, constraints=self.constraints(),
                             suite=self.suite, split=self.split,
                             meta={"shopper_name": self.shopper_name})


def build_query(qid, split, suite, rng, cfg, g=None, sizes=None) -> AndorQuery:
    g = sample_g(split, rng, cfg) if g is None else g
    cats = rng.choice(NUM_CATEGORIES, size=g, replace=False)
    sizes = accept_sizes(g, split, rng, cfg) if sizes is None else sizes
    accept: Dict[int, int] = {}
    for c, sz in zip(cats.tolist(), sizes.tolist()):
        vals = rng.choice(NUM_VALUES, size=int(sz), replace=False)
        accept[int(c)] = fc.value_indices_to_mask(vals)
    local_index = int(qid.rsplit("_", 1)[1])
    split_offset = {
        "test": 0,
        "train": cfg["n_test"],
        "dev": cfg["n_test"] + cfg["n_train"],
    }[split]
    return AndorQuery(
        qid, split, suite, cats, accept, cfg["shopper_names"][split_offset + local_index]
    )


def query_signature(query: AndorQuery) -> Tuple[Tuple[int, int], ...]:
    return tuple(sorted((int(c), int(query.accept[c])) for c in query.cats))


def sample_queries_in_positive_range(
    split: str,
    suite: str,
    n_queries: int,
    positive_range: Tuple[int, int],
    doc_masks: np.ndarray,
    used_signatures: set,
    rng: np.random.Generator,
    cfg,
) -> Tuple[List[AndorQuery], Dict[str, np.ndarray]]:
    """Sample honest queries over a fixed corpus without changing their shapes."""
    queries: List[AndorQuery] = []
    positives: Dict[str, np.ndarray] = {}
    lo, hi = positive_range

    for index in range(n_queries):
        qid = f"{split}_{index}"
        g = sample_g(split, rng, cfg)
        sizes = accept_sizes(g, split, rng, cfg)
        observed = []
        for _ in range(2000):
            query = build_query(qid, split, suite, rng, cfg, g=g, sizes=sizes)
            signature = query_signature(query)
            if signature in used_signatures:
                continue
            ids = fc.relevant_ids(doc_masks, query.facet_query())
            observed.append(int(ids.size))
            if lo <= ids.size <= hi:
                used_signatures.add(signature)
                queries.append(query)
                positives[qid] = ids
                break
        else:
            seen = (
                f"{min(observed)}..{max(observed)}"
                if observed
                else "no unique candidates"
            )
            raise RuntimeError(
                f"{qid}: could not find {lo}..{hi} positives for fixed shape "
                f"g={g}, attributes/category={sizes.tolist()}; observed {seen}. "
                "Adjust sparsity or richness controls."
            )
    return queries, positives


# --------------------------------------------------------------------------- #
# document row builders
# --------------------------------------------------------------------------- #

def _fill_filler(
    row: np.ndarray, forbid: set, variant: str, rng, n_target: int, cfg
):
    """Add filler categories (outside `forbid`) until row has n_target cats."""
    present = int(np.count_nonzero(row))
    cand = [c for c in range(NUM_CATEGORIES) if c not in forbid and row[c] == 0]
    rng.shuffle(cand)
    for c in cand:
        if present >= n_target:
            break
        k = val_count_for_cat(variant, rng, cfg)
        vals = rng.choice(NUM_VALUES, size=min(k, NUM_VALUES), replace=False)
        row[c] = fc.value_indices_to_mask(vals)
        present += 1


def _mask_with_witness(witness: int, variant: str, rng, cfg) -> int:
    if variant == "A":
        if cfg["doc_attributes"] is None:
            return 1 << witness
    k = val_count_for_cat(variant, rng, cfg)
    pool = [v for v in range(NUM_VALUES) if v != witness]
    rng.shuffle(pool)
    return fc.value_indices_to_mask([witness, *pool[:k - 1]])


def build_positive(q: AndorQuery, variant: str, rng, cfg) -> np.ndarray:
    """One positive: >=1 accepted value in every queried category + filler.

    The witness (the accepted value that satisfies each queried category) is
    sampled UNIFORMLY at random from the accept-set, so positives do not always
    reuse the two lowest-index accepted values (avoids a first/second-option
    artifact). Global dedup + the exact-k=2 verifier keep the two positives
    distinct and non-colliding.
    """
    row = np.zeros(NUM_CATEGORIES, dtype=np.int64)
    for c in q.cats.tolist():
        acc = fc.mask_to_value_indices(q.accept[c])
        witness = int(rng.choice(acc))
        row[c] = _mask_with_witness(witness, variant, rng, cfg)
    n_target = n_cats_for_doc(rng, cfg)
    _fill_filler(row, set(q.cats.tolist()), variant, rng, n_target, cfg)
    return row


def build_hardneg(q: AndorQuery, level: int, variant: str, rng,
                  miss_order: List[int], cfg) -> Optional[np.ndarray]:
    """Level-j near-miss of q: miss `level` queried cats (all wrong values),
    satisfy the rest (>=1 accepted value), pad with filler."""
    if not (1 <= level <= q.g - 2):
        return None
    cats = q.cats.tolist()
    miss = set(miss_order[:level])
    row = np.zeros(NUM_CATEGORIES, dtype=np.int64)
    for c in cats:
        acc_mask = q.accept[c]
        if c in miss:
            wrong = [v for v in range(NUM_VALUES) if not (acc_mask >> v) & 1]
            if not wrong:
                return None
            k = val_count_for_cat(variant, rng, cfg)
            chosen = rng.choice(wrong, size=min(k, len(wrong)), replace=False)
            row[c] = fc.value_indices_to_mask(chosen)
        else:
            acc = fc.mask_to_value_indices(acc_mask)
            witness = int(rng.choice(acc))
            row[c] = _mask_with_witness(witness, variant, rng, cfg)
    n_target = n_cats_for_doc(rng, cfg)
    _fill_filler(row, set(cats), variant, rng, n_target, cfg)
    return row


def build_distractor(variant: str, rng, cfg) -> np.ndarray:
    row = np.zeros(NUM_CATEGORIES, dtype=np.int64)
    n = n_cats_for_doc(rng, cfg)
    cats = rng.choice(NUM_CATEGORIES, size=n, replace=False)
    for c in cats.tolist():
        k = val_count_for_cat(variant, rng, cfg)
        vals = rng.choice(NUM_VALUES, size=min(k, NUM_VALUES), replace=False)
        row[c] = fc.value_indices_to_mask(vals)
    return row


# --------------------------------------------------------------------------- #
# global k=2 collision machinery
# --------------------------------------------------------------------------- #

class Verifier:
    """Holds QCatMask/Qg for ALL queries; O(Q*20) satisfaction check per doc."""

    def __init__(self, queries: List[AndorQuery]):
        M = len(queries)
        self.QCatMask = np.zeros((M, NUM_CATEGORIES), dtype=np.int64)
        self.Qg = np.zeros(M, dtype=np.int64)
        self.qid_to_row = {}
        for qi, q in enumerate(queries):
            for c in q.cats.tolist():
                self.QCatMask[qi, c] = q.accept[c]
            self.Qg[qi] = q.g
            self.qid_to_row[q.qid] = qi

    def sat(self, row: np.ndarray) -> np.ndarray:
        return ((row[None, :] & self.QCatMask) != 0).sum(axis=1)

    def satisfies_none(self, row: np.ndarray) -> bool:
        return not np.any(self.sat(row) == self.Qg)

    def positive_ok(self, row: np.ndarray, owner_idx: int) -> bool:
        s = self.sat(row)
        if s[owner_idx] != self.Qg[owner_idx]:
            return False
        hit = (s == self.Qg)
        hit[owner_idx] = False
        return not np.any(hit)


# --------------------------------------------------------------------------- #
# main generation
# --------------------------------------------------------------------------- #

def generate(variant: str, cfg) -> dict:
    t0 = time.time()
    rng = np.random.default_rng(cfg["seed"])

    n_test, n_train, n_dev = cfg["n_test"], cfg["n_train"], cfg["n_dev"]
    positive_ranges = {
        "test": cfg["test_positives"],
        "train": cfg["train_positives"],
        "dev": cfg["test_positives"],
    }
    custom_splits = {
        split for split, requested in positive_ranges.items()
        if requested != (2, 2)
    }
    base_query_cfg = dict(cfg)
    for split in custom_splits:
        base_query_cfg[f"{split}_categories"] = None
        base_query_cfg[f"{split}_attributes"] = None

    # 1. build all queries (test + train + dev) --------------------------- #
    queries: List[AndorQuery] = []
    for i in range(n_test):
        queries.append(
            build_query(
                f"test_{i}", "test", "ANDOR-Core", rng, base_query_cfg
            )
        )
    for i in range(n_train):
        queries.append(
            build_query(
                f"train_{i}", "train", "ANDOR-Train", rng, base_query_cfg
            )
        )
    for i in range(n_dev):
        queries.append(
            build_query(f"dev_{i}", "dev", "ANDOR-Dev", rng, base_query_cfg)
        )
    ver = Verifier(queries)
    print(f"[{variant}] built {len(queries)} queries at {time.time()-t0:.1f}s")

    doc_rows: List[np.ndarray] = []
    roles: List[str] = []
    seen: set = set()
    # query_id -> list of corpus indices (its 2 positives)
    pos_of: Dict[str, List[int]] = {q.qid: [] for q in queries}

    def _add(row: np.ndarray, role: str) -> int:
        idx = len(doc_rows)
        doc_rows.append(row.copy())
        roles.append(role)
        seen.add(row.tobytes())
        return idx

    # 2. plant exactly 2 positives per query ------------------------------ #
    for qi, q in enumerate(queries):
        made = 0
        tries = 0
        while made < 2 and tries < 200:
            tries += 1
            row = build_positive(q, variant, rng, cfg)
            if row.tobytes() in seen:
                continue
            if not ver.positive_ok(row, qi):
                continue
            idx = _add(row, "positive")
            pos_of[q.qid].append(idx)
            made += 1
        if made < 2:
            raise RuntimeError(f"could not plant 2 positives for {q.qid} "
                               f"(made {made}); loosen filler/accept sizes")
    n_pos = len(doc_rows)
    print(f"[{variant}] planted {n_pos} positives at {time.time()-t0:.1f}s")

    # 3. hard negatives for TEST queries ---------------------------------- #
    budget = cfg["n_docs"] - cfg["min_distractors"]
    hn_counts = {1: 0, 2: 0, 3: 0}
    # old-doc-index -> (owner_query_id, injected_level) for hard_negatives.tsv
    hn_meta: Dict[int, Tuple[str, int]] = {}
    for q in queries:
        if q.split != "test":
            continue
        if len(doc_rows) >= budget:
            break
        sched = HN_SCHED[variant]["small" if q.g < HN_G_THRESHOLD else "large"]
        # miss-order is over the query's CATEGORY IDs (not positions 0..g-1);
        # miss_order[:level] is then a valid set of category ids to drop.
        order = q.cats.tolist()
        rng.shuffle(order)
        for level in (1, 2, 3):
            count = sched[level - 1]
            if not (1 <= level <= q.g - 2):
                continue
            made = 0
            attempts = 0
            while made < count and attempts < count * 6 and len(doc_rows) < budget:
                attempts += 1
                # round-robin miss categories so each cat is missed repeatedly
                rng.shuffle(order)
                row = build_hardneg(q, level, variant, rng, order, cfg)
                if row is None:
                    break
                if row.tobytes() in seen:
                    continue
                if not ver.satisfies_none(row):
                    continue
                hn_idx = _add(row, "hard_negative")
                hn_meta[hn_idx] = (q.qid, level)
                hn_counts[level] += 1
                made += 1
    n_hn = len(doc_rows) - n_pos
    print(f"[{variant}] hard negs={n_hn} (g-1={hn_counts[1]}, g-2={hn_counts[2]}, "
          f"g-3={hn_counts[3]}) at {time.time()-t0:.1f}s")

    # 4. random distractors fill the remainder ---------------------------- #
    target = cfg["n_docs"]
    guard = 0
    while len(doc_rows) < target and guard < target * 20:
        guard += 1
        row = build_distractor(variant, rng, cfg)
        if row.tobytes() in seen:
            continue
        if not ver.satisfies_none(row):
            continue
        _add(row, "distractor")
    n_dist = len(doc_rows) - n_pos - n_hn
    print(f"[{variant}] distractors={n_dist}; total={len(doc_rows)} at {time.time()-t0:.1f}s")
    assert len(doc_rows) == target, f"got {len(doc_rows)} != {target}"

    # 5. shuffle corpus and assign ids ------------------------------------ #
    perm = rng.permutation(len(doc_rows))
    doc_masks = np.stack([doc_rows[i] for i in perm]).astype(np.int32)
    roles = [roles[i] for i in perm]
    old_to_new = {int(old): new for new, old in enumerate(perm.tolist())}
    doc_ids = [f"d{i}" for i in range(len(doc_rows))]
    hn_meta_new = {old_to_new[old]: meta for old, meta in hn_meta.items()}

    # remap positives to new corpus indices
    pos_new: Dict[str, np.ndarray] = {}
    for qid, idxs in pos_of.items():
        pos_new[qid] = np.array(sorted(old_to_new[i] for i in idxs), dtype=np.int64)

    # 6. final verification: every query has EXACTLY 2 positives ---------- #
    for q in queries:
        fq = q.facet_query()
        rel = fc.relevant_ids(doc_masks, fq)
        assert rel.size == 2, f"{q.qid} has {rel.size} positives (expected 2)"
        assert set(rel.tolist()) == set(pos_new[q.qid].tolist()), \
            f"{q.qid} positive-id mismatch"
    print(f"[{variant}] VERIFIED exactly-2 positives for all "
          f"{len(queries)} queries at {time.time()-t0:.1f}s")

    if custom_splits:
        original = {
            split: [q for q in queries if q.split == split]
            for split in ("test", "train", "dev")
        }
        final_queries = {}
        final_positives: Dict[str, np.ndarray] = {}
        used_signatures = {
            query_signature(q)
            for split, split_queries in original.items()
            if split not in custom_splits
            for q in split_queries
        }
        split_config = {
            "test": (n_test, "ANDOR-Core"),
            "train": (n_train, "ANDOR-Train"),
            "dev": (n_dev, "ANDOR-Dev"),
        }
        for split, (count, suite) in split_config.items():
            if split in custom_splits:
                split_queries, split_positives = sample_queries_in_positive_range(
                    split,
                    suite,
                    count,
                    positive_ranges[split],
                    doc_masks,
                    used_signatures,
                    rng,
                    cfg,
                )
                final_queries[split] = split_queries
                final_positives.update(split_positives)
            else:
                final_queries[split] = original[split]
                final_positives.update(
                    (q.qid, pos_new[q.qid]) for q in original[split]
                )

        queries = [
            q
            for split in ("test", "train", "dev")
            for q in final_queries[split]
        ]
        pos_new = final_positives
        roles = ["document"] * len(roles)
        if "test" in custom_splits:
            hn_meta_new = {}
            hn_counts = {1: 0, 2: 0, 3: 0}

        for q in queries:
            rel = fc.relevant_ids(doc_masks, q.facet_query())
            lo, hi = positive_ranges[q.split]
            assert lo <= rel.size <= hi
            assert np.array_equal(rel, pos_new[q.qid])
        print(
            f"[{variant}] VERIFIED requested positive ranges "
            f"{positive_ranges} at {time.time()-t0:.1f}s"
        )

    # 7. write outputs ---------------------------------------------------- #
    out_dir = cfg["out"]
    os.makedirs(os.path.join(out_dir, "corpus"), exist_ok=True)
    with open(os.path.join(out_dir, "corpus", "documents.jsonl"), "w") as f:
        for gid in range(len(doc_ids)):
            npar = 5 if roles[gid] in ("positive", "hard_negative") else 1
            rec = fc.doc_record(
                doc_ids[gid], doc_masks[gid], roles[gid], npar, cfg["seed"]
            )
            f.write(json.dumps(rec) + "\n")

    def _write(subdir, stem, qlist):
        d = os.path.join(out_dir, subdir)
        os.makedirs(d, exist_ok=True)
        suffix = f"_{stem}" if stem else ""
        with open(os.path.join(d, f"queries{suffix}.jsonl"), "w") as qf, \
             open(os.path.join(d, f"qrels{suffix}.tsv"), "w") as rf:
            for q in qlist:
                fq = q.facet_query()
                ids = pos_new[q.qid]
                grades = fc.assign_grades(
                    doc_masks, doc_ids, fq, ids, cfg["seed"], 20
                )
                rec = fc.query_record(fq, ids, doc_ids)
                qf.write(json.dumps(rec) + "\n")
                for did_idx in ids.tolist():
                    rf.write(f"{q.qid}\t{doc_ids[did_idx]}\t{grades.get(int(did_idx),1)}\n")

    _write("test", "", [q for q in queries if q.split == "test"])
    _write("train", "train", [q for q in queries if q.split == "train"])
    _write("train", "dev", [q for q in queries if q.split == "dev"])

    # 7b. hard-negative metadata for analysis ----------------------------- #
    # owner query + injected level + recomputed actual missed/matched categories
    qid_to_query = {q.qid: q for q in queries}
    with open(os.path.join(out_dir, "test", "hard_negatives.tsv"), "w") as hf:
        hf.write("query_id\tdoc_id\tinjected_level\tactual_missed_count\t"
                 "missed_categories\tmatched_categories\n")
        for new_idx in sorted(hn_meta_new):
            qid, level = hn_meta_new[new_idx]
            q = qid_to_query[qid]
            missed, matched = [], []
            for c in q.cats.tolist():
                if int(doc_masks[new_idx][c]) & int(q.accept[c]):
                    matched.append(CATEGORY_ORDER[c])
                else:
                    missed.append(CATEGORY_ORDER[c])
            hf.write(f"{qid}\t{doc_ids[new_idx]}\t{level}\t{len(missed)}\t"
                     f"{','.join(missed)}\t{','.join(matched)}\n")

    # 8. manifest --------------------------------------------------------- #
    def _percat_stats(mask_rows):
        vals = []
        for r in mask_rows:
            for c in range(NUM_CATEGORIES):
                m = int(r[c])
                if m:
                    vals.append(int(m).bit_count())
        a = np.array(vals) if vals else np.array([0])
        return {"min": int(a.min()), "max": int(a.max()), "mean": round(float(a.mean()), 3)}

    def _ncat_stats(mask_rows):
        a = np.array([int(np.count_nonzero(r)) for r in mask_rows]) if len(mask_rows) else np.array([0])
        return {"min": int(a.min()), "max": int(a.max()), "mean": round(float(a.mean()), 2)}

    role_arr = np.array(roles)
    pos_rows = doc_masks[role_arr == "positive"]
    hn_rows = doc_masks[role_arr == "hard_negative"]
    dist_rows = doc_masks[role_arr == "distractor"]
    def _query_stats(split):
        split_queries = [q for q in queries if q.split == split]
        n_cats = [q.g for q in split_queries]
        per_cat = [
            int(q.accept[c]).bit_count()
            for q in split_queries
            for c in q.cats.tolist()
        ]
        totals = [
            sum(int(q.accept[c]).bit_count() for c in q.cats.tolist())
            for q in split_queries
        ]
        positive_counts = [int(pos_new[q.qid].size) for q in split_queries]
        return {
            "categories_per_query": {
                "min": int(np.min(n_cats)),
                "max": int(np.max(n_cats)),
                "mean": round(float(np.mean(n_cats)), 3),
            },
            "attributes_per_query": {
                "min": int(np.min(totals)),
                "max": int(np.max(totals)),
                "mean": round(float(np.mean(totals)), 3),
            },
            "attributes_per_category": {
                "min": int(np.min(per_cat)),
                "max": int(np.max(per_cat)),
                "mean": round(float(np.mean(per_cat)), 3),
            },
            "positives_per_query": {
                "min": int(np.min(positive_counts)),
                "max": int(np.max(positive_counts)),
                "mean": round(float(np.mean(positive_counts)), 3),
            },
        }

    query_stats = {split: _query_stats(split) for split in ("test", "train", "dev")}

    def _control(name, default):
        spec = cfg[name]
        return list(spec) if spec is not None else default

    count_controls = {
        "documents": {
            "categories": _control(
                "doc_categories",
                {"preset": "uniform", "min": DOC_MIN_CATS, "max": DOC_MAX_CATS},
            ),
            "attributes_per_category": _control(
                "doc_attributes",
                (
                    {"preset": "variant_A", "value": 1}
                    if variant == "A"
                    else {
                        "preset": "variant_B",
                        "min": int(B_VALCOUNTS.min()),
                        "max": int(B_VALCOUNTS.max()),
                        "expected_mean": round(
                            float(B_VALCOUNTS @ B_VALPROBS), 6
                        ),
                    }
                ),
            ),
        },
        "queries": {
            split: {
                "categories": _control(
                    f"{split}_categories", {"preset": "G_PROBS"}
                ),
                "attributes_per_category": _control(
                    f"{split}_attributes", {"preset": "LADDER"}
                ),
            }
            for split in ("test", "train", "dev")
        },
    }
    role_counts = {
        role: int((role_arr == role).sum()) for role in sorted(set(roles))
    }
    doc_stats = (
        {"all": {
            "categories": _ncat_stats(doc_masks),
            "values_per_category": _percat_stats(doc_masks),
        }}
        if custom_splits
        else {
            "positive": {
                "categories": _ncat_stats(pos_rows),
                "values_per_category": _percat_stats(pos_rows),
            },
            "hard_negative": {
                "categories": _ncat_stats(hn_rows),
                "values_per_category": _percat_stats(hn_rows),
            },
            "distractor": {
                "categories": _ncat_stats(dist_rows),
                "values_per_category": _percat_stats(dist_rows),
            },
        }
    )
    manifest = {
        "variant": variant,
        "or_cap": max(
            stats["attributes_per_category"]["max"]
            for stats in query_stats.values()
        ),
        "seed": cfg["seed"],
        "n_docs": len(doc_ids),
        "n_test": n_test, "n_train": n_train, "n_dev": n_dev,
        "positioning": (
            "ANDOR facet retrieval; test positives requested in "
            f"{cfg['test_positives']}."
        ),
        "count_controls": count_controls,
        "sparsity_controls": {
            "train": list(cfg["train_positives"]),
            "test": list(cfg["test_positives"]),
            "dev": {"same_as": "test"},
            "shared_positive_documents": True,
        },
        "g_probs": G_PROBS,
        "ladder": {k: list(v) for k, v in LADDER.items()},
        "hardneg_schedule": HN_SCHED[variant],
        "role_semantics": (
            "neutral: relevance is query-relative; use qrels"
            if custom_splits
            else "construction provenance"
        ),
        "role_counts": role_counts,
        "query_stats": query_stats,
        "query_stats_test": {
            "categories_per_query": query_stats["test"]["categories_per_query"],
            "accept_per_category": query_stats["test"]["attributes_per_category"],
        },
        "doc_stats": doc_stats,
        "hardneg_by_level": hn_counts,
        "gen_seconds": round(time.time() - t0, 1),
    }
    with open(os.path.join(out_dir, "manifest.json"), "w") as f:
        json.dump(manifest, f, indent=2)
    print(f"[{variant}] wrote outputs to {out_dir} at {time.time()-t0:.1f}s")
    return manifest


def _parse_count_spec(name: str, values, upper: int) -> Optional[CountSpec]:
    if values is None:
        return None
    lo_raw, hi_raw, mean = values
    if not lo_raw.is_integer() or not hi_raw.is_integer():
        raise ValueError(f"{name}: MIN and MAX must be integers")
    lo, hi = int(lo_raw), int(hi_raw)
    if not 1 <= lo <= mean <= hi <= upper:
        raise ValueError(
            f"{name}: require 1 <= MIN <= AVG <= MAX <= {upper}; got {values}"
        )
    return lo, hi, float(mean)


def _parse_positive_range(name: str, values, n_docs: int) -> Tuple[int, int]:
    if len(values) not in (1, 2):
        raise ValueError(f"{name}: provide one exact value or MIN MAX")
    lo = values[0]
    hi = values[-1]
    if not 1 <= lo <= hi <= n_docs:
        raise ValueError(
            f"{name}: require 1 <= MIN <= MAX <= {n_docs}; got {values}"
        )
    return lo, hi


def _validate_controls(variant: str, cfg) -> None:
    default_query_categories = (
        min(G_PROBS),
        max(G_PROBS),
        sum(g * p for g, p in G_PROBS.items()),
    )
    default_query_attributes = (2, max(map(max, LADDER.values())), 6.0)
    query_categories = [
        cfg[f"{split}_categories"] or default_query_categories
        for split in ("test", "train", "dev")
    ]
    query_attributes = [
        cfg[f"{split}_attributes"] or default_query_attributes
        for split in ("test", "train", "dev")
    ]
    doc_categories = cfg["doc_categories"] or (
        DOC_MIN_CATS,
        DOC_MAX_CATS,
        (DOC_MIN_CATS + DOC_MAX_CATS) / 2,
    )
    doc_attributes = cfg["doc_attributes"] or (
        (1, 1, 1.0)
        if variant == "A"
        else (
            int(B_VALCOUNTS.min()),
            int(B_VALCOUNTS.max()),
            float(B_VALCOUNTS @ B_VALPROBS),
        )
    )

    max_query_categories = max(spec[1] for spec in query_categories)
    if doc_categories[0] < max_query_categories:
        raise ValueError(
            "document category MIN must be at least the largest query category "
            f"MAX ({max_query_categories})"
        )

    test_attribute_max = query_attributes[0][1]
    if test_attribute_max >= NUM_VALUES:
        raise ValueError(
            f"test query attribute MAX must be below {NUM_VALUES} so hard "
            "negatives have at least one non-acceptable value"
        )
    wrong_value_count = NUM_VALUES - test_attribute_max
    if doc_attributes[0] > wrong_value_count:
        raise ValueError(
            "document attribute MIN is too large to construct wrong-value hard "
            "negatives for the widest query category"
        )
    if (
        cfg["doc_attributes"] is not None
        and doc_attributes[1] > wrong_value_count
    ):
        raise ValueError(
            "document attribute MAX exceeds the wrong values available for the "
            "widest test query category"
        )

    n_queries = cfg["n_test"] + cfg["n_train"] + cfg["n_dev"]
    if cfg["n_docs"] < 2 * n_queries + cfg["min_distractors"]:
        raise ValueError(
            "n-docs must fit two positives per query plus min-distractors"
        )


def main():
    ap = argparse.ArgumentParser(
        description="Generate ANDOR with optional split-specific richness controls."
    )
    ap.add_argument("--variant", choices=["A", "B"], required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument(
        "--limit-corpus", type=Path, required=True,
        help="Local released full LIMIT corpus JSONL used only for shopper-name components.",
    )
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--n-docs", type=int, default=50_000)
    ap.add_argument("--n-test", type=int, default=1000)
    ap.add_argument("--n-train", type=int, default=800)
    ap.add_argument("--n-dev", type=int, default=100)
    ap.add_argument("--min-distractors", type=int, default=1000)
    ap.add_argument(
        "--train-positives",
        nargs="+",
        type=int,
        default=[2],
        metavar="K",
        help="exact positives/query (K) or inclusive range (MIN MAX)",
    )
    ap.add_argument(
        "--test-positives",
        nargs="+",
        type=int,
        default=[2],
        metavar="K",
        help="exact positives/query (K) or inclusive range (MIN MAX); dev follows test",
    )
    for split in ("doc", "test", "train", "dev"):
        ap.add_argument(
            f"--{split}-categories",
            nargs=3,
            type=float,
            metavar=("MIN", "MAX", "AVG"),
            help=f"category-count bounds and expected mean for {split}",
        )
        ap.add_argument(
            f"--{split}-attributes",
            nargs=3,
            type=float,
            metavar=("MIN", "MAX", "AVG"),
            help=f"values-per-category bounds and expected mean for {split}",
        )
    args = ap.parse_args()
    cfg = {
        "seed": args.seed, "out": args.out, "n_docs": args.n_docs,
        "n_test": args.n_test, "n_train": args.n_train, "n_dev": args.n_dev,
        "min_distractors": args.min_distractors,
        "shopper_names": fc.load_shopper_names(args.limit_corpus),
    }
    try:
        for split in ("doc", "test", "train", "dev"):
            cfg[f"{split}_categories"] = _parse_count_spec(
                f"--{split}-categories",
                getattr(args, f"{split}_categories"),
                NUM_CATEGORIES,
            )
            cfg[f"{split}_attributes"] = _parse_count_spec(
                f"--{split}-attributes",
                getattr(args, f"{split}_attributes"),
                NUM_VALUES,
            )
        cfg["train_positives"] = _parse_positive_range(
            "--train-positives", args.train_positives, args.n_docs
        )
        cfg["test_positives"] = _parse_positive_range(
            "--test-positives", args.test_positives, args.n_docs
        )
        _validate_controls(args.variant, cfg)
    except ValueError as exc:
        ap.error(str(exc))
    os.makedirs(args.out, exist_ok=True)
    generate(args.variant, cfg)


if __name__ == "__main__":
    main()
