# Copyright (c) Microsoft Corporation.
# Licensed under the MIT license.
"""ANDOR composition-mode dataset generator.

Builds an ANDOR facet-coverage retrieval benchmark. The generator is fully
deterministic given ``--seed``.

Positioning (IMPORTANT): each test query has exactly k=2 positives, so the
relevance matrix is k=2 row-sparse and low-dimensional single-vector embeddings
exist in principle (sign-rank <= 2k+1 = 5). This is a LEARNABILITY / robustness
benchmark, NOT a dimension / sign-rank lower-bound benchmark.

Output layout (all under --out-root, one folder per composition mode):

    <out-root>/<mode>/
        corpus/documents.jsonl
        test/{queries.jsonl,qrels.tsv}
        dense/{queries_train.jsonl,qrels_train.tsv,queries_dev.jsonl,qrels_dev.tsv}
        sparse/{queries_train.jsonl,qrels_train.tsv,queries_dev.jsonl,qrels_dev.tsv}
        mixed/{queries_train.jsonl,qrels_train.tsv,queries_dev.jsonl,qrels_dev.tsv}
        manifest.json
"""

from __future__ import annotations

import argparse
import hashlib
import itertools
import json
import os
import time
from dataclasses import asdict, dataclass
from typing import Dict, List, Optional, Tuple

import numpy as np

import facet_core as fc
from categories import (
    CATEGORY_ORDER,
    CATEGORY_VALUES,
    NUM_CATEGORIES,
    NUM_VALUES_PER_CATEGORY,
)
from hard_negatives import inject_hard_negatives

NUM_VALUES = NUM_VALUES_PER_CATEGORY

# Generated data lives under the repository results directory.
_REPO_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DEFAULT_OUT_ROOT = os.path.join(_REPO_ROOT, "results", "output")
DEFAULT_DEBUG_OUT_ROOT = os.path.join(_REPO_ROOT, "results", "output_debug")


# --------------------------------------------------------------------------- #
# Configuration
# --------------------------------------------------------------------------- #

@dataclass
class GenConfig:
    seed: int = 42
    out_root: str = DEFAULT_OUT_ROOT
    modes: Tuple[str, ...] = ("mode1_noholdout", "mode2_holdout")

    n_docs: int = 50_000
    n_core: int = 46                 # test-relevant core docs
    n_test_queries: int = 1000

    # Core docs carry VARIABLE category counts (like all docs) but lean rich so
    # that every core pair shares >= query_min_g categories (needed to form a
    # valid AND query with exactly two answers). 13..20 => intersection >= 6.
    core_min_cats: int = 13
    core_max_cats: int = 20

    # Test / sparse pair queries: number of queried categories varies in this
    # range (NOT fixed at 20), sampled per pair within the pair's shared cats.
    query_min_g: int = 5
    query_max_g: int = 20
    pair_select_tries: int = 60      # S resamples before escalating to full ∩

    # Sparse-train (matched k=2) core + queries
    n_sparse_core: int = 46          # C(46,2)=1035 available pairs
    n_sparse_train: int = 800
    n_sparse_dev: int = 100

    # Dense-train (broad facet) queries + positive band
    n_dense_train: int = 800
    n_dense_dev: int = 100
    dense_pos_lo: int = 50
    dense_pos_hi: int = 300
    dense_g_choices: Tuple[int, ...] = (5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15, 16)
    dense_s_choices: Tuple[int, ...] = (1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12)

    # Mixed-train = blend of dense + sparse (NOT a union), split 50/50 so every
    # training regime has exactly the same number of queries for fair comparison.
    n_mixed_train: int = 800
    n_mixed_dev: int = 100

    # Distractor shape
    distractor_min_cats: int = 5
    distractor_max_cats: int = 20
    distractor_max_vals: int = 3

    # Text paraphrase counts
    core_paraphrases: int = 5
    distractor_paraphrases: int = 1

    # Mode-2 value holdout
    n_train_reserved: int = 14
    n_test_reserved: int = 6

    grade2_cap: int = 20

    # Hard-negative injection: manufacture g-1 / g-2 / g-3 near-misses for every
    # test query so the corpus actually stresses single-vector capacity. Values
    # are drawn from the mode's TEST value pool; every candidate is verified not
    # to become a 3rd positive of any exact-2 (test or sparse) query.
    hardneg_enable: bool = False
    hardneg_g_threshold: int = 8            # g < thr -> "small" schedule
    hardneg_k_small: Tuple[int, int, int] = (28, 8, 0)   # counts for (g-1,g-2,g-3)
    hardneg_k_large: Tuple[int, int, int] = (24, 8, 4)
    hardneg_wrong_miss_prob: float = 0.8    # miss a category with a wrong value
    hardneg_resample_tries: int = 40        # resamples before dropping a candidate

    def validate(self) -> None:
        assert set(self.modes) <= {"mode1_noholdout", "mode2_holdout"}
        assert self.n_core >= 3
        from math import comb
        assert comb(self.n_core, 2) >= self.n_test_queries, (
            f"C({self.n_core},2)={comb(self.n_core,2)} < {self.n_test_queries}"
        )
        assert comb(self.n_sparse_core, 2) >= self.n_sparse_train + self.n_sparse_dev, (
            f"C({self.n_sparse_core},2)={comb(self.n_sparse_core,2)} < "
            f"sparse train+dev = {self.n_sparse_train + self.n_sparse_dev}"
        )
        # mixed blend must be drawable from the dense/sparse pools
        assert self.n_mixed_train % 2 == 0 and self.n_mixed_dev % 2 == 0
        assert self.n_dense_train >= self.n_mixed_train // 2
        assert self.n_sparse_train >= self.n_mixed_train // 2
        assert self.n_dense_dev >= self.n_mixed_dev // 2
        assert self.n_sparse_dev >= self.n_mixed_dev // 2
        assert self.n_train_reserved + self.n_test_reserved == NUM_VALUES
        assert self.n_docs > self.n_core + self.n_sparse_core
        # variable-category cores must still guarantee every pair shares enough
        # categories to form a >= query_min_g AND query with exactly 2 answers.
        assert 5 <= self.core_min_cats <= self.core_max_cats <= NUM_CATEGORIES
        assert 2 * self.core_min_cats - NUM_CATEGORIES >= self.query_min_g, (
            f"core_min_cats={self.core_min_cats} too small: worst-case pair "
            f"overlap {2*self.core_min_cats-NUM_CATEGORIES} < query_min_g "
            f"{self.query_min_g}"
        )
        assert self.query_min_g <= self.query_max_g <= NUM_CATEGORIES
        assert self.distractor_min_cats >= 5


def debug_config(**overrides) -> GenConfig:
    cfg = GenConfig(
        n_docs=2000,
        n_core=12,
        n_test_queries=50,
        n_sparse_core=16,          # C(16,2)=120 >= 25
        n_sparse_train=20,
        n_sparse_dev=5,
        n_dense_train=40,
        n_dense_dev=10,
        n_mixed_train=20,          # 10 dense + 10 sparse
        n_mixed_dev=6,             # 3 dense + 3 sparse
        core_paraphrases=3,
        out_root=DEFAULT_DEBUG_OUT_ROOT,
        hardneg_k_small=(6, 2, 0),
        hardneg_k_large=(5, 2, 1),
    )
    for k, v in overrides.items():
        setattr(cfg, k, v)
    return cfg


# --------------------------------------------------------------------------- #
# Value pools (composition split)
# --------------------------------------------------------------------------- #

def build_value_pools(mode: str, rng: np.random.Generator, cfg: GenConfig):
    """Return (train_pool, test_pool): dict category -> np.ndarray of value indices.

    * mode1_noholdout : both pools = all 20 value indices (shared vocabulary).
    * mode2_holdout   : per category, a random 14/6 split into train / test pools.
    """
    train_pool: Dict[str, np.ndarray] = {}
    test_pool: Dict[str, np.ndarray] = {}
    for c in CATEGORY_ORDER:
        idx = np.arange(NUM_VALUES)
        if mode.startswith("mode1"):
            train_pool[c] = idx.copy()
            test_pool[c] = idx.copy()
        else:
            perm = rng.permutation(NUM_VALUES)
            train_pool[c] = np.sort(perm[: cfg.n_train_reserved])
            test_pool[c] = np.sort(perm[cfg.n_train_reserved:])
    return train_pool, test_pool


# --------------------------------------------------------------------------- #
# Core-profile construction (VARIABLE category counts, single value per cat)
# --------------------------------------------------------------------------- #

def build_core_profiles(
    n_core: int, pool: Dict[str, np.ndarray], rng: np.random.Generator,
    cfg: GenConfig, max_reroll: int = 100,
) -> np.ndarray:
    """Build ``n_core`` core docs with variable category counts.

    Each core has between ``core_min_cats`` and ``core_max_cats`` present
    categories, one value per present category (single bit). Returns an
    ``(n_core, 20)`` int32 mask matrix (0 = category absent). Rows are pairwise
    distinct. Isolation (exactly-2 positives per pair query) is NOT enforced
    here; it is guaranteed later by per-pair query-category selection plus
    distractor repair.
    """
    cat_pools = [pool[c] for c in CATEGORY_ORDER]
    rows = np.zeros((n_core, NUM_CATEGORIES), dtype=np.int32)
    seen = set()
    for i in range(n_core):
        for _ in range(max_reroll):
            n_cats = int(rng.integers(cfg.core_min_cats, cfg.core_max_cats + 1))
            cats = rng.choice(NUM_CATEGORIES, size=n_cats, replace=False)
            row = np.zeros(NUM_CATEGORIES, dtype=np.int32)
            for c in cats:
                v = int(rng.choice(cat_pools[c]))
                row[c] = 1 << v
            key = tuple(row.tolist())
            if key not in seen:
                seen.add(key)
                rows[i] = row
                break
        else:
            raise RuntimeError("could not build distinct core profiles")
    return rows


# --------------------------------------------------------------------------- #
# Distractor generation
# --------------------------------------------------------------------------- #

def build_distractors(
    n: int, pool: Dict[str, np.ndarray], rng: np.random.Generator, cfg: GenConfig
) -> np.ndarray:
    """Return an (n, 20) int32 mask matrix of distractor documents."""
    rows = np.zeros((n, NUM_CATEGORIES), dtype=np.int32)
    cat_pools = [pool[c] for c in CATEGORY_ORDER]
    n_cats = rng.integers(cfg.distractor_min_cats, cfg.distractor_max_cats + 1, size=n)
    for i in range(n):
        cats = rng.choice(NUM_CATEGORIES, size=int(n_cats[i]), replace=False)
        for c in cats:
            p = cat_pools[c]
            k = int(rng.integers(1, cfg.distractor_max_vals + 1))
            k = min(k, len(p))
            chosen = rng.choice(p, size=k, replace=False)
            m = 0
            for v in chosen:
                m |= (1 << int(v))
            rows[i, c] = m
    return rows


# --------------------------------------------------------------------------- #
# Pair query construction (used by test + sparse-train)
# --------------------------------------------------------------------------- #

def _core_matches_S(
    core_masks: np.ndarray, exclude: Tuple[int, int],
    s_cats: np.ndarray, accept: np.ndarray,
) -> bool:
    """True if some core (other than the two in ``exclude``) matches on S."""
    sub = core_masks[:, s_cats] & accept[None, :]
    match = np.all(sub != 0, axis=1)
    match[exclude[0]] = False
    match[exclude[1]] = False
    return bool(match.any())


def build_pair_query(
    core_masks: np.ndarray, a: int, b: int, rng: np.random.Generator,
    cfg: GenConfig,
) -> Optional[Tuple[Dict[str, List[str]], int]]:
    """Build a variable-g union query for core pair {a, b}.

    The query ranges over a random subset ``S`` of the pair's shared categories
    (size in [query_min_g, query_max_g]); acceptable values per category are the
    union {v_c(a), v_c(b)}. ``S`` is chosen so no *other* core matches on it
    (escalating to the full shared-category set if needed). Returns
    ``(constraints, g)`` or ``None`` if the pair cannot be isolated.
    """
    row_a, row_b = core_masks[a], core_masks[b]
    shared = np.nonzero((row_a != 0) & (row_b != 0))[0]  # common categories
    if shared.size < cfg.query_min_g:
        return None
    accept_full = {int(c): int(row_a[c] | row_b[c]) for c in shared}
    max_g = min(shared.size, cfg.query_max_g)

    def _try(s_cats: np.ndarray) -> Optional[Dict[str, List[str]]]:
        accept = np.array([accept_full[int(c)] for c in s_cats], dtype=np.int32)
        if _core_matches_S(core_masks, (a, b), s_cats, accept):
            return None
        cons: Dict[str, List[str]] = {}
        for c in s_cats:
            c = int(c)
            cons[CATEGORY_ORDER[c]] = fc.mask_to_values(CATEGORY_ORDER[c], accept_full[c])
        return cons

    for _ in range(cfg.pair_select_tries):
        g = int(rng.integers(cfg.query_min_g, max_g + 1))
        s_cats = np.sort(rng.choice(shared, size=g, replace=False))
        cons = _try(s_cats)
        if cons is not None:
            return cons, g
    # escalate: use the full shared-category set (strongest isolation)
    cons = _try(np.sort(shared))
    if cons is not None:
        return cons, int(min(shared.size, NUM_CATEGORIES))
    return None


# --------------------------------------------------------------------------- #
# Dense-train query construction (broad facet coverage)
# --------------------------------------------------------------------------- #

def sample_dense_query(
    pool: Dict[str, np.ndarray], rng: np.random.Generator, cfg: GenConfig
) -> Dict[str, List[str]]:
    g = int(rng.choice(cfg.dense_g_choices))
    cats = rng.choice(NUM_CATEGORIES, size=g, replace=False)
    cons: Dict[str, List[str]] = {}
    for c_idx in cats:
        c = CATEGORY_ORDER[c_idx]
        p = pool[c]
        s = int(rng.choice(cfg.dense_s_choices))
        s = min(s, len(p))
        chosen = rng.choice(p, size=s, replace=False)
        cons[c] = [CATEGORY_VALUES[c][int(v)] for v in sorted(chosen)]
    return cons


def constraint_signature(cons: Dict[str, List[str]]) -> Tuple:
    return tuple(sorted((c, tuple(sorted(v))) for c, v in cons.items()))


def _hardneg_summary(records: List[dict], n_test_queries: int, cfg) -> Optional[dict]:
    """Summarize injected hard negatives for the manifest."""
    if not records:
        return None
    lvl = {1: 0, 2: 0, 3: 0}
    owners: Dict[str, Dict[int, int]] = {}
    ncats: List[int] = []
    for r in records:
        lvl[r["level"]] += 1
        owners.setdefault(r["owner"], {1: 0, 2: 0, 3: 0})[r["level"]] += 1
        ncats.append(int(r["num_categories"]))
    per_owner_g1 = [o[1] for o in owners.values()]
    return {
        "total": len(records),
        "by_level": {"g-1": lvl[1], "g-2": lvl[2], "g-3": lvl[3]},
        "n_test_queries": n_test_queries,
        "queries_with_any_g1": int(sum(1 for x in per_owner_g1 if x > 0)),
        "mean_g1_per_query": round(float(np.mean(per_owner_g1)), 2) if per_owner_g1 else 0.0,
        "hardneg_num_categories": {
            "min": int(min(ncats)), "max": int(max(ncats)),
            "mean": round(float(np.mean(ncats)), 2),
        },
        "wrong_miss_prob": cfg.hardneg_wrong_miss_prob,
        "k_small_g1g2g3": list(cfg.hardneg_k_small),
        "k_large_g1g2g3": list(cfg.hardneg_k_large),
    }


# --------------------------------------------------------------------------- #
# Main per-mode generation
# --------------------------------------------------------------------------- #

def generate_mode(mode: str, cfg: GenConfig, verbose: bool = True) -> dict:
    t0 = time.time()
    mode_seed = int(hashlib.sha256(f"{cfg.seed}:{mode}".encode()).hexdigest()[:8], 16)
    rng = np.random.default_rng(mode_seed)

    train_pool, test_pool = build_value_pools(mode, rng, cfg)

    # 1. core profiles (test) and sparse-train core (variable category counts) #
    core_rows = build_core_profiles(cfg.n_core, test_pool, rng, cfg)
    sparse_rows = build_core_profiles(cfg.n_sparse_core, train_pool, rng, cfg)

    # 2. distractors --------------------------------------------------------- #
    n_dist = cfg.n_docs - cfg.n_core - cfg.n_sparse_core
    dist_rows = build_distractors(n_dist, train_pool, rng, cfg)

    # 3. layout: [core | sparse_core | distractors] -> shuffled global ids ---- #
    local_rows = np.concatenate([core_rows, sparse_rows, dist_rows], axis=0)
    n_total = local_rows.shape[0]
    assert n_total == cfg.n_docs
    perm = rng.permutation(n_total)  # local -> global position
    doc_masks = np.zeros((cfg.n_docs, NUM_CATEGORIES), dtype=np.int32)
    doc_masks[perm] = local_rows

    core_global = perm[np.arange(cfg.n_core)]
    sparse_global = perm[cfg.n_core: cfg.n_core + cfg.n_sparse_core]

    doc_ids = [f"d{gid}" for gid in range(cfg.n_docs)]
    roles = ["distractor"] * cfg.n_docs
    for gid in core_global.tolist():
        roles[gid] = "test_core"
    for gid in sparse_global.tolist():
        roles[gid] = "sparse_core"

    # global-id range occupied by distractors is NOT contiguous after perm, so
    # build a boolean "is distractor" set for the enforce routine.
    core_or_sparse_global = set(core_global.tolist()) | set(sparse_global.tolist())

    if verbose:
        print(f"[{mode}] built {cfg.n_docs} docs in {time.time()-t0:.1f}s")

    # Combined core submatrix (test cores first, then sparse cores) so that
    # pair-query isolation is checked against *every* core -- in Mode 1 the
    # test/sparse vocabularies overlap, so a sparse core could otherwise match a
    # test query (and vice versa).
    all_core_rows = np.concatenate([core_rows, sparse_rows], axis=0)
    sp_off = cfg.n_core  # sparse core local index -> combined index offset

    # 4. test pair-union queries (variable g in [query_min_g, query_max_g]) --- #
    test_queries: List[Tuple[fc.FacetQuery, int, int]] = []
    test_g: List[int] = []
    dropped_test = 0
    for (a, b) in itertools.combinations(range(cfg.n_core), 2):
        if len(test_queries) >= cfg.n_test_queries:
            break
        res = build_pair_query(all_core_rows, a, b, rng, cfg)
        if res is None:
            dropped_test += 1
            continue
        cons, g = res
        qi = len(test_queries)
        q = fc.FacetQuery(
            query_id=f"test_{qi}", constraints=cons, suite="ANDOR-Core",
            split="test", meta={"core_pair": [int(a), int(b)], "g": int(g)},
        )
        test_queries.append((q, int(core_global[a]), int(core_global[b])))
        test_g.append(int(g))
    if len(test_queries) < cfg.n_test_queries:
        raise RuntimeError(
            f"{mode}: only isolated {len(test_queries)}/{cfg.n_test_queries} "
            f"test pairs (dropped {dropped_test}); raise n_core."
        )

    # 5. sparse-train pair-union queries ------------------------------------ #
    sparse_pairs_all = list(itertools.combinations(range(cfg.n_sparse_core), 2))
    rng.shuffle(sparse_pairs_all)
    n_sp = cfg.n_sparse_train + cfg.n_sparse_dev
    sparse_queries: List[Tuple[fc.FacetQuery, int, int]] = []
    sparse_g: List[int] = []
    dropped_sparse = 0
    for (a, b) in sparse_pairs_all:
        if len(sparse_queries) >= n_sp:
            break
        res = build_pair_query(all_core_rows, sp_off + a, sp_off + b, rng, cfg)
        if res is None:
            dropped_sparse += 1
            continue
        cons, g = res
        qi = len(sparse_queries)
        split = "train" if qi < cfg.n_sparse_train else "dev"
        q = fc.FacetQuery(
            query_id=f"sparse_{split}_{qi}", constraints=cons,
            suite="ANDOR-SparseTrain", split=split,
            meta={"sparse_core_pair": [int(a), int(b)], "g": int(g)},
        )
        sparse_queries.append((q, int(sparse_global[a]), int(sparse_global[b])))
        sparse_g.append(int(g))
    if len(sparse_queries) < n_sp:
        raise RuntimeError(
            f"{mode}: only isolated {len(sparse_queries)}/{n_sp} sparse pairs "
            f"(dropped {dropped_sparse}); raise n_sparse_core."
        )

    # 6. enforce exact pair positives (repairs distractors) ----------------- #
    # Distractor repair strategy: prefer DROPping the offending category (which
    # is monotone -- can only remove matches, guaranteeing termination) unless
    # that would push the distractor below ``distractor_min_cats``, in which
    # case REPLACE its value with a non-acceptable one. Cores must never appear
    # as extras (isolation is guaranteed by build_pair_query); if one does, we
    # raise. A final verification pass asserts every query has exactly its two
    # intended positives.
    def _enforce(qlist, label):
        n_rep = 0
        for attempt in range(200):
            dirty = False
            for query, ga, gb in qlist:
                ids = fc.relevant_ids(doc_masks, query)
                expected = {ga, gb}
                extras = [int(i) for i in ids.tolist() if int(i) not in expected]
                if not extras:
                    continue
                dirty = True
                cat_idx = query.category_indices()
                qmasks = query.masks()
                for gid in extras:
                    if gid in core_or_sparse_global:
                        raise RuntimeError(
                            f"{label}: core doc {gid} unexpectedly matches "
                            f"{query.query_id}"
                        )
                    sub = doc_masks[gid, cat_idx] & qmasks
                    pos0 = int(np.nonzero(sub != 0)[0][0])
                    c_global = int(cat_idx[pos0])
                    c_name = CATEGORY_ORDER[c_global]
                    acceptable = int(qmasks[pos0])
                    cur_cats = int(np.count_nonzero(doc_masks[gid]))
                    if cur_cats > cfg.distractor_min_cats:
                        doc_masks[gid, c_global] = 0  # monotone drop
                    else:
                        repl = None
                        for v in train_pool[c_name]:
                            if not (acceptable & (1 << int(v))):
                                repl = int(v)
                                break
                        doc_masks[gid, c_global] = (
                            0 if repl is None else (1 << repl)
                        )
                    n_rep += 1
            if not dirty:
                break
        else:
            raise RuntimeError(f"{label}: could not enforce exact positives")
        # final verification
        for query, ga, gb in qlist:
            ids = set(int(i) for i in fc.relevant_ids(doc_masks, query).tolist())
            if ids != {int(ga), int(gb)}:
                raise RuntimeError(
                    f"{label}: {query.query_id} has {len(ids)} positives "
                    f"after enforce (expected 2)"
                )
        return n_rep

    n_rep_test = _enforce(test_queries, "test")
    n_rep_sparse = _enforce(sparse_queries, "sparse")
    if verbose:
        print(f"[{mode}] test pairs kept={len(test_queries)} dropped={dropped_test}"
              f" repairs={n_rep_test}; sparse kept={len(sparse_queries)} "
              f"dropped={dropped_sparse} repairs={n_rep_sparse} "
              f"at {time.time()-t0:.1f}s")

    # 6b. hard-negative injection (repurpose random distractors) ------------ #
    # Manufacture g-1/g-2/g-3 near-misses for every test query so the corpus
    # actually stresses single-vector capacity. Runs AFTER enforce (so it is not
    # mutated by the distractor repair) and BEFORE dense sampling (so dense
    # qrels are recomputed on the final corpus). Every candidate is verified not
    # to become a 3rd positive of any exact-2 (test or sparse) query.
    hardneg_records: List[dict] = []
    if cfg.hardneg_enable:
        dist_gids = np.array(
            [g for g in range(cfg.n_docs) if g not in core_or_sparse_global],
            dtype=np.int64,
        )
        rng.shuffle(dist_gids)
        exact_queries = [q for q, _, _ in test_queries] + \
                        [q for q, _, _ in sparse_queries]
        hardneg_records = inject_hard_negatives(
            doc_masks, test_queries, exact_queries, dist_gids,
            test_pool, rng, cfg,
        )
        for rec in hardneg_records:
            roles[rec["gid"]] = "hard_negative"
        # NON-NEGOTIABLE: injection must not have created any 3rd positive.
        for label, qlist in (("test", test_queries), ("sparse", sparse_queries)):
            for query, ga, gb in qlist:
                ids = set(int(i) for i in fc.relevant_ids(doc_masks, query).tolist())
                if ids != {int(ga), int(gb)}:
                    raise RuntimeError(
                        f"{label}: {query.query_id} has {len(ids)} positives "
                        f"AFTER hard-negative injection (expected 2)"
                    )
        if verbose:
            lvl = {1: 0, 2: 0, 3: 0}
            for r in hardneg_records:
                lvl[r["level"]] += 1
            print(f"[{mode}] hard negatives injected={len(hardneg_records)} "
                  f"(g-1={lvl[1]}, g-2={lvl[2]}, g-3={lvl[3]}) "
                  f"at {time.time()-t0:.1f}s")

    # 7. dense-train queries (rejection sample to positive band) ------------ #
    test_sigs = {constraint_signature(q.constraints) for q, _, _ in test_queries}
    dense_needed = cfg.n_dense_train + cfg.n_dense_dev
    dense_records: List[Tuple[fc.FacetQuery, np.ndarray]] = []
    seen_sigs = set(test_sigs)
    budget = dense_needed * 500
    tries = 0
    while len(dense_records) < dense_needed and tries < budget:
        tries += 1
        cons = sample_dense_query(train_pool, rng, cfg)
        sig = constraint_signature(cons)
        if sig in seen_sigs:
            continue
        tmpq = fc.FacetQuery(query_id="tmp", constraints=cons)
        ids = fc.relevant_ids(doc_masks, tmpq)
        npos = int(ids.size)
        if cfg.dense_pos_lo <= npos <= cfg.dense_pos_hi:
            seen_sigs.add(sig)
            idx = len(dense_records)
            split = "train" if idx < cfg.n_dense_train else "dev"
            q = fc.FacetQuery(
                query_id=f"dense_{split}_{idx}", constraints=cons,
                suite="ANDOR-DenseTrain", split=split, meta={"num_positives": npos},
            )
            dense_records.append((q, ids))
    if len(dense_records) < dense_needed:
        raise RuntimeError(
            f"{mode}: only found {len(dense_records)}/{dense_needed} dense "
            f"queries in band [{cfg.dense_pos_lo},{cfg.dense_pos_hi}] "
            f"(tries={tries}); widen band or shape."
        )
    if verbose:
        print(f"[{mode}] sampled {len(dense_records)} dense queries "
              f"(tries={tries}) at {time.time()-t0:.1f}s")

    # 8. write outputs ------------------------------------------------------- #
    #   Layout inside each mode folder:
    #     corpus/documents.jsonl
    #     test/{queries.jsonl,qrels.tsv}
    #     dense/{queries_train,qrels_train,queries_dev,qrels_dev}
    #     sparse/{...}   mixed/{...}
    out_dir = os.path.join(cfg.out_root, mode)
    os.makedirs(out_dir, exist_ok=True)

    # documents -> corpus/
    corpus_dir = os.path.join(out_dir, "corpus")
    os.makedirs(corpus_dir, exist_ok=True)
    docs_path = os.path.join(corpus_dir, "documents.jsonl")
    with open(docs_path, "w") as f:
        for gid in range(cfg.n_docs):
            role = roles[gid]
            npar = cfg.core_paraphrases if role != "distractor" else cfg.distractor_paraphrases
            rec = fc.doc_record(doc_ids[gid], doc_masks[gid], role, npar, cfg.seed)
            f.write(json.dumps(rec) + "\n")

    def _write_queryset(
        subdir: str, stem: str, qlist: List[Tuple[fc.FacetQuery, np.ndarray]]
    ):
        d = os.path.join(out_dir, subdir)
        os.makedirs(d, exist_ok=True)
        suffix = f"_{stem}" if stem else ""
        qpath = os.path.join(d, f"queries{suffix}.jsonl")
        rpath = os.path.join(d, f"qrels{suffix}.tsv")
        with open(qpath, "w") as qf, open(rpath, "w") as rf:
            for query, ids in qlist:
                grades = fc.assign_grades(
                    doc_masks, doc_ids, query, ids, cfg.seed, cfg.grade2_cap
                )
                rec = fc.query_record(query, ids, doc_ids)
                qf.write(json.dumps(rec) + "\n")
                for did_idx in ids.tolist():
                    grade = grades.get(int(did_idx), 1)
                    rf.write(f"{query.query_id}\t{doc_ids[did_idx]}\t{grade}\n")

    # materialise positive id arrays for pair queries
    test_out = [(q, fc.relevant_ids(doc_masks, q)) for q, _, _ in test_queries]
    sparse_train_out = [
        (q, fc.relevant_ids(doc_masks, q)) for q, _, _ in sparse_queries
        if q.split == "train"
    ]
    sparse_dev_out = [
        (q, fc.relevant_ids(doc_masks, q)) for q, _, _ in sparse_queries
        if q.split == "dev"
    ]
    dense_train_out = [(q, ids) for q, ids in dense_records if q.split == "train"]
    dense_dev_out = [(q, ids) for q, ids in dense_records if q.split == "dev"]

    _write_queryset("test", "", test_out)
    _write_queryset("dense", "train", dense_train_out)
    _write_queryset("dense", "dev", dense_dev_out)
    _write_queryset("sparse", "train", sparse_train_out)
    _write_queryset("sparse", "dev", sparse_dev_out)
    # mixed = 50/50 BLEND of dense + sparse (not a union), so every training
    # regime has exactly the same number of queries.
    mt_half = cfg.n_mixed_train // 2
    md_half = cfg.n_mixed_dev // 2
    mixed_train_out = dense_train_out[:mt_half] + sparse_train_out[:mt_half]
    mixed_dev_out = dense_dev_out[:md_half] + sparse_dev_out[:md_half]
    _write_queryset("mixed", "train", mixed_train_out)
    _write_queryset("mixed", "dev", mixed_dev_out)

    # 9. manifest ------------------------------------------------------------ #
    def _band(outs):
        ns = [int(ids.size) for _, ids in outs]
        return {"min": min(ns), "max": max(ns), "mean": round(float(np.mean(ns)), 2)}

    # ---- category / attribute distribution stats (user-requested) --------- #
    def _istats(vals) -> dict:
        a = np.asarray(list(vals), dtype=np.float64)
        if a.size == 0:
            return {"min": 0, "max": 0, "mean": 0.0}
        return {"min": int(a.min()), "max": int(a.max()),
                "mean": round(float(a.mean()), 2)}

    # popcount over the (n_docs, 20) mask matrix -> values-per-doc totals
    _x = doc_masks.astype(np.uint32).copy()
    _pc = np.zeros_like(_x)
    for _ in range(NUM_VALUES):
        _pc += (_x & 1)
        _x >>= 1
    doc_cat_counts = (doc_masks != 0).sum(axis=1)          # present categories
    doc_val_totals = _pc.sum(axis=1)                        # total values
    with np.errstate(divide="ignore", invalid="ignore"):
        doc_vals_per_cat = np.where(doc_cat_counts > 0,
                                    doc_val_totals / doc_cat_counts, 0.0)

    dist_mask = np.ones(cfg.n_docs, dtype=bool)
    dist_mask[list(core_or_sparse_global)] = False

    def _qvals(outs):
        """Avg acceptable-values per queried category, over a query set."""
        per_q = []
        for q, _ in outs:
            sizes = [len(v) for v in q.constraints.values()]
            if sizes:
                per_q.append(sum(sizes) / len(sizes))
        return per_q

    dense_g = [len(q.constraints) for q, _ in dense_records]
    doc_stats = {
        "test_core": {
            "categories": _istats(doc_cat_counts[list(core_global)]),
            "values_per_category": _istats(doc_vals_per_cat[list(core_global)]),
        },
        "sparse_core": {
            "categories": _istats(doc_cat_counts[list(sparse_global)]),
            "values_per_category": _istats(doc_vals_per_cat[list(sparse_global)]),
        },
        "distractor": {
            "categories": _istats(doc_cat_counts[dist_mask]),
            "values_per_category": _istats(doc_vals_per_cat[dist_mask]),
        },
        "all_docs": {
            "categories": _istats(doc_cat_counts),
            "values_per_category": _istats(doc_vals_per_cat),
        },
    }
    query_stats = {
        "test": {"categories": _istats(test_g),
                 "values_per_category": _istats(_qvals(test_out))},
        "sparse": {"categories": _istats(sparse_g),
                   "values_per_category": _istats(
                       _qvals(sparse_train_out + sparse_dev_out))},
        "dense": {"categories": _istats(dense_g),
                  "values_per_category": _istats(
                      _qvals(dense_train_out + dense_dev_out))},
    }

    manifest = {
        "mode": mode,
        "seed": cfg.seed,
        "positioning": (
            "ANDOR learnability/robustness benchmark; k=2 row-sparse test "
            "=> sign-rank <= 5, NOT a dimension lower-bound benchmark."
        ),
        "n_docs": cfg.n_docs,
        "n_core": cfg.n_core,
        "n_sparse_core": cfg.n_sparse_core,
        "categories": NUM_CATEGORIES,
        "values_per_category": NUM_VALUES,
        "category_count_range": {
            "core_docs": [cfg.core_min_cats, cfg.core_max_cats],
            "distractor_docs": [cfg.distractor_min_cats, cfg.distractor_max_cats],
            "pair_queries": [cfg.query_min_g, cfg.query_max_g],
        },
        "doc_stats": doc_stats,
        "query_stats": query_stats,
        "value_holdout": (
            None if mode.startswith("mode1")
            else {"train_reserved": cfg.n_train_reserved,
                  "test_reserved": cfg.n_test_reserved}
        ),
        "suites": {
            "ANDOR-Core": {
                "split": "test", "n_queries": len(test_out), "k": 2,
                "sign_rank_upper_bound": 5, "positives": _band(test_out),
            },
            "ANDOR-DenseTrain": {
                "train": len(dense_train_out), "dev": len(dense_dev_out),
                "positive_band": [cfg.dense_pos_lo, cfg.dense_pos_hi],
                "positives_train": _band(dense_train_out),
                "sign_rank_upper_bound": 2 * cfg.dense_pos_hi + 1,
            },
            "ANDOR-SparseTrain": {
                "train": len(sparse_train_out), "dev": len(sparse_dev_out),
                "k": 2, "sign_rank_upper_bound": 5,
                "positives_train": _band(sparse_train_out),
            },
            "ANDOR-Mixed": {
                "train": len(mixed_train_out), "dev": len(mixed_dev_out),
                "blend": "50% dense + 50% sparse",
                "train_dense": mt_half, "train_sparse": mt_half,
                "dev_dense": md_half, "dev_sparse": md_half,
            },
        },
        "distractor_repairs": {"test": n_rep_test, "sparse": n_rep_sparse},
        "hard_negatives": _hardneg_summary(hardneg_records, len(test_out), cfg),
        "generation_seconds": round(time.time() - t0, 1),
    }
    with open(os.path.join(out_dir, "manifest.json"), "w") as f:
        json.dump(manifest, f, indent=2)
    if verbose:
        print(f"[{mode}] wrote outputs to {out_dir} in {time.time()-t0:.1f}s")
    return manifest


# --------------------------------------------------------------------------- #
# CLI
# --------------------------------------------------------------------------- #

def main():
    ap = argparse.ArgumentParser(description="Generate ANDOR composition-mode dataset.")
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--out-root", type=str, default=None)
    ap.add_argument("--n-docs", type=int, default=None)
    ap.add_argument("--modes", type=str, default=None,
                    help="comma-separated subset of modes to generate")
    ap.add_argument("--debug", action="store_true",
                    help="tiny fast config for end-to-end testing")
    ap.add_argument("--hardneg", action="store_true",
                    help="inject g-1/g-2/g-3 hard negatives for every test query")
    args = ap.parse_args()

    cfg = debug_config() if args.debug else GenConfig()
    if args.seed is not None:
        cfg.seed = args.seed
    if args.out_root:
        cfg.out_root = args.out_root
    if args.n_docs:
        cfg.n_docs = args.n_docs
    if args.hardneg:
        cfg.hardneg_enable = True
    if args.modes:
        cfg.modes = tuple(m.strip() for m in args.modes.split(","))
    cfg.validate()

    os.makedirs(cfg.out_root, exist_ok=True)
    all_manifests = {}
    for mode in cfg.modes:
        m = generate_mode(mode, cfg)
        all_manifests[mode] = m
    with open(os.path.join(cfg.out_root, "manifest_all.json"), "w") as f:
        json.dump({"config": asdict(cfg), "modes": all_manifests}, f, indent=2)
    print("DONE:", cfg.out_root)


if __name__ == "__main__":
    main()
