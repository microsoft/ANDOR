# Copyright (c) Microsoft Corporation.
# Licensed under the MIT license.
"""Hard-negative injection for ANDOR.

The base generator produces distractors purely at random, so almost no document
lands in the *near-miss* band of a test query (a doc that satisfies ``g-1`` of a
query's ``g`` queried categories but misses one). An empirical audit found that
62% of test queries have ZERO ``g-1`` hard negatives. Without such near-misses a
single pooled vector can separate the two true positives from the easy-negative
crowd by soft overlap counting, so the benchmark fails to stress the intended
capacity bottleneck.

This module deliberately manufactures ``g-1`` / ``g-2`` / ``g-3`` hard negatives
for every test query, under the hard constraint that the corpus is SHARED across
all exact-2 queries: an injected doc must not become a 3rd positive for ANY test
or sparse query. Every candidate is therefore verified globally and dropped on
collision.

Design:
  * heavy weighting toward ``g-1`` (the real adversary);
  * "miss" a category with a WRONG same-category value (80%) rather than leaving
    it empty (20%) -- a wrong value tests true AND semantics and avoids a
    category-count cue;
  * fill up to a core-like category count so hard negatives are not trivially
    separable by length;
  * risk-aware filler value sampling (weight ~ 1 / (1 + query-frequency)) to
    reduce global collisions;
  * never mutate a hard negative with the distractor ``_enforce`` pass.
"""

from __future__ import annotations

from typing import Dict, List, Optional, Tuple

import numpy as np

import facet_core as fc
from categories import CATEGORY_ORDER, NUM_CATEGORIES, NUM_VALUES_PER_CATEGORY as NUM_VALUES


def _k_schedule(g: int, cfg) -> Dict[int, int]:
    """Return {level_deficit j -> count} of hard negatives to build for size g."""
    k = cfg.hardneg_k_small if g < cfg.hardneg_g_threshold else cfg.hardneg_k_large
    sched = {1: int(k[0]), 2: int(k[1]), 3: int(k[2])}
    # a deficit j is only meaningful if it leaves >= 2 satisfied categories and
    # actually misses at least one (1 <= j <= g-2)
    return {j: c for j, c in sched.items() if c > 0 and 1 <= j <= g - 2}


def inject_hard_negatives(
    doc_masks: np.ndarray,
    test_queries: List[Tuple[fc.FacetQuery, int, int]],
    all_exact_queries: List[fc.FacetQuery],
    avail_gids: np.ndarray,
    test_pool: Dict[str, np.ndarray],
    rng: np.random.Generator,
    cfg,
) -> List[dict]:
    """Overwrite a prefix of ``avail_gids`` in ``doc_masks`` with hard negatives.

    Parameters
    ----------
    doc_masks : (N, 20) int32, mutated IN PLACE on the chosen global ids.
    test_queries : owner queries ``(FacetQuery, ga, gb)`` (hard negs are built
        to be near-misses of these).
    all_exact_queries : every exact-2 query (test + sparse) used for the global
        no-3rd-positive collision check.
    avail_gids : shuffled global ids of random distractors that may be
        repurposed. Consumed in order.
    test_pool : category -> value-index array (the mode's TEST value pool); hard
        negatives draw all values from here so they are genuine near-misses of
        the test queries (critical in mode2, where the test vocabulary is
        disjoint from the distractor/train vocabulary).

    Returns a list of ``{"gid", "owner", "level", "num_categories"}`` records.
    """
    # ---- allowed-value bitmask per category (from the test pool) ---------- #
    catpool_mask = np.zeros(NUM_CATEGORIES, dtype=np.int64)
    for ci, c in enumerate(CATEGORY_ORDER):
        m = 0
        for v in test_pool[c].tolist():
            m |= (1 << int(v))
        catpool_mask[ci] = m

    # ---- collision representation for every exact-2 query ----------------- #
    M = len(all_exact_queries)
    QCatMask = np.zeros((M, NUM_CATEGORIES), dtype=np.int64)
    Qg = np.zeros(M, dtype=np.int64)
    for qi, q in enumerate(all_exact_queries):
        cat_idx = q.category_indices()
        masks = q.masks().astype(np.int64)
        QCatMask[qi, cat_idx] = masks
        Qg[qi] = cat_idx.size

    # ---- risk-aware filler value distributions ---------------------------- #
    # freq[c, v] = # of exact queries whose acceptable set at category c holds v.
    freq = np.zeros((NUM_CATEGORIES, NUM_VALUES), dtype=np.float64)
    for qi in range(M):
        for c in range(NUM_CATEGORIES):
            m = int(QCatMask[qi, c])
            for v in fc.mask_to_value_indices(m):
                freq[c, v] += 1.0
    filler_vals: List[np.ndarray] = []
    filler_probs: List[np.ndarray] = []
    for ci, c in enumerate(CATEGORY_ORDER):
        vals = test_pool[c].astype(np.int64)
        w = 1.0 / (1.0 + freq[ci, vals])
        w = w / w.sum()
        filler_vals.append(vals)
        filler_probs.append(w)

    # ---- owner query representations -------------------------------------- #
    owners = []
    for q, _ga, _gb in test_queries:
        cat_idx = q.category_indices().astype(np.int64)
        masks = q.masks().astype(np.int64)
        owners.append((q.query_id, cat_idx, masks, cat_idx.size))

    seen: set = set()
    records: List[dict] = []
    ptr = 0  # pointer into avail_gids
    n_avail = int(avail_gids.size)

    def _make(cat_idx, masks, g, j) -> Optional[np.ndarray]:
        """Try to build one hard negative missing exactly ``j`` categories."""
        for _try in range(cfg.hardneg_resample_tries):
            miss_pos = rng.choice(g, size=j, replace=False)
            miss_set = set(int(p) for p in miss_pos.tolist())
            h = np.zeros(NUM_CATEGORIES, dtype=np.int64)
            ok = True
            for pos in range(g):
                c = int(cat_idx[pos])
                accept = int(masks[pos])
                if pos in miss_set:
                    if rng.random() < cfg.hardneg_wrong_miss_prob:
                        wrong = int(catpool_mask[c]) & ~accept
                        wb = fc.mask_to_value_indices(wrong)
                        if wb:
                            h[c] = 1 << int(rng.choice(wb))
                        # else: no wrong value available -> leave empty
                    # else: empty miss
                else:
                    ab = fc.mask_to_value_indices(accept)
                    if not ab:
                        ok = False
                        break
                    h[c] = 1 << int(rng.choice(ab))  # mix a/b acceptable values
            if not ok:
                continue
            # filler categories OUTSIDE the queried set, up to a core-like count
            target = int(rng.integers(cfg.core_min_cats, cfg.core_max_cats + 1))
            present = int(np.count_nonzero(h))
            need = target - present
            if need > 0:
                queried = set(int(x) for x in cat_idx.tolist())
                cand = [ci for ci in range(NUM_CATEGORIES)
                        if ci not in queried and h[ci] == 0]
                rng.shuffle(cand)
                for ci in cand[:need]:
                    v = int(rng.choice(filler_vals[ci], p=filler_probs[ci]))
                    h[ci] = 1 << v
            key = h.tobytes()
            if key in seen:
                continue
            # global no-3rd-positive check against every exact-2 query
            satisfied = ((h[None, :] & QCatMask) != 0).sum(axis=1)
            if np.any(satisfied == Qg):
                continue
            seen.add(key)
            return h
        return None

    for (owner_id, cat_idx, masks, g) in owners:
        for j, count in _k_schedule(g, cfg).items():
            made = 0
            while made < count and ptr < n_avail:
                h = _make(cat_idx, masks, g, j)
                if h is None:
                    break  # this (owner, level) is hard to satisfy; move on
                gid = int(avail_gids[ptr])
                ptr += 1
                doc_masks[gid] = h.astype(np.int32)
                records.append({
                    "gid": gid, "owner": owner_id, "level": j,
                    "num_categories": int(np.count_nonzero(h)),
                })
                made += 1

    return records
