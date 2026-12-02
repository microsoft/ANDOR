#!/usr/bin/env python3
# Copyright (c) Microsoft Corporation.
# Licensed under the MIT license.
"""Build hard-negative-aware KD training files for ANDOR.

Unlike ``build_kd_training.py`` (which samples RANDOM corpus docs as negatives),
this miner draws each row's negatives from the query's *near-miss* bands:

  * A doc SATISFIES a query category iff its attribute values for that category
    intersect the query's acceptable set (AND-across categories, OR-within).
  * A query with ``g`` categories has a POSITIVE at ``sat == g`` (verified to match
    qrels exactly), a ``g-1`` hard negative at ``sat == g-1`` (misses exactly one
    category), ``g-2`` at ``sat == g-2``, etc.

Positive documents are cycled deterministically so repeated rows cover each
query's relevance set evenly. Negative combinations are unique within a query.
The g-1 pool requires every queried category to be present in the document, so
its single miss is caused by non-acceptable values rather than category absence.

Outputs (KD format):
  queries.jsonl          : {"query_id", "text"}                (plain)
  queries_instruct.jsonl : {"query_id", "text"}                (instruction-prefixed, for Qwen)
  corpus.jsonl           : {"document_id", "text"}             (full corpus)
  train.jsonl            : {"query_id", "document_ids":[pos,neg...], "scores":[1.0,0.0...]}
"""

from __future__ import annotations

import argparse
import json
import random
import time
from collections import defaultdict
from pathlib import Path
from typing import Dict, List

import numpy as np


ID_KEYS = ("id", "_id", "query_id", "document_id")
TEXT_FALLBACKS = ("text", "natural_text", "structured_text", "compact_text")

DEFAULT_INSTRUCTION = (
    "Instruct: Given a shopping request that lists required product attributes, "
    "retrieve product descriptions that satisfy all of them.\nQuery: "
)


def _row_id(obj: dict):
    for key in ID_KEYS:
        if key in obj and obj[key] is not None:
            return str(obj[key])
    return None


def _row_text(obj: dict, text_field: str) -> str:
    if text_field:
        v = obj.get(text_field)
        if v:
            return str(v).strip()
    for key in TEXT_FALLBACKS:
        v = obj.get(key)
        if v:
            return str(v).strip()
    return ""


def _clean_document_text(document_id: str, text: str) -> str:
    """Remove the synthetic document identifier exposed by natural_text."""
    prefix = f"{document_id} is "
    if text.startswith(prefix):
        return "This is " + text[len(prefix):]
    return text


def load_corpus(path: Path, text_field: str):
    """Return (docid_list, id2idx, attributes_list, text_by_id)."""
    docids: List[str] = []
    id2idx: Dict[str, int] = {}
    attrs_list: List[dict] = []
    text_by_id: Dict[str, str] = {}
    with path.open() as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            o = json.loads(line)
            did = _row_id(o)
            if did is None:
                continue
            id2idx[did] = len(docids)
            docids.append(did)
            attrs_list.append(o.get("attributes", {}) or {})
            text_by_id[did] = _clean_document_text(did, _row_text(o, text_field))
    return docids, id2idx, attrs_list, text_by_id


def build_vocab_and_masks(attrs_list: List[dict]):
    """Build per-category value vocab and the (N, NC) doc bitmask matrix."""
    cat_vals: Dict[str, Dict[str, int]] = defaultdict(dict)
    for attrs in attrs_list:
        for c, vs in attrs.items():
            d = cat_vals[c]
            for v in vs:
                if v not in d:
                    d[v] = len(d)
    cats = sorted(cat_vals)
    cat_idx = {c: i for i, c in enumerate(cats)}
    nc = len(cats)
    n = len(attrs_list)
    dm = np.zeros((n, nc), dtype=np.int64)
    for i, attrs in enumerate(attrs_list):
        for c, vs in attrs.items():
            m = 0
            vocab = cat_vals[c]
            for v in vs:
                m |= (1 << vocab[v])
            dm[i, cat_idx[c]] = m
    return cat_vals, cat_idx, dm


def query_mask(constraints: dict, cat_vals, cat_idx):
    """Return list of (category_index, acceptable_bitmask) for a query."""
    out = []
    for c, accept in constraints.items():
        if c not in cat_idx:
            continue
        vocab = cat_vals.get(c, {})
        m = 0
        for v in accept:
            if v in vocab:
                m |= (1 << vocab[v])
        out.append((cat_idx[c], m))
    return out


def load_qrels_positives(path: Path) -> Dict[str, set]:
    pos: Dict[str, set] = defaultdict(set)
    with path.open() as f:
        for line in f:
            p = line.split()
            if len(p) < 3:
                continue
            qid, did, score = p[0], p[1], float(p[2])
            if score > 0:
                pos[qid].add(did)
    return pos


def write_jsonl(path: Path, rows) -> None:
    temporary = path.with_suffix(path.suffix + ".tmp")
    with temporary.open("w") as f:
        for row in rows:
            json.dump(row, f)
            f.write("\n")
    temporary.replace(path)


def _draw_distinct(rng: np.random.Generator, pool: np.ndarray, k: int, used: set) -> List[int]:
    """Draw up to k distinct indices from pool that are not already in ``used``."""
    if k <= 0 or pool.size == 0:
        return []
    available = [index for index in pool.tolist() if index not in used]
    if len(available) <= k:
        rng.shuffle(available)
        used.update(available)
        return available
    chosen: List[int] = []
    # Oversample candidate positions then filter; refill if short.
    tries = 0
    while len(chosen) < k and tries < 20:
        need = k - len(chosen)
        cand = pool[rng.integers(0, pool.size, size=min(need * 4, pool.size))]
        for gi in cand.tolist():
            if gi in used:
                continue
            used.add(gi)
            chosen.append(gi)
            if len(chosen) >= k:
                break
        tries += 1
    return chosen


def parse_args() -> argparse.Namespace:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--queries", type=Path, required=True)
    ap.add_argument("--corpus", type=Path, required=True)
    ap.add_argument("--qrels", type=Path, required=True)
    ap.add_argument("--output", type=Path, required=True)
    ap.add_argument("--text-field", default="natural_text")
    ap.add_argument("--n-ways", type=int, default=32)
    ap.add_argument("--num-positives", type=int, default=2)
    ap.add_argument("--samples-per-query", type=int, default=1)
    ap.add_argument("--neg-g1", type=int, default=18, help="g-1 hard negatives per row.")
    ap.add_argument("--neg-g2", type=int, default=6, help="g-2 hard negatives per row.")
    ap.add_argument("--neg-g3", type=int, default=3, help="g-3 hard negatives per row.")
    ap.add_argument("--neg-random", type=int, default=3, help="random-easy negatives per row.")
    ap.add_argument("--instruction", default=DEFAULT_INSTRUCTION)
    ap.add_argument("--seed", type=int, default=42)
    return ap.parse_args()


def main() -> None:
    args = parse_args()
    t0 = time.time()
    rng = np.random.default_rng(args.seed)
    pyrng = random.Random(args.seed)

    if args.num_positives < 1:
        raise ValueError("--num-positives must be positive.")
    n_neg = args.n_ways - args.num_positives
    comp = [args.neg_g1, args.neg_g2, args.neg_g3, args.neg_random]
    if any(value < 0 for value in comp):
        raise ValueError(f"negative bucket sizes must be nonnegative: {comp}")
    if sum(comp) != n_neg:
        raise ValueError(
            f"neg composition {comp} sums to {sum(comp)} but "
            f"n_ways-num_positives={n_neg}. Adjust --neg-* or --n-ways."
        )

    print(f"[hardneg] loading corpus {args.corpus} ...", flush=True)
    docids, id2idx, attrs_list, text_by_id = load_corpus(args.corpus, args.text_field)
    cat_vals, cat_idx, dm = build_vocab_and_masks(attrs_list)
    n_docs = len(docids)
    print(f"[hardneg] docs={n_docs} categories={len(cat_idx)} ({time.time()-t0:.1f}s)", flush=True)

    qpos = load_qrels_positives(args.qrels)

    queries = []
    with args.queries.open() as f:
        for line in f:
            line = line.strip()
            if line:
                queries.append(json.loads(line))

    out_dir = args.output
    out_dir.mkdir(parents=True, exist_ok=True)

    # queries.jsonl (plain) + queries_instruct.jsonl (Qwen)
    q_plain, q_instruct = [], []
    for q in queries:
        qid = _row_id(q)
        txt = _row_text(q, args.text_field)
        if qid is None or not txt:
            continue
        q_plain.append({"query_id": qid, "text": txt})
        q_instruct.append({"query_id": qid, "text": args.instruction + txt})
    write_jsonl(out_dir / "queries.jsonl", q_plain)
    write_jsonl(out_dir / "queries_instruct.jsonl", q_instruct)

    # full corpus.jsonl
    write_jsonl(
        out_dir / "corpus.jsonl",
        (
            {
                "document_id": did,
                "text": text_by_id[did],
                "natural_text": text_by_id[did],
            }
            for did in docids
        ),
    )

    train_rows = []
    level_totals = defaultdict(int)
    pool_sizes = defaultdict(list)
    skipped_no_pos = 0
    n_by_g = defaultdict(int)

    for q in queries:
        qid = _row_id(q)
        if qid is None:
            skipped_no_pos += 1
            continue
        constraints = q.get("constraints", {}) or {}
        qm = query_mask(constraints, cat_vals, cat_idx)
        g = len(qm)
        positives = sorted(qpos.get(qid, ()))
        if len(positives) < args.num_positives or g < 3:
            skipped_no_pos += 1
            continue
        n_by_g[g] += 1
        pos_idx = np.array([id2idx[d] for d in positives if d in id2idx], dtype=np.int64)
        if pos_idx.size == 0:
            skipped_no_pos += 1
            continue

        # satisfied-category count per doc
        sat = np.zeros(n_docs, dtype=np.int32)
        for ci, m in qm:
            if m:
                sat += ((dm[:, ci] & m) != 0).astype(np.int32)

        present_all = np.ones(n_docs, dtype=bool)
        for ci, _ in qm:
            present_all &= dm[:, ci] != 0
        pool_g1 = np.where((sat == g - 1) & present_all)[0]
        pool_g2 = np.where(sat == g - 2)[0]
        pool_g3 = np.where(sat == g - 3)[0]
        pool_rand = np.where(sat < g)[0]  # all non-positives (easy contrast + fallback)
        pool_sizes["g1"].append(pool_g1.size)
        pool_sizes["g2"].append(pool_g2.size)
        pool_sizes["g3"].append(pool_g3.size)

        levels = [(pool_g1, args.neg_g1, "g1"),
                  (pool_g2, args.neg_g2, "g2"),
                  (pool_g3, args.neg_g3, "g3"),
                  (pool_rand, args.neg_random, "rand")]
        positive_indices = pos_idx.tolist()
        seen_negative_combinations = set()

        for sample_index in range(args.samples_per_query):
            start = sample_index * args.num_positives
            pos_docs = [
                positive_indices[(start + offset) % len(positive_indices)]
                for offset in range(args.num_positives)
            ]
            for _ in range(100):
                used = set(pos_docs)
                negs: List[int] = []
                row_level_totals = defaultdict(int)
                for pool, k, name in levels:
                    got = _draw_distinct(rng, pool, k, used)
                    negs.extend(got)
                    row_level_totals[name] += len(got)
                deficit = n_neg - len(negs)
                if deficit > 0:
                    got = _draw_distinct(rng, pool_rand, deficit, used)
                    negs.extend(got)
                    row_level_totals["fill"] += len(got)
                if len(negs) < n_neg:
                    raise RuntimeError(
                        f"Query {qid} has only {len(negs)} distinct negatives; "
                        f"{n_neg} are required."
                    )
                combination = tuple(sorted(negs[:n_neg]))
                if combination not in seen_negative_combinations:
                    seen_negative_combinations.add(combination)
                    for name, count in row_level_totals.items():
                        level_totals[name] += count
                    break
            else:
                raise RuntimeError(
                    f"Could not generate {args.samples_per_query} unique negative "
                    f"combinations for query {qid}."
                )
            doc_ids = [docids[i] for i in pos_docs]
            doc_ids.extend(docids[i] for i in negs[:n_neg])
            if len(doc_ids) != len(set(doc_ids)):
                raise RuntimeError(f"Duplicate candidate generated for query {qid}.")
            scores = [1.0] * args.num_positives + [0.0] * n_neg
            train_rows.append({"query_id": qid, "document_ids": doc_ids, "scores": scores})

    pyrng.shuffle(train_rows)
    write_jsonl(out_dir / "train.jsonl", train_rows)

    def _st(xs):
        a = np.array(xs) if xs else np.array([0])
        return f"min={a.min()} median={int(np.median(a))} mean={a.mean():.0f} max={a.max()} zero={int((a==0).sum())}"

    total_negs = sum(level_totals.values())
    print(f"[hardneg] train_queries={len(queries)-skipped_no_pos} skipped={skipped_no_pos} "
          f"g_hist={dict(sorted(n_by_g.items()))}")
    print(
        f"[hardneg] rows={len(train_rows)} n_ways={args.n_ways} "
        f"({args.num_positives} pos + {n_neg} neg)"
    )
    print(f"[hardneg] pool sizes: g1[{_st(pool_sizes['g1'])}] g2[{_st(pool_sizes['g2'])}] g3[{_st(pool_sizes['g3'])}]")
    if total_negs:
        print("[hardneg] realized neg composition (fraction): " +
              ", ".join(f"{k}={v/total_negs:.2f}" for k, v in sorted(level_totals.items())))
    print(f"[hardneg] wrote {out_dir}  ({time.time()-t0:.1f}s)")


if __name__ == "__main__":
    main()
