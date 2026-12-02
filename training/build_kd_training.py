#!/usr/bin/env python3
# Copyright (c) Microsoft Corporation.
# Licensed under the MIT license.
"""Build KD-format training files for the ANDOR dataset.

Given a queries JSONL, corpus JSONL, and a (graded) qrels TSV, this writes
``queries.jsonl``, ``corpus.jsonl``,
and ``train.jsonl`` in PyLate's KD layout (consumed by both the ColBERT and Qwen
fine-tuning scripts in this folder).

Output schema:
  queries.jsonl : {"query_id": <id>, "text": <text>}
  corpus.jsonl  : {"document_id": <id>, "text": <text>}
  train.jsonl   : {"query_id": <id>, "document_ids": [pos..., neg...],
                   "scores": [pos_grade..., 0.0...]}

The ANDOR dataset has NO plain ``text`` field, so pick which field
to embed with ``--text-field`` (default ``natural_text``; also ``structured_text``
or ``compact_text``). The chosen field is written out as ``text`` so the fine-tuning
collators work unchanged. Qrels are graded (grade 1/2); the positive grade is
used verbatim as the KD target score, negatives get 0.0.
"""

from __future__ import annotations

import argparse
import json
import random
from pathlib import Path
from typing import Dict, Iterable, List, Tuple


ID_KEYS = ("id", "_id", "query_id", "document_id")
# Fallback order when --text-field is empty or missing on a row.
TEXT_FALLBACKS = ("text", "natural_text", "structured_text", "compact_text")


def _row_id(obj: dict) -> str | None:
    for key in ID_KEYS:
        if key in obj and obj[key] is not None:
            return str(obj[key])
    return None


def _row_text(obj: dict, text_field: str) -> str:
    if text_field:
        value = obj.get(text_field)
        if value:
            return str(value).strip()
    # Fallback (also used when the requested field is absent on a given row).
    for key in TEXT_FALLBACKS:
        value = obj.get(key)
        if value:
            return str(value).strip()
    return ""


def load_jsonl(path: Path, text_field: str) -> Dict[str, str]:
    data: Dict[str, str] = {}
    with path.open() as handle:
        for line in handle:
            line = line.strip()
            if not line:
                continue
            obj = json.loads(line)
            identifier = _row_id(obj)
            text = _row_text(obj, text_field)
            if not identifier or not text:
                continue
            data[identifier] = text
    return data


def write_jsonl(path: Path, rows: Iterable[dict]) -> None:
    with path.open("w") as handle:
        for row in rows:
            json.dump(row, handle)
            handle.write("\n")


def load_qrels(path: Path) -> Dict[str, List[Tuple[str, float]]]:
    qrels: Dict[str, List[Tuple[str, float]]] = {}
    with path.open() as handle:
        for line in handle:
            line = line.strip()
            if not line:
                continue
            parts = line.split()
            if len(parts) < 3:
                continue
            qid, did, score = parts[0], parts[1], float(parts[2])
            qrels.setdefault(qid, []).append((did, score))
    return qrels


def _sample_with_replacement(
    rng: random.Random, population: List[str], k: int
) -> List[str]:
    if k <= 0 or not population:
        return []
    if len(population) >= k:
        return rng.sample(population, k)
    return [rng.choice(population) for _ in range(k)]


def _sample_negatives(
    rng: random.Random,
    doc_pool: List[str],
    blocklist: set[str],
    k: int,
) -> List[str]:
    if k <= 0 or not doc_pool:
        return []

    available_count = len(doc_pool) - len(blocklist)
    if available_count <= 0:
        return []

    negatives: List[str] = []
    if available_count >= k:
        seen: set[str] = set()
        while len(negatives) < k:
            did = rng.choice(doc_pool)
            if did in blocklist or did in seen:
                continue
            seen.add(did)
            negatives.append(did)
        return negatives

    while len(negatives) < k:
        did = rng.choice(doc_pool)
        if did not in blocklist:
            negatives.append(did)
    return negatives


def build_train_entries(
    qrels: Dict[str, List[Tuple[str, float]]],
    all_doc_ids: List[str],
    positives_per_sample: int,
    negatives_per_sample: int,
    samples_per_query: int,
    one_sample_per_positive: bool,
    rng: random.Random,
) -> Iterable[dict]:
    doc_pool = list(all_doc_ids)

    for qid, doc_scores in qrels.items():
        positives = [(did, score) for did, score in doc_scores if score > 0]
        if not positives:
            continue

        positive_ids = [did for did, _ in positives]
        positive_scores = {did: float(score) for did, score in positives}
        neg_blocklist = set(positive_ids)

        if one_sample_per_positive:
            for did, score in positives:
                neg_ids = _sample_negatives(rng, doc_pool, neg_blocklist, negatives_per_sample)
                neg_scores = [0.0] * len(neg_ids)
                yield {
                    "query_id": qid,
                    "document_ids": [did] + neg_ids,
                    "scores": [float(score)] + neg_scores,
                }
            continue

        for _ in range(max(samples_per_query, 1)):
            pos_sample = _sample_with_replacement(
                rng,
                positive_ids,
                min(positives_per_sample, len(positives)),
            )
            unique_pos = []
            pos_scores = []
            seen = set()
            for did in pos_sample:
                if did in seen:
                    continue
                seen.add(did)
                unique_pos.append(did)
                pos_scores.append(positive_scores[did])

            neg_ids = _sample_negatives(rng, doc_pool, neg_blocklist, negatives_per_sample)
            neg_scores = [0.0] * len(neg_ids)

            yield {
                "query_id": qid,
                "document_ids": unique_pos + neg_ids,
                "scores": pos_scores + neg_scores,
            }


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--queries", type=Path, required=True, help="queries JSONL")
    parser.add_argument("--corpus", type=Path, required=True, help="corpus JSONL")
    parser.add_argument("--qrels", type=Path, required=True, help="qrels TSV (graded)")
    parser.add_argument("--output", type=Path, required=True, help="output directory")

    parser.add_argument(
        "--text-field",
        default="natural_text",
        help="JSONL field to use as the text for queries and corpus "
             "(natural_text | structured_text | compact_text). Empty falls back "
             "to text/natural_text/structured_text/compact_text in that order.",
    )
    parser.add_argument(
        "--positives-per-sample",
        type=int,
        default=2,
        help="Number of positive documents to include per training row.",
    )
    parser.add_argument(
        "--negatives-per-sample",
        type=int,
        default=30,
        help="Number of negatives to include per training row.",
    )
    parser.add_argument(
        "--samples-per-query",
        type=int,
        default=1,
        help="How many training rows to generate per query (each resampled).",
    )
    parser.add_argument(
        "--one-sample-per-positive",
        action="store_true",
        help="Generate exactly one training row per positive qrel, instead of resampling per query.",
    )
    parser.add_argument(
        "--seed",
        type=int,
        default=42,
        help="Random seed for negative sampling and positive shuffling.",
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    rng = random.Random(args.seed)

    queries = load_jsonl(args.queries, text_field=args.text_field)
    corpus = load_jsonl(args.corpus, text_field=args.text_field)
    qrels = load_qrels(args.qrels)

    output_dir = args.output
    output_dir.mkdir(parents=True, exist_ok=True)

    write_jsonl(
        output_dir / "queries.jsonl",
        ({"query_id": qid, "text": text} for qid, text in queries.items()),
    )
    write_jsonl(
        output_dir / "corpus.jsonl",
        ({"document_id": did, "text": text} for did, text in corpus.items()),
    )

    # Keep only qrels whose query and document survive text loading.
    filtered_qrels: Dict[str, List[Tuple[str, float]]] = {}
    for qid, entries in qrels.items():
        if qid not in queries:
            continue
        kept = [(did, score) for did, score in entries if did in corpus]
        if kept:
            filtered_qrels[qid] = kept

    train_entries = list(
        build_train_entries(
            filtered_qrels,
            list(corpus.keys()),
            positives_per_sample=max(args.positives_per_sample, 0),
            negatives_per_sample=max(args.negatives_per_sample, 0),
            samples_per_query=max(args.samples_per_query, 1),
            one_sample_per_positive=args.one_sample_per_positive,
            rng=rng,
        )
    )
    write_jsonl(output_dir / "train.jsonl", train_entries)

    print(
        f"[build_kd_training] text-field={args.text_field!r} | "
        f"queries={len(queries)} corpus={len(corpus)} | "
        f"train_queries={len(filtered_qrels)} train_rows={len(train_entries)} | "
        f"out={output_dir}"
    )


if __name__ == "__main__":
    main()
