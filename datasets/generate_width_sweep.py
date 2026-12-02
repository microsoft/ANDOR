#!/usr/bin/env python3
# Copyright (c) Microsoft Corporation.
# Licensed under the MIT license.
"""Generate paired ANDOR train/test width sweeps over one shared corpus."""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import time
from collections import defaultdict
from pathlib import Path

import numpy as np

import facet_core as fc
import generate_andor as ga
from categories import CATEGORY_ORDER


TEST_WIDTHS = tuple(range(9))   # means 3.5 ... 11.5
TRAIN_WIDTHS = tuple(range(7))  # means 5.5 ... 11.5
SMOKE_N_DOCS = 500
SMOKE_N_TEST = 8
SMOKE_N_TRAIN = 12


def width_name(mean: float) -> str:
    return f"mean_{int(mean)}_5"


def nested_accepts(cats, base_spec, offsets, rng):
    accepts = [{} for _ in offsets]
    for category in cats:
        size = ga.sample_count(rng, base_spec)
        values = rng.permutation(ga.NUM_VALUES)
        for index, offset in enumerate(offsets):
            accepts[index][int(category)] = fc.value_indices_to_mask(
                values[: size + offset]
            )
    return accepts


def build_test_queries(rng, n_queries, shopper_names):
    suites = [[] for _ in TEST_WIDTHS]
    for index in range(n_queries):
        cats = rng.choice(
            ga.NUM_CATEGORIES,
            size=ga.sample_count(rng, (7, 9, 8.0)),
            replace=False,
        )
        accepts = nested_accepts(cats, (2, 6, 3.5), TEST_WIDTHS, rng)
        for offset, suite in zip(TEST_WIDTHS, suites):
            suite.append(
                ga.AndorQuery(
                    f"test_{index}",
                    "test",
                    width_name(3.5 + offset),
                    cats,
                    accepts[offset],
                    shopper_names[index],
                )
            )
    return suites


def build_shared_hardneg(base, widest, level, rng, cfg):
    cats = base.cats.tolist()
    missed = set(rng.choice(cats, size=level, replace=False).tolist())
    row = np.zeros(ga.NUM_CATEGORIES, dtype=np.int64)
    for category in cats:
        if category in missed:
            wrong = [
                value
                for value in range(ga.NUM_VALUES)
                if not (widest.accept[category] >> value) & 1
            ]
            count = ga.val_count_for_cat("B", rng, cfg)
            row[category] = fc.value_indices_to_mask(
                rng.choice(wrong, size=count, replace=False)
            )
        else:
            witness = rng.choice(fc.mask_to_value_indices(base.accept[category]))
            row[category] = ga._mask_with_witness(witness, "B", rng, cfg)
    ga._fill_filler(
        row,
        set(cats),
        "B",
        rng,
        ga.n_cats_for_doc(rng, cfg),
        cfg,
    )
    return row


def repair_collisions(
    row, verifier, rng, constraints=None, allowed_hit=None, max_steps=100
):
    constraints = constraints or {}
    sat = verifier.sat(row)
    for _ in range(max_steps):
        hit_mask = sat == verifier.Qg
        if allowed_hit is not None:
            hit_mask[allowed_hit] = False
        hits = np.flatnonzero(hit_mask)
        if hits.size == 0:
            return row

        query_index = int(rng.choice(hits))
        categories = np.flatnonzero(verifier.QCatMask[query_index] & row)
        rng.shuffle(categories)
        best = None
        best_hit_count = hits.size
        for category in categories:
            count = int(row[category]).bit_count()
            required, forbidden = constraints.get(int(category), (0, 0))
            available = [
                value
                for value in range(ga.NUM_VALUES)
                if not (int(verifier.QCatMask[query_index, category]) >> value) & 1
                and not (forbidden >> value) & 1
            ]
            required_available = [
                value for value in available if (required >> value) & 1
            ]
            if len(available) < count or (required and not required_available):
                continue

            old_overlap = (
                int(row[category]) & verifier.QCatMask[:, category]
            ) != 0
            for _ in range(16):
                if required:
                    witness = int(rng.choice(required_available))
                    others = [value for value in available if value != witness]
                    values = [
                        witness,
                        *rng.choice(others, size=count - 1, replace=False),
                    ]
                else:
                    values = rng.choice(available, size=count, replace=False)
                mask = fc.value_indices_to_mask(values)
                new_overlap = (mask & verifier.QCatMask[:, category]) != 0
                candidate_sat = (
                    sat
                    + new_overlap.astype(np.int8)
                    - old_overlap.astype(np.int8)
                )
                candidate_hits = candidate_sat == verifier.Qg
                if allowed_hit is not None:
                    candidate_hits[allowed_hit] = False
                candidate_hit_count = int(np.count_nonzero(candidate_hits))
                if candidate_hit_count < best_hit_count:
                    best = category, mask, candidate_sat
                    best_hit_count = candidate_hit_count
                    if candidate_hit_count == 0:
                        break
            if best_hit_count == 0:
                break
        if best is None:
            return None
        category, mask, sat = best
        row[category] = mask
    return None


def build_corpus(test_suites, rng, cfg, n_docs):
    baseline, widest = test_suites[0], test_suites[-1]
    minimum_docs = sum(
        2 + sum((24, 8, 4) if query.g < 8 else (28, 8, 4))
        for query in baseline
    )
    if n_docs < minimum_docs:
        raise ValueError(
            f"{n_docs} documents cannot hold {minimum_docs} planted positives "
            "and hard negatives"
        )
    verifier = ga.Verifier(widest)
    rows = []
    seen = set()
    positive_indices = defaultdict(list)
    hardneg_meta = {}
    hardneg_counts = {1: 0, 2: 0, 3: 0}
    quota, remainder = divmod(n_docs, 5)
    category_quotas = {
        category: quota + (category - 11 < remainder)
        for category in range(11, 16)
    }
    target_category_counts = np.concatenate(
        [
            np.repeat(category, category_quotas[category])
            for category in range(11, 16)
        ]
    )
    rng.shuffle(target_category_counts)

    def add(row):
        index = len(rows)
        rows.append(row)
        seen.add(row.tobytes())
        return index

    for owner, query in enumerate(baseline):
        target = int(target_category_counts[len(rows)])
        fixed_cfg = {**cfg, "doc_categories": (target, target, float(target))}
        constraints = {
            category: (query.accept[category], 0)
            for category in query.cats.tolist()
        }
        for _ in range(2):
            for _ in range(100):
                row = ga.build_positive(query, "B", rng, fixed_cfg)
                row = repair_collisions(
                    row, verifier, rng, constraints, allowed_hit=owner
                )
                if (
                    row is None
                    or row.tobytes() in seen
                    or not verifier.positive_ok(row, owner)
                ):
                    continue
                positive_indices[query.qid].append(add(row))
                break
            else:
                raise RuntimeError(f"could not construct positives for {query.qid}")
            target = int(target_category_counts[len(rows)])
            fixed_cfg = {**cfg, "doc_categories": (target, target, float(target))}

    for owner, (base, wide) in enumerate(zip(baseline, widest)):
        schedule = (24, 8, 4) if base.g < 8 else (28, 8, 4)
        for level, count in enumerate(schedule, 1):
            made = 0
            for _ in range(count * 100):
                target = int(target_category_counts[len(rows)])
                fixed_cfg = {
                    **cfg,
                    "doc_categories": (target, target, float(target)),
                }
                row = build_shared_hardneg(base, wide, level, rng, fixed_cfg)
                constraints = {}
                for category in base.cats.tolist():
                    if int(row[category]) & int(wide.accept[category]):
                        constraints[category] = (base.accept[category], 0)
                    else:
                        constraints[category] = (0, wide.accept[category])
                row = repair_collisions(row, verifier, rng, constraints)
                if (
                    row is None
                    or row.tobytes() in seen
                    or not verifier.satisfies_none(row)
                ):
                    continue
                actual_missed = sum(
                    not (int(row[category]) & int(wide.accept[category]))
                    for category in base.cats.tolist()
                )
                assert actual_missed == level
                hardneg_meta[add(row)] = (owner, level)
                hardneg_counts[level] += 1
                made += 1
                if made == count:
                    break
            if made != count:
                raise RuntimeError(
                    f"could not construct {base.qid} level-{level} hard negatives"
                )

    attempts = 0
    while len(rows) < n_docs and attempts < 1_000_000:
        attempts += 1
        target = int(target_category_counts[len(rows)])
        fixed_cfg = {**cfg, "doc_categories": (target, target, float(target))}
        row = repair_collisions(
            ga.build_distractor("B", rng, fixed_cfg), verifier, rng
        )
        if (
            row is None
            or row.tobytes() in seen
            or not verifier.satisfies_none(row)
        ):
            continue
        add(row)
    if len(rows) != n_docs:
        raise RuntimeError(f"constructed only {len(rows)} documents")

    permutation = rng.permutation(len(rows))
    doc_masks = np.stack([rows[index] for index in permutation]).astype(np.int32)
    old_to_new = {int(old): new for new, old in enumerate(permutation.tolist())}
    positives = {
        qid: np.array(sorted(old_to_new[index] for index in indices), dtype=np.int64)
        for qid, indices in positive_indices.items()
    }
    hardneg_meta = {
        old_to_new[index]: value for index, value in hardneg_meta.items()
    }
    return doc_masks, positives, hardneg_meta, hardneg_counts, attempts


def candidate_positive_counts(doc_masks, cats, accepts):
    first_widths = np.empty((doc_masks.shape[0], len(cats)), dtype=np.int8)
    for position, category in enumerate(cats):
        first_match = np.full(doc_masks.shape[0], len(accepts), dtype=np.int8)
        for width, accept in enumerate(accepts):
            matched = (doc_masks[:, category] & accept[category]) != 0
            first_match[(first_match == len(accepts)) & matched] = width
        first_widths[:, position] = first_match
    required_width = first_widths.max(axis=1)
    return np.array(
        [
            np.count_nonzero(required_width <= width)
            for width in range(len(accepts))
        ],
        dtype=np.int32,
    )


def build_train_queries(doc_masks, rng, n_queries, shopper_offset, shopper_names):
    quota, remainder = divmod(n_queries, 3)
    train_quotas = {
        5: quota + (remainder >= 1),
        6: quota,
        7: quota + (remainder >= 2),
    }
    selected = []
    for g, count in train_quotas.items():
        for _ in range(count):
            cats = rng.choice(ga.NUM_CATEGORIES, size=g, replace=False)
            accepts = nested_accepts(cats, (4, 8, 5.5), TRAIN_WIDTHS, rng)
            counts = candidate_positive_counts(doc_masks, cats, accepts)
            selected.append((cats, accepts, counts))
    rng.shuffle(selected)

    suites = [[] for _ in TRAIN_WIDTHS]
    expected_counts = [[] for _ in TRAIN_WIDTHS]
    for index, (cats, accepts, counts) in enumerate(selected):
        for offset, suite in zip(TRAIN_WIDTHS, suites):
            suite.append(
                ga.AndorQuery(
                    f"train_{index}",
                    "train",
                    width_name(5.5 + offset),
                    cats,
                    accepts[offset],
                    shopper_names[shopper_offset + index],
                )
            )
            expected_counts[offset].append(int(counts[offset]))
    return suites, expected_counts


def query_stats(queries, positive_counts):
    category_counts = np.array([query.g for query in queries])
    per_category = np.array(
        [
            int(query.accept[category]).bit_count()
            for query in queries
            for category in query.cats.tolist()
        ]
    )
    totals = np.array(
        [
            sum(int(query.accept[category]).bit_count() for category in query.cats)
            for query in queries
        ]
    )
    positives = np.array(positive_counts)
    return {
        "categories_per_query": {
            "min": int(category_counts.min()),
            "max": int(category_counts.max()),
            "mean": round(float(category_counts.mean()), 3),
        },
        "attributes_per_category": {
            "min": int(per_category.min()),
            "max": int(per_category.max()),
            "mean": round(float(per_category.mean()), 3),
        },
        "attributes_per_query": {
            "min": int(totals.min()),
            "max": int(totals.max()),
            "mean": round(float(totals.mean()), 3),
        },
        "positives_per_query": {
            "min": int(positives.min()),
            "max": int(positives.max()),
            "mean": round(float(positives.mean()), 3),
        },
    }


def write_queries(path, stem, queries, doc_masks, doc_ids, seed):
    path.mkdir(parents=True)
    suffix = f"_{stem}" if stem else ""
    counts = []
    with (
        (path / f"queries{suffix}.jsonl").open("w") as query_file,
        (path / f"qrels{suffix}.tsv").open("w") as qrel_file,
    ):
        for query in queries:
            facet_query = query.facet_query()
            positive_ids = fc.relevant_ids(doc_masks, facet_query)
            counts.append(int(positive_ids.size))
            grades = fc.assign_grades(
                doc_masks, doc_ids, facet_query, positive_ids, seed, 20
            )
            query_file.write(
                json.dumps(fc.query_record(facet_query, positive_ids, doc_ids)) + "\n"
            )
            for index in positive_ids:
                qrel_file.write(
                    f"{query.qid}\t{doc_ids[index]}\t{grades.get(int(index), 1)}\n"
                )
    return counts


def write_hard_negatives(path, queries, hardneg_meta, doc_masks, doc_ids):
    with path.open("w") as output:
        output.write(
            "query_id\tdoc_id\tinjected_level\tactual_missed_count\t"
            "missed_categories\tmatched_categories\n"
        )
        for doc_index in sorted(hardneg_meta):
            owner, level = hardneg_meta[doc_index]
            query = queries[owner]
            missed, matched = [], []
            for category in query.cats.tolist():
                target = (
                    matched
                    if int(doc_masks[doc_index][category])
                    & int(query.accept[category])
                    else missed
                )
                target.append(CATEGORY_ORDER[category])
            output.write(
                f"{query.qid}\t{doc_ids[doc_index]}\t{level}\t{len(missed)}\t"
                f"{','.join(missed)}\t{','.join(matched)}\n"
            )


def corpus_stats(doc_masks):
    categories = np.count_nonzero(doc_masks, axis=1)
    values = [
        int(mask).bit_count()
        for row in doc_masks
        for mask in row
        if int(mask) != 0
    ]
    return {
        "categories": {
            "min": int(categories.min()),
            "max": int(categories.max()),
            "mean": round(float(categories.mean()), 3),
            "counts": {
                str(value): int(np.count_nonzero(categories == value))
                for value in range(11, 16)
            },
        },
        "values_per_category": {
            "min": min(values),
            "max": max(values),
            "mean": round(float(np.mean(values)), 3),
        },
    }


def load_qrels(path):
    qrels = defaultdict(set)
    with path.open() as source:
        for line in source:
            query_id, doc_id, _ = line.rstrip("\n").split("\t")
            qrels[query_id].add(doc_id)
    return qrels


def validate_written(root, n_docs):
    doc_ids, rows = [], []
    with (root / "corpus" / "documents.jsonl").open() as source:
        for line in source:
            record = json.loads(line)
            doc_ids.append(record["id"])
            rows.append(fc.attributes_to_row(record["attributes"]))
    assert len(doc_ids) == len(set(doc_ids)) == n_docs
    doc_masks = np.stack(rows)

    for suite in sorted(path for path in root.iterdir() if path.name.startswith("mean_")):
        querysets = [(suite / "test" / "queries.jsonl", suite / "test" / "qrels.tsv")]
        if (suite / "train").exists():
            querysets.append(
                (
                    suite / "train" / "queries_train.jsonl",
                    suite / "train" / "qrels_train.tsv",
                )
            )
        for query_path, qrel_path in querysets:
            qrels = load_qrels(qrel_path)
            with query_path.open() as source:
                records = [json.loads(line) for line in source]
            assert len(records) == len({record["id"] for record in records})
            for record in records:
                query = fc.FacetQuery(record["id"], record["constraints"])
                relevant = {
                    doc_ids[index] for index in fc.relevant_ids(doc_masks, query)
                }
                assert relevant == qrels[record["id"]]
                assert relevant == set(record["positive_ids"])
                assert len(relevant) == record["num_positives"]
                if record["split"] == "test":
                    assert len(relevant) == 2


def generate(output, seed, limit_corpus, n_docs=50_000, n_test=1000, n_train=800):
    started = time.time()
    shopper_names = fc.load_shopper_names(limit_corpus)
    if n_test + n_train > len(shopper_names):
        raise ValueError("shopper names support at most 1,936 total queries")
    temporary = output.with_name(f"{output.name}.tmp-{os.getpid()}")
    if output.exists() or temporary.exists():
        raise FileExistsError(output if output.exists() else temporary)
    temporary.mkdir(parents=True)

    rng = np.random.default_rng(seed)
    cfg = {
        "doc_categories": (11, 15, 13.0),
        "doc_attributes": (2, 4, 3.0),
    }
    test_suites = build_test_queries(rng, n_test, shopper_names)
    doc_masks, test_positives, hardneg_meta, hardneg_counts, attempts = build_corpus(
        test_suites, rng, cfg, n_docs
    )
    train_suites, expected_train_counts = build_train_queries(
        doc_masks, rng, n_train, n_test, shopper_names
    )
    test_mean_tolerance = 0.05 if n_test >= 100 else 0.5
    train_mean_tolerance = 0.05 if n_train >= 100 else 0.5
    doc_ids = [f"d{index}" for index in range(doc_masks.shape[0])]

    corpus_dir = temporary / "corpus"
    corpus_dir.mkdir()
    with (corpus_dir / "documents.jsonl").open("w") as output_file:
        for doc_id, row in zip(doc_ids, doc_masks):
            output_file.write(
                json.dumps(fc.doc_record(doc_id, row, "document", 1, seed)) + "\n"
            )
    corpus_hash = hashlib.sha256(
        (corpus_dir / "documents.jsonl").read_bytes()
    ).hexdigest()

    suite_manifests = {}
    for offset, test_queries in zip(TEST_WIDTHS, test_suites):
        mean = 3.5 + offset
        suite_dir = temporary / width_name(mean)
        test_counts = write_queries(
            suite_dir / "test", "", test_queries, doc_masks, doc_ids, seed
        )
        assert test_counts == [2] * n_test
        assert all(
            np.array_equal(
                fc.relevant_ids(doc_masks, query.facet_query()),
                test_positives[query.qid],
            )
            for query in test_queries
        )
        write_hard_negatives(
            suite_dir / "test" / "hard_negatives.tsv",
            test_queries,
            hardneg_meta,
            doc_masks,
            doc_ids,
        )

        manifest = {
            "width_mean": mean,
            "values_per_category": [2 + offset, 6 + offset, mean],
            "corpus": "../corpus/documents.jsonl",
            "corpus_sha256": corpus_hash,
            "test": query_stats(test_queries, test_counts),
        }
        assert (
            abs(manifest["test"]["attributes_per_category"]["mean"] - mean)
            <= test_mean_tolerance
        )
        if offset >= 2:
            train_queries = train_suites[offset - 2]
            train_counts = write_queries(
                suite_dir / "train",
                "train",
                train_queries,
                doc_masks,
                doc_ids,
                seed,
            )
            assert train_counts == expected_train_counts[offset - 2]
            manifest["train"] = query_stats(train_queries, train_counts)
            assert (
                abs(manifest["train"]["attributes_per_category"]["mean"] - mean)
                <= train_mean_tolerance
            )
        with (suite_dir / "manifest.json").open("w") as output_file:
            json.dump(manifest, output_file, indent=2)
        suite_manifests[width_name(mean)] = manifest

    manifest = {
        "name": "ANDOR test length sweep",
        "seed": seed,
        "n_docs": n_docs,
        "n_test_per_width": n_test,
        "n_train_per_width": n_train,
        "document_controls": {
            "categories": [11, 15, 13.0],
            "values_per_category": [2, 4, 3.0],
        },
        "test_widths": [3.5 + offset for offset in TEST_WIDTHS],
        "train_widths": [5.5 + offset for offset in TRAIN_WIDTHS],
        "paired_query_skeletons": True,
        "nested_accepted_values": True,
        "shared_test_positive_documents": True,
        "test_positives_per_query": 2,
        "train_selection": (
            f"{n_train} unbiased queries balanced across 5/6/7 categories; "
            "the same skeletons are reused at every wider setting."
        ),
        "corpus_sha256": corpus_hash,
        "corpus_stats": corpus_stats(doc_masks),
        "hardneg_by_level": hardneg_counts,
        "distractor_attempts": attempts,
        "suites": suite_manifests,
        "generation_seconds_before_validation": round(time.time() - started, 1),
    }
    quota, remainder = divmod(n_docs, 5)
    expected_category_counts = {
        str(category): quota + (category - 11 < remainder)
        for category in range(11, 16)
    }
    assert manifest["corpus_stats"]["categories"] == {
        "min": 11,
        "max": 15,
        "mean": round(
            sum(
                category * count
                for category, count in zip(
                    range(11, 16), expected_category_counts.values()
                )
            )
            / n_docs,
            3,
        ),
        "counts": expected_category_counts,
    }
    with (temporary / "manifest.json").open("w") as output_file:
        json.dump(manifest, output_file, indent=2)

    validate_written(temporary, n_docs)
    (temporary / "COMPLETE").write_text("validated\n")
    os.replace(temporary, output)
    print(f"Wrote and validated {output} in {time.time() - started:.1f}s")


def main():
    repository = Path(__file__).resolve().parents[1]
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--limit-corpus", type=Path, required=True,
        help="Local released full LIMIT corpus JSONL used only for shopper-name components.",
    )
    parser.add_argument(
        "--out",
        type=Path,
        default=None,
    )
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument(
        "--smoke",
        action="store_true",
        help="Generate a 500-document production-shaped local smoke dataset.",
    )
    args = parser.parse_args()
    if args.out is None:
        name = "test_length_sweep_smoke" if args.smoke else "test_length_sweep"
        args.out = repository / "results" / "output_andor" / name
    sizes = (
        (SMOKE_N_DOCS, SMOKE_N_TEST, SMOKE_N_TRAIN)
        if args.smoke
        else (50_000, 1000, 800)
    )
    generate(args.out.resolve(), args.seed, args.limit_corpus, *sizes)


if __name__ == "__main__":
    main()
