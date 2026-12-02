# Copyright (c) Microsoft Corporation.
# Licensed under the MIT license.
"""Shared per-rank ranking IO and full-ranking CSV merge."""

from __future__ import annotations

import csv
import json
from pathlib import Path

import numpy as np


def write_rank_results_from_scores(
    path: Path,
    query_ids: list[str],
    document_ids: list[str],
    scores: np.ndarray,
    ranking_depth: int,
) -> None:
    """Sort one score row at a time and write ordered per-query rank results."""
    path.parent.mkdir(parents=True, exist_ok=True)
    if scores.shape != (len(query_ids), len(document_ids)):
        raise ValueError(
            f"Score shape {scores.shape} does not match "
            f"{len(query_ids)} queries x {len(document_ids)} documents"
        )
    document_keys = np.asarray(document_ids, dtype=str)
    with path.open("w", encoding="utf-8") as handle:
        for query_index, qid in enumerate(query_ids):
            row = np.asarray(scores[query_index], dtype=np.float32)
            order = np.lexsort((document_keys, -row))[:ranking_depth]
            results = [
                {"id": document_ids[index], "score": float(row[index])}
                for index in order.tolist()
            ]
            handle.write(json.dumps({"qid": qid, "results": results}) + "\n")


def merge_rank_results_to_csv(
    paths: list[Path],
    query_ids: list[str],
    ranking_depth: int,
    metric_depth: int,
    output_dir: Path,
) -> list[list[dict]]:
    """Merge one query at a time, writing complete rankings without retaining them."""
    handles = [path.open("r", encoding="utf-8") for path in paths]
    metric_results: list[list[dict]] = []
    rankings_tmp = output_dir / "rankings.csv.tmp"
    top_tmp = output_dir / "top_k.jsonl.tmp"
    try:
        with (
            rankings_tmp.open("w", encoding="utf-8", newline="") as csv_handle,
            top_tmp.open("w", encoding="utf-8") as top_handle,
        ):
            writer = csv.writer(csv_handle)
            writer.writerow(["query_id", "rank", "document_id", "score"])
            for expected_qid in query_ids:
                by_doc: dict[str, dict] = {}
                for handle in handles:
                    line = handle.readline()
                    if not line:
                        raise ValueError(
                            f"Missing rank results for query {expected_qid}"
                        )
                    row = json.loads(line)
                    qid = str(row["qid"])
                    if qid != expected_qid:
                        raise ValueError(
                            f"Expected query {expected_qid}, found {qid}"
                        )
                    for item in row["results"]:
                        did = str(item["id"])
                        score = float(item["score"])
                        if did not in by_doc or score > by_doc[did]["score"]:
                            by_doc[did] = {"id": did, "score": score}

                ranked_all = sorted(
                    by_doc.values(),
                    key=lambda item: (-item["score"], item["id"]),
                )
                if len(ranked_all) < ranking_depth:
                    raise ValueError(
                        f"Query {expected_qid} has only {len(ranked_all)} unique "
                        f"documents for requested depth {ranking_depth}"
                    )
                ranked = ranked_all[:ranking_depth]
                for rank, item in enumerate(ranked, start=1):
                    writer.writerow(
                        [expected_qid, rank, item["id"], item["score"]]
                    )
                top = ranked[:metric_depth]
                metric_results.append(top)
                top_handle.write(
                    json.dumps({"qid": expected_qid, "results": top}) + "\n"
                )
    except Exception:
        rankings_tmp.unlink(missing_ok=True)
        top_tmp.unlink(missing_ok=True)
        raise
    finally:
        for handle in handles:
            handle.close()

    rankings_tmp.replace(output_dir / "rankings.csv")
    top_tmp.replace(output_dir / "top_k.jsonl")
    for path in paths:
        path.unlink()
    return metric_results


def merge_rank_results_for_metrics(
    paths: list[Path],
    query_ids: list[str],
    metric_depth: int,
) -> list[list[dict]]:
    """Merge rank shards in memory and retain only the metric cutoff."""
    handles = [path.open("r", encoding="utf-8") for path in paths]
    metric_results: list[list[dict]] = []
    try:
        for expected_qid in query_ids:
            by_doc: dict[str, dict] = {}
            for handle in handles:
                line = handle.readline()
                if not line:
                    raise ValueError(
                        f"Missing rank results for query {expected_qid}"
                    )
                row = json.loads(line)
                qid = str(row["qid"])
                if qid != expected_qid:
                    raise ValueError(
                        f"Expected query {expected_qid}, found {qid}"
                    )
                for item in row["results"]:
                    did = str(item["id"])
                    score = float(item["score"])
                    if did not in by_doc or score > by_doc[did]["score"]:
                        by_doc[did] = {"id": did, "score": score}

            metric_results.append(
                sorted(
                    by_doc.values(),
                    key=lambda item: (-item["score"], item["id"]),
                )[:metric_depth]
            )
    finally:
        for handle in handles:
            handle.close()

    for path in paths:
        path.unlink()
    return metric_results
