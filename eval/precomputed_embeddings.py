#!/usr/bin/env python3
# Copyright (c) Microsoft Corporation.
# Licensed under the MIT license.
"""Evaluate stored single-vector embeddings with cosine similarity."""

from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F

from eval_recall import load_qrels, metrics_for, write_metrics_outputs


KS = [1, 2, 5, 10, 50, 100]


def load_embeddings(root: Path) -> tuple[list[str], np.memmap, dict]:
    assert (root / "COMPLETE").read_text() == "validated\n"
    metadata = json.loads((root / "metadata.json").read_text())
    ids = [str(json.loads(line)) for line in (root / "ids.jsonl").open()]
    assert len(ids) == metadata["rows"]
    embeddings = np.memmap(
        root / "embeddings.f32",
        dtype="<f4",
        mode="c",
        shape=(metadata["rows"], metadata["dimension"]),
    )
    return ids, embeddings, metadata


def output_complete(output: Path, rows: int) -> bool:
    if not (output / "COMPLETE").exists():
        return False
    try:
        marker = json.loads((output / "COMPLETE").read_text())
        rankings = output / "rankings.csv"
        metrics = json.loads((output / "metrics.json").read_text())
        return (
            marker == {
                "ranking_rows": rows,
                "ranking_bytes": rankings.stat().st_size,
            }
            and all(f"recall@{k}" in metrics for k in (2, 10, 100))
        )
    except (OSError, ValueError, KeyError):
        return False


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--corpus-embeddings", type=Path, required=True)
    parser.add_argument("--query-embeddings", type=Path, required=True)
    parser.add_argument("--qrels", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--device", default="cuda")
    args = parser.parse_args()

    document_ids, corpus, corpus_metadata = load_embeddings(args.corpus_embeddings)
    query_ids, queries, query_metadata = load_embeddings(args.query_embeddings)
    assert corpus_metadata["dimension"] == query_metadata["dimension"]
    qrels = load_qrels(args.qrels)
    query_indices = [index for index, query_id in enumerate(query_ids) if query_id in qrels]
    query_ids = [query_ids[index] for index in query_indices]
    queries = queries[query_indices]
    assert query_ids
    ranking_rows = 1 + len(query_ids) * len(document_ids)
    args.output.mkdir(parents=True, exist_ok=True)
    if output_complete(args.output, ranking_rows):
        print(f"Skip complete evaluation: {args.output}")
        return

    device = torch.device(args.device)
    if device.type == "cuda":
        torch.set_float32_matmul_precision("highest")
        torch.backends.cuda.matmul.allow_tf32 = False

    corpus_tensor = F.normalize(torch.from_numpy(corpus).to(device), dim=1)
    query_tensor = F.normalize(torch.from_numpy(queries).to(device), dim=1)
    with torch.inference_mode():
        scores = (query_tensor @ corpus_tensor.T).cpu().numpy()
    del corpus_tensor, query_tensor
    if device.type == "cuda":
        torch.cuda.empty_cache()
    print(f"Scored {len(query_ids)} queries x {len(document_ids)} documents")

    document_keys = np.asarray(document_ids, dtype=str)
    metric_results = []
    rankings_tmp = args.output / "rankings.csv.tmp"
    top_tmp = args.output / "top_k.jsonl.tmp"
    with (
        rankings_tmp.open("w", newline="") as ranking_file,
        top_tmp.open("w") as top_file,
    ):
        writer = csv.writer(ranking_file)
        writer.writerow(["query_id", "rank", "document_id", "score"])
        for query_index, query_id in enumerate(query_ids):
            row = scores[query_index]
            order = np.lexsort((document_keys, -row))
            writer.writerows(
                (
                    query_id,
                    rank,
                    document_ids[document_index],
                    float(row[document_index]),
                )
                for rank, document_index in enumerate(order, start=1)
            )
            top = [
                {
                    "id": document_ids[document_index],
                    "score": float(row[document_index]),
                }
                for document_index in order[: max(KS)]
            ]
            metric_results.append(top)
            top_file.write(json.dumps({"qid": query_id, "results": top}) + "\n")
            print(f"Ranked {query_index + 1}/{len(query_ids)} queries", flush=True)

    rankings_tmp.replace(args.output / "rankings.csv")
    top_tmp.replace(args.output / "top_k.jsonl")
    metrics = metrics_for(metric_results, query_ids, qrels, KS)
    write_metrics_outputs(args.output, metrics, KS, "cosine")
    (args.output / "run_config.json").write_text(
        json.dumps(
            {
                "corpus_embeddings": str(args.corpus_embeddings),
                "query_embeddings": str(args.query_embeddings),
                "qrels": str(args.qrels),
                "device": str(device),
                "scoring": "cosine",
                "ranking_depth": len(document_ids),
                "ks": KS,
            },
            indent=2,
        )
        + "\n"
    )
    rankings = args.output / "rankings.csv"
    complete_tmp = args.output / "COMPLETE.tmp"
    complete_tmp.write_text(
        json.dumps(
            {
                "ranking_rows": ranking_rows,
                "ranking_bytes": rankings.stat().st_size,
            }
        )
        + "\n"
    )
    complete_tmp.replace(args.output / "COMPLETE")
    print(
        f"Completed {args.output}: R@2={metrics['recall@2']:.4f} "
        f"R@10={metrics['recall@10']:.4f} "
        f"R@100={metrics['recall@100']:.4f}"
    )


if __name__ == "__main__":
    main()
