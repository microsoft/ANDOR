#!/usr/bin/env python3
"""One-stop distributed streaming retrieval evaluator for ANDOR.

Computes recall@k, nDCG@k (graded), and MRR at the largest requested
cutoff for both single-vector and multi-vector retrievers.

A single eval pipeline that supports both scoring regimes without ever writing
embeddings to disk:

  * ``dense``   -> single-vector dot-product (cosine when normalized).
                   Backend: SentenceTransformer (e.g. Qwen3-Embedding, Jina v5).
  * ``colbert`` -> multi-vector late-interaction MaxSim.
                   Backend: pylate ``models.ColBERT`` (e.g. GTE-ModernColBERT).
  * ``jina_v4_sv`` -> official normalized 2048-D mean-pooled output.
  * ``jina_v4_mv`` -> official normalized 128-D token output with MaxSim.
  * ``jina_mv`` -> generic multi-vector MaxSim over a single-vector model's raw
                   token embeddings (research probe; not an official Jina mode).
                   Backend: SentenceTransformer token embeddings + attention mask.

The corpus is sharded round-robin across ranks and streamed in chunks. Document
embeddings are discarded after scoring; each rank stores its query-by-document
scores in a temporary float32 memmap, sorts them, and merges the rank-local
orders. Final rankings are saved only when requested.

Launch (8 GPUs):
    torchrun --nproc_per_node=8 eval_recall.py \\
        --encoder dense --model Qwen/Qwen3-Embedding-0.6B \\
        --queries q.jsonl --corpus c.jsonl --qrels qrels/dev.tsv \\
        --output /tmp/eval

Dataset contract (BEIR-style):
    --queries / --corpus : JSONL rows with an id (``id``/``_id``/``query_id``/
                           ``document_id``), ``text`` and optional ``title``.
                           For the ANDOR dataset (which has no plain
                           ``text`` field) pass ``--text-field natural_text`` (or
                           ``structured_text`` / ``compact_text``).
    --qrels              : TSV of ``query-id <tab> corpus-id <tab> grade``.
                           ``grade > 0`` == relevant (recall/MRR); the integer
                           grade is used directly for graded nDCG.
"""

from __future__ import annotations

import argparse
import csv
import datetime
import json
import math
import os
import random
import sys
from pathlib import Path

import numpy as np
import torch
import torch.distributed as dist
import torch.nn.functional as F

from ranking_io import (
    merge_rank_results_for_metrics,
    merge_rank_results_to_csv,
    write_rank_results_from_scores,
)


# ---------------------------------------------------------------------------
# JSONL / qrels readers
# ---------------------------------------------------------------------------


def row_id(row: dict) -> str:
    for key in ("id", "_id", "query_id", "document_id"):
        if key in row:
            return str(row[key])
    raise KeyError(f"No id-like key in row: {row.keys()}")


def row_text(row: dict, text_field: str = "") -> str:
    """Return the text to embed.

    If ``text_field`` is given and present in the row, use it verbatim (this is
    how the ANDOR dataset selects ``natural_text`` /
    ``structured_text`` / ``compact_text``). Otherwise fall back to the BEIR
    convention of ``title`` + ``text``.
    """
    if text_field:
        if text_field not in row:
            raise KeyError(
                f"--text-field {text_field!r} not found in row keys {list(row.keys())}"
            )
        return str(row[text_field]).strip()
    title = str(row.get("title", "")).strip()
    text = str(row.get("text", "")).strip()
    return f"{title} {text}".strip() if title else text


def load_queries(path: Path, text_field: str = "") -> dict[str, str]:
    queries: dict[str, str] = {}
    with path.open("r", encoding="utf-8") as handle:
        for line in handle:
            if not line.strip():
                continue
            row = json.loads(line)
            queries[row_id(row)] = row_text(row, text_field)
    return queries


def load_qrels(path: Path) -> dict[str, dict[str, float]]:
    """Return graded qrels: ``{qid: {did: grade}}`` for grade > 0.

    The graded relevance is kept (not collapsed to a binary set) so that nDCG can
    use the dataset's integer grades. Recall/MRR treat any grade > 0 as relevant.
    """
    qrels: dict[str, dict[str, float]] = {}
    with path.open("r", encoding="utf-8") as handle:
        for line_num, line in enumerate(handle, start=1):
            if not line.strip():
                continue
            parts = line.split()
            if len(parts) < 3:
                raise ValueError(f"Bad qrels line {line_num} in {path}: {line!r}")
            qid, did, score = parts[0], parts[1], float(parts[2])
            if score > 0:
                qrels.setdefault(str(qid), {})[str(did)] = score
    return qrels


def iter_corpus_shard(path: Path, chunk_size: int, rank: int, world_size: int,
                      text_field: str = ""):
    """Yield (ids, texts) chunks for this rank's round-robin slice of the corpus."""
    ids: list[str] = []
    texts: list[str] = []
    doc_index = 0
    with path.open("r", encoding="utf-8") as handle:
        for line in handle:
            if not line.strip():
                continue
            row = json.loads(line)
            if doc_index % world_size == rank:
                ids.append(row_id(row))
                texts.append(row_text(row, text_field))
                if len(ids) >= chunk_size:
                    yield ids, texts
                    ids, texts = [], []
            doc_index += 1
    if ids:
        yield ids, texts


def corpus_size(path: Path) -> int:
    with path.open("r", encoding="utf-8") as handle:
        return sum(1 for line in handle if line.strip())


# ---------------------------------------------------------------------------
# Distributed setup
# ---------------------------------------------------------------------------


def init_distributed() -> tuple[int, int, int]:
    rank = int(os.environ.get("RANK", "0"))
    world_size = int(os.environ.get("WORLD_SIZE", "1"))
    local_rank = int(os.environ.get("LOCAL_RANK", "0"))
    if world_size > 1 and not dist.is_initialized():
        backend = "nccl" if torch.cuda.is_available() else "gloo"
        dist.init_process_group(backend=backend, timeout=datetime.timedelta(seconds=1800))
    return rank, world_size, local_rank


def barrier(world_size: int) -> None:
    if world_size > 1:
        dist.barrier()


def destroy_distributed(world_size: int) -> None:
    if world_size > 1 and dist.is_initialized():
        dist.destroy_process_group()


def set_seed(seed: int) -> None:
    """Seed RNGs for reproducibility (top-K is already deterministic; belt-and-suspenders)."""
    if not seed:
        return
    random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
    np.random.seed(seed)


def device_for(local_rank: int, max_gpu_memory_gb: float = 0.0) -> str:
    if torch.cuda.is_available():
        torch.cuda.set_device(local_rank)
        if max_gpu_memory_gb and max_gpu_memory_gb > 0:
            total_bytes = torch.cuda.get_device_properties(local_rank).total_memory
            cap_bytes = max_gpu_memory_gb * (1024 ** 3)
            fraction = min(1.0, cap_bytes / total_bytes)
            torch.cuda.set_per_process_memory_fraction(fraction, local_rank)
        return f"cuda:{local_rank}"
    return "cpu"


def score_dtype(name: str, device: str) -> torch.dtype:
    if not device.startswith("cuda"):
        return torch.float32
    if name == "fp16":
        return torch.float16
    if name == "bf16":
        return torch.bfloat16
    return torch.float32


# ---------------------------------------------------------------------------
# Encoders (queries fully in memory; docs streamed chunk-by-chunk)
# ---------------------------------------------------------------------------


def encode_dense(model, texts: list[str], *, batch_size: int, max_length: int,
                 normalize: bool, device: str, prefix: str = "") -> torch.Tensor:
    """Single-vector dense encoding -> (N, D) tensor on ``device``."""
    if prefix:
        texts = [f"{prefix}{text}" for text in texts]
    if max_length:
        model.max_seq_length = max_length
    with torch.inference_mode():
        embeddings = model.encode(
            texts,
            batch_size=batch_size,
            convert_to_numpy=False,
            convert_to_tensor=True,
            normalize_embeddings=normalize,
            show_progress_bar=False,
            device=device,
        )
    return embeddings.to(device=device)


def encode_colbert(model, texts: list[str], *, is_query: bool, batch_size: int,
                   device: str) -> list[torch.Tensor]:
    """pylate ColBERT multi-vector encoding -> list of (T, D) tensors."""
    with torch.inference_mode():
        embeddings = model.encode(
            texts,
            is_query=is_query,
            batch_size=batch_size,
            show_progress_bar=False,
            convert_to_numpy=False,
            device=device,
        )
    return [emb if torch.is_tensor(emb) else torch.as_tensor(emb) for emb in embeddings]


def encode_jina_mv(model, texts: list[str], *, batch_size: int, max_length: int,
                   normalize: bool, device: str, prefix: str = "") -> list[torch.Tensor]:
    """SentenceTransformer raw token embeddings -> list of (T_real, D) CPU tensors."""
    if prefix:
        texts = [f"{prefix}{text}" for text in texts]
    if max_length:
        model.max_seq_length = max_length
    out: list[torch.Tensor] = []
    batch_size = max(batch_size, 1)
    for start in range(0, len(texts), batch_size):
        features = model.tokenize(texts[start : start + batch_size])
        features = {
            key: value.to(device) if torch.is_tensor(value) else value
            for key, value in features.items()
        }
        with torch.inference_mode():
            output = model(features)
        if "token_embeddings" not in output or "attention_mask" not in output:
            raise KeyError("Jina/SentenceTransformer output must contain token_embeddings and attention_mask.")
        token_embeddings = output["token_embeddings"]
        if normalize:
            token_embeddings = F.normalize(token_embeddings.float(), p=2, dim=-1)
        else:
            token_embeddings = token_embeddings.float()
        mask = output["attention_mask"].to(dtype=torch.bool)
        for row, row_mask in zip(token_embeddings, mask):
            out.append(row[row_mask].detach().cpu())
    return out


def encode_jina_v4(model, texts: list[str], *, is_query: bool, batch_size: int,
                   max_length: int, multivector: bool,
                   task: str = "retrieval"):
    """Official jina-embeddings-v4 single- or multi-vector encoding.

    The model applies the retrieval adapter, Query:/Passage: prefixes, mean
    pooling for 2048-D SV output, and the 128-D projector for MV output.
    """
    prompt_name = "query" if is_query else "passage"
    with torch.inference_mode():
        embeddings = model.encode_text(
            texts=texts,
            task=task,
            prompt_name=prompt_name,
            max_length=max_length if max_length else 32768,
            batch_size=max(batch_size, 1),
            return_multivector=multivector,
        )
    if torch.is_tensor(embeddings):
        return embeddings
    embeddings = [emb if torch.is_tensor(emb) else torch.as_tensor(emb) for emb in embeddings]
    return embeddings if multivector else torch.stack(embeddings)


# ---------------------------------------------------------------------------
# Scoring helpers
# ---------------------------------------------------------------------------


def pad_embeddings(embeddings: list[torch.Tensor], dtype: torch.dtype,
                   device: str) -> tuple[torch.Tensor, torch.Tensor]:
    if not embeddings:
        raise ValueError("Cannot pad an empty embedding batch.")
    dim = int(embeddings[0].shape[-1])
    lengths = [int(emb.shape[0]) for emb in embeddings]
    max_len = max(max(lengths), 1)
    padded = torch.zeros((len(embeddings), max_len, dim), dtype=dtype, device=device)
    mask = torch.zeros((len(embeddings), max_len), dtype=torch.bool, device=device)
    for i, emb in enumerate(embeddings):
        length = lengths[i]
        if length == 0:
            continue
        padded[i, :length] = emb.to(device=device, dtype=dtype)
        mask[i, :length] = True
    return padded, mask


def maxsim_scores(q_padded: torch.Tensor, q_mask: torch.Tensor,
                  doc_embeddings: list[torch.Tensor], dtype: torch.dtype,
                  device: str) -> torch.Tensor:
    """Late-interaction MaxSim: sum over query tokens of max over doc tokens."""
    d_padded, d_mask = pad_embeddings(doc_embeddings, dtype=dtype, device=device)

    q_len = q_padded.shape[1]
    d_len = d_padded.shape[1]
    num_queries = q_padded.shape[0]
    num_docs = d_padded.shape[0]

    # intermediate scores size limit (32M elements) to prevent Out-of-Memory
    max_elements = 33554432
    tile_q = 64
    tile_b = 512

    if num_queries * num_docs * q_len * d_len <= max_elements:
        scores = torch.einsum("qld,bmd->qblm", q_padded, d_padded)
        scores = scores.masked_fill(~d_mask.unsqueeze(0).unsqueeze(2), -torch.inf)
        token_scores = scores.max(dim=-1).values
        token_scores = token_scores.masked_fill(~q_mask.unsqueeze(1), 0.0)
        return token_scores.sum(dim=-1)

    out_scores = torch.zeros((num_queries, num_docs), dtype=dtype, device=device)
    for q_start in range(0, num_queries, tile_q):
        q_end = min(q_start + tile_q, num_queries)
        q_sub = q_padded[q_start:q_end]
        q_mask_sub = q_mask[q_start:q_end]

        for b_start in range(0, num_docs, tile_b):
            b_end = min(b_start + tile_b, num_docs)
            d_sub = d_padded[b_start:b_end]
            d_mask_sub = d_mask[b_start:b_end]

            sub_scores = torch.einsum("qld,bmd->qblm", q_sub, d_sub)
            sub_scores = sub_scores.masked_fill(~d_mask_sub.unsqueeze(0).unsqueeze(2), -torch.inf)
            sub_token_scores = sub_scores.max(dim=-1).values
            sub_token_scores = sub_token_scores.masked_fill(~q_mask_sub.unsqueeze(1), 0.0)
            out_scores[q_start:q_end, b_start:b_end] = sub_token_scores.sum(dim=-1)

    return out_scores


# ---------------------------------------------------------------------------
# Metrics
# ---------------------------------------------------------------------------

def _dcg(gains: list[float]) -> float:
    """Discounted cumulative gain with linear gain and log2(rank+1) discount.

    Matches the sentence-transformers InformationRetrievalEvaluator convention
    (``gain / log2(i + 2)`` for 0-based rank ``i``), but uses the graded relevance
    value as the gain instead of a binary hit indicator.
    """
    return sum(g / math.log2(i + 2) for i, g in enumerate(gains) if g > 0)


def metrics_for(results: list[list[dict]], query_ids: list[str],
                qrels: dict[str, dict[str, float]], ks: list[int]) -> dict:
    recall_sums = {k: 0.0 for k in ks}
    ndcg_sums = {k: 0.0 for k in ks}
    mrr_sum = 0.0
    rank_sum = 0.0
    judged = 0
    max_k = max(ks)

    for qid, res in zip(query_ids, results):
        rel = qrels.get(qid)
        if not rel:
            continue
        judged += 1
        rel_ids = set(rel)  # binary relevant set for recall / MRR
        ranked = [str(it["id"]) for it in res]

        # First relevant rank -> MRR + avg first-rank.
        first_rank = None
        for r, did in enumerate(ranked, start=1):
            if did in rel_ids:
                first_rank = r
                break
        if first_rank is not None:
            mrr_sum += 1.0 / first_rank
            rank_sum += first_rank
        else:
            rank_sum += max_k + 1

        denom = max(1, len(rel_ids))
        # Ideal gain ordering (grades sorted descending) for nDCG normalisation.
        ideal_gains = sorted(rel.values(), reverse=True)
        for k in ks:
            top_k = ranked[:k]
            hits = len(rel_ids.intersection(top_k))
            recall_sums[k] += hits / denom
            gains = [rel.get(did, 0.0) for did in top_k]
            idcg = _dcg(ideal_gains[:k])
            ndcg_sums[k] += (_dcg(gains) / idcg) if idcg > 0 else 0.0

    if judged == 0:
        raise ValueError("No qrels matched the provided query IDs.")
    out = {f"recall@{k}": recall_sums[k] / judged for k in ks}
    out.update({f"ndcg@{k}": ndcg_sums[k] / judged for k in ks})
    out["mrr"] = mrr_sum / judged
    out["avg_first_relevant_rank_within_max_k"] = rank_sum / judged
    out["n_queries"] = judged
    return out


def write_metrics_outputs(output_dir: Path, metrics: dict, ks: list[int], tag: str) -> None:
    output_dir.mkdir(parents=True, exist_ok=True)
    (output_dir / "metrics.json").write_text(
        json.dumps(metrics, indent=2, sort_keys=True) + "\n", encoding="utf-8",
    )
    with (output_dir / "recall_metrics.csv").open("w", encoding="utf-8", newline="") as handle:
        writer = csv.writer(handle)
        writer.writerow(["metric", "k", "value"])
        for k in ks:
            writer.writerow([f"{tag}_recall", k, f"{metrics[f'recall@{k}']:.6f}"])
        for k in ks:
            writer.writerow([f"{tag}_ndcg", k, f"{metrics[f'ndcg@{k}']:.6f}"])
        writer.writerow(["mrr", "", f"{metrics['mrr']:.6f}"])
        writer.writerow(["avg_first_rank", "", f"{metrics['avg_first_relevant_rank_within_max_k']:.6f}"])


# ---------------------------------------------------------------------------
# Streaming eval loop (shared by dense + multi-vector)
# ---------------------------------------------------------------------------


def run_streaming_eval(
    rank: int, world_size: int, device: str, dtype: torch.dtype,
    encoder: str, model,
    query_ids: list[str], query_texts: list[str],
    corpus_path: Path, output_dir: Path, qrels: dict[str, dict[str, float]], ks: list[int],
    encode_batch_size: int, doc_chunk_size: int,
    score_query_bsize: int, score_doc_bsize: int,
    query_length: int, doc_length: int,
    query_prefix: str, document_prefix: str, normalize_tokens: bool,
    ranking_depth: int, save_rankings: bool,
    text_field: str = "",
) -> None:
    multivector = encoder in ("colbert", "jina_mv", "jina_v4", "jina_v4_mv")
    n_docs = corpus_size(corpus_path)
    metric_depth = max(ks)
    if save_rankings:
        ranking_depth = n_docs if ranking_depth == 0 else min(ranking_depth, n_docs)
    else:
        ranking_depth = min(metric_depth, n_docs)
    if ranking_depth < min(metric_depth, n_docs):
        raise ValueError(
            f"ranking depth {ranking_depth} is below max metric K {metric_depth}"
        )
    local_doc_count = (n_docs + world_size - 1 - rank) // world_size
    local_depth = min(ranking_depth, local_doc_count)
    rank_dir = output_dir / "rank-results"
    rank_dir.mkdir(parents=True, exist_ok=True)
    score_path = rank_dir / f"scores-{rank}.f32"
    score_matrix = np.memmap(
        score_path,
        mode="w+",
        dtype=np.float32,
        shape=(len(query_ids), local_doc_count),
    )

    # 1. Encode the full query set once (queries are small, kept in memory).
    if encoder == "dense":
        query_emb = encode_dense(
            model, query_texts, batch_size=encode_batch_size, max_length=query_length,
            normalize=True, device=device, prefix=query_prefix,
        ).to(dtype)
    elif encoder == "colbert":
        query_emb = encode_colbert(
            model, query_texts, is_query=True, batch_size=encode_batch_size, device=device,
        )
    elif encoder in ("jina_v4", "jina_v4_mv", "jina_v4_sv"):
        query_emb = encode_jina_v4(
            model, query_texts, is_query=True, batch_size=encode_batch_size,
            max_length=query_length, multivector=multivector,
        )
    else:  # jina_mv
        query_emb = encode_jina_mv(
            model, query_texts, batch_size=encode_batch_size, max_length=query_length,
            normalize=normalize_tokens, device=device, prefix=query_prefix,
        )
    if rank == 0:
        print(f"Encoded {len(query_ids)} queries ({encoder})", flush=True)

    # 2. Keep encoded query blocks on device while scores stream to disk.
    query_blocks: list[dict] = []
    for q_start in range(0, len(query_ids), score_query_bsize):
        q_end = min(q_start + score_query_bsize, len(query_ids))
        block = {
            "q_start": q_start,
            "q_end": q_end,
        }
        if multivector:
            q_padded, q_mask = pad_embeddings(query_emb[q_start:q_end], dtype=dtype, device=device)
            block["q_padded"] = q_padded
            block["q_mask"] = q_mask
        else:
            block["q"] = query_emb[q_start:q_end].to(device=device, dtype=dtype)
        query_blocks.append(block)
    del query_emb

    # 3. Stream this rank's corpus shard.
    total_docs = 0
    local_document_ids: list[str] = []
    for doc_ids_chunk, doc_texts_chunk in iter_corpus_shard(corpus_path, doc_chunk_size, rank, world_size, text_field):
        local_document_ids.extend(doc_ids_chunk)
        if encoder == "dense":
            doc_emb = encode_dense(
                model, doc_texts_chunk, batch_size=encode_batch_size, max_length=doc_length,
                normalize=True, device=device, prefix=document_prefix,
            ).to(dtype)
        elif encoder == "colbert":
            doc_emb = encode_colbert(
                model, doc_texts_chunk, is_query=False, batch_size=encode_batch_size, device=device,
            )
        elif encoder in ("jina_v4", "jina_v4_mv", "jina_v4_sv"):
            doc_emb = encode_jina_v4(
                model, doc_texts_chunk, is_query=False, batch_size=encode_batch_size,
                max_length=doc_length, multivector=multivector,
            )
        else:  # jina_mv
            doc_emb = encode_jina_mv(
                model, doc_texts_chunk, batch_size=encode_batch_size, max_length=doc_length,
                normalize=normalize_tokens, device=device, prefix=document_prefix,
            )

        for doc_start in range(0, len(doc_ids_chunk), score_doc_bsize):
            doc_id_block = doc_ids_chunk[doc_start : doc_start + score_doc_bsize]
            doc_block = doc_emb[doc_start : doc_start + score_doc_bsize]
            for blk in query_blocks:
                if multivector:
                    scores = maxsim_scores(blk["q_padded"], blk["q_mask"], doc_block, dtype=dtype, device=device)
                else:
                    docs = doc_block.to(device=device, dtype=dtype)
                    scores = blk["q"] @ docs.t()
                q_start = blk["q_start"]
                q_end = blk["q_end"]
                col_start = total_docs + doc_start
                col_end = col_start + len(doc_id_block)
                score_matrix[q_start:q_end, col_start:col_end] = (
                    scores.float().cpu().numpy()
                )

        total_docs += len(doc_ids_chunk)
        if rank == 0:
            print(f"Rank 0: streamed {total_docs} docs", flush=True)
        del doc_emb
        if device.startswith("cuda"):
            torch.cuda.empty_cache()

    if total_docs != local_doc_count:
        raise ValueError(
            f"Rank {rank} streamed {total_docs} docs, expected {local_doc_count}"
        )
    score_matrix.flush()

    # 4. Per-rank ordered dump, sorting one query at a time.
    rank_path = rank_dir / f"rank-{rank}.jsonl"
    write_rank_results_from_scores(
        rank_path,
        query_ids,
        local_document_ids,
        score_matrix,
        local_depth,
    )
    del score_matrix
    score_path.unlink()
    print(f"Rank {rank}: wrote {rank_path}", flush=True)

    barrier(world_size)

    # 5. Rank 0 merges shards and computes metrics.
    if rank == 0:
        rank_paths = [rank_dir / f"rank-{i}.jsonl" for i in range(world_size)]
        if save_rankings:
            metric_results = merge_rank_results_to_csv(
                rank_paths, query_ids, ranking_depth, metric_depth, output_dir
            )
        else:
            metric_results = merge_rank_results_for_metrics(
                rank_paths, query_ids, metric_depth
            )
            rank_dir.rmdir()
        metrics = metrics_for(metric_results, query_ids, qrels, ks)
        tag = "maxsim" if multivector else "dot"
        write_metrics_outputs(output_dir, metrics, ks, tag)
        print("Metrics:")
        for k in ks:
            print(f"  recall@{k}: {metrics[f'recall@{k}']:.4f}   ndcg@{k}: {metrics[f'ndcg@{k}']:.4f}")
        print(f"  MRR: {metrics['mrr']:.4f}")
        print(f"Saved metrics to {output_dir}", flush=True)

    barrier(world_size)


# ---------------------------------------------------------------------------
# Model construction + CLI
# ---------------------------------------------------------------------------


def build_model(
    encoder: str,
    model_name: str,
    query_length: int,
    doc_length: int,
    device: str,
    trust_remote_code: bool,
    query_expansion: bool,
):
    sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "models"))
    if encoder == "colbert":
        from colbert import load_model

        return load_model(
            model_name,
            document_length=doc_length,
            query_length=query_length,
            do_query_expansion=query_expansion,
            device=device,
            trust_remote_code=trust_remote_code,
        )

    if encoder in ("jina_v4", "jina_v4_mv", "jina_v4_sv"):
        from jina import load_v4

        return load_v4(model_name, device).eval()

    if encoder == "jina_mv":
        from jina import load_model

        return load_model(
            model_name,
            device=device,
            multivector=False,
            trust_remote_code=trust_remote_code,
        )

    from qwen import load_model

    return load_model(
        model_name,
        trust_remote_code=trust_remote_code,
        device=device,
    ).eval()


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--encoder", choices=["dense", "colbert", "jina_mv", "jina_v4", "jina_v4_sv", "jina_v4_mv"], required=True,
                   help="dense/jina_v4_sv=dot product; colbert/jina_mv/jina_v4_mv=MaxSim")
    p.add_argument("--model", required=True, help="HF id or local path")
    p.add_argument("--queries", type=Path, required=True)
    p.add_argument("--corpus", type=Path, required=True)
    p.add_argument("--qrels", type=Path, required=True)
    p.add_argument("--output", type=Path, required=True)
    p.add_argument("--text-field", default="",
                   help="JSONL field to embed for both queries and corpus (e.g. "
                        "natural_text / structured_text / compact_text for the "
                        "ANDOR dataset). Empty = BEIR title+text.")
    p.add_argument("--query-length", type=int, default=320)
    p.add_argument("--doc-length", type=int, default=256)
    p.add_argument(
        "--query-expansion",
        action=argparse.BooleanOptionalAction,
        default=True,
        help="Use ColBERT mask-token query expansion. Ignored by other encoders.",
    )
    p.add_argument("--query-prefix", default="")
    p.add_argument("--document-prefix", default="")
    p.add_argument("--normalize-tokens", action="store_true",
                   help="jina_mv: L2-normalize token embeddings before MaxSim")
    p.add_argument("--encode-batch-size", type=int, default=256)
    p.add_argument("--doc-chunk-size", type=int, default=50_000)
    p.add_argument("--score-query-batch-size", type=int, default=64)
    p.add_argument("--score-doc-batch-size", type=int, default=4096)
    p.add_argument("--score-dtype", choices=["fp32", "fp16", "bf16"], default="fp32")
    p.add_argument("--trust-remote-code", action="store_true")
    p.add_argument("--ks", type=int, nargs="+", default=[1, 2, 5, 10, 50, 100])
    p.add_argument(
        "--ranking-depth",
        type=int,
        default=0,
        help="Ordered documents saved per query (0 = full corpus).",
    )
    p.add_argument(
        "--save-rankings",
        action=argparse.BooleanOptionalAction,
        default=True,
        help="Persist rankings.csv and top_k.jsonl after computing metrics.",
    )
    p.add_argument("--max-gpu-memory-gb", type=float, default=0.0,
                   help="Per-rank GPU memory cap in GiB (0 = unlimited).")
    p.add_argument("--seed", type=int, default=0,
                   help="Seed for random/torch/numpy (0 = no explicit seeding).")
    return p.parse_args()


def main() -> None:
    args = parse_args()
    rank, world_size, local_rank = init_distributed()
    set_seed(args.seed)
    device = device_for(local_rank, args.max_gpu_memory_gb)

    try:
        args.output.mkdir(parents=True, exist_ok=True)
        if rank == 0:
            (args.output / "run_config.json").write_text(
                json.dumps(
                    {
                        "encoder": args.encoder,
                        "model": args.model,
                        "queries": str(args.queries),
                        "corpus": str(args.corpus),
                        "qrels": str(args.qrels),
                        "text_field": args.text_field,
                        "query_length": args.query_length,
                        "doc_length": args.doc_length,
                        "query_expansion": args.query_expansion,
                        "query_prefix": args.query_prefix,
                        "document_prefix": args.document_prefix,
                        "normalize_tokens": args.normalize_tokens,
                        "encode_batch_size": args.encode_batch_size,
                        "doc_chunk_size": args.doc_chunk_size,
                        "score_query_batch_size": args.score_query_batch_size,
                        "score_doc_batch_size": args.score_doc_batch_size,
                        "score_dtype": args.score_dtype,
                        "seed": args.seed,
                        "max_gpu_memory_gb": args.max_gpu_memory_gb,
                        "world_size": world_size,
                        "ks": args.ks,
                        "ranking_depth": args.ranking_depth,
                        "save_rankings": args.save_rankings,
                    },
                    indent=2, sort_keys=True,
                ) + "\n",
                encoding="utf-8",
            )

        queries_all = load_queries(args.queries, args.text_field)
        qrels = load_qrels(args.qrels)
        # Only score queries with at least one judgement (matches repo convention).
        query_ids = [qid for qid in queries_all if qid in qrels]
        query_texts = [queries_all[qid] for qid in query_ids]
        if not query_ids:
            raise ValueError("No query IDs overlap between queries and qrels.")

        dtype = score_dtype(args.score_dtype, device)
        if device.startswith("cuda"):
            torch.backends.cuda.matmul.allow_tf32 = True
            torch.backends.cudnn.allow_tf32 = True
            torch.set_float32_matmul_precision("high")

        if rank == 0:
            print(
                f"Rank 0/{world_size}: streaming recall eval | encoder={args.encoder} "
                f"({'dot product' if args.encoder in ('dense', 'jina_v4_sv') else 'MaxSim'}) | model={args.model} | "
                f"|Q|={len(query_ids)} | device={device} | dtype={dtype}",
                flush=True,
            )

        model = build_model(
            args.encoder, args.model, args.query_length, args.doc_length,
            device, args.trust_remote_code, args.query_expansion,
        )

        run_streaming_eval(
            rank, world_size, device, dtype,
            args.encoder, model,
            query_ids, query_texts,
            args.corpus, args.output, qrels, args.ks,
            args.encode_batch_size, args.doc_chunk_size,
            args.score_query_batch_size, args.score_doc_batch_size,
            args.query_length, args.doc_length,
            args.query_prefix, args.document_prefix, args.normalize_tokens,
            args.ranking_depth, args.save_rankings,
            args.text_field,
        )
    finally:
        destroy_distributed(world_size)


if __name__ == "__main__":
    main()
