# Copyright (c) Microsoft Corporation.
# Licensed under the MIT license.
"""Grouped retrieval losses shared by dense and ColBERT models."""

import torch
import torch.nn.functional as F
from torch import nn


def one_pass_plan(rows, world_size, batch_size, grad_accum, max_steps):
    assert rows % (world_size * batch_size) == 0
    microbatches = rows // world_size // batch_size
    target = (
        microbatches
        if max_steps < 0
        else min(microbatches, max_steps * grad_accum)
    )
    return target, (target + grad_accum - 1) // grad_accum


def retrieval_loss(
    scores: torch.Tensor,
    loss: str,
    num_positives: int,
    temperature: float,
) -> torch.Tensor:
    logits = scores / temperature
    if loss == "one_positive":
        return F.cross_entropy(
            logits,
            torch.zeros(len(logits), dtype=torch.long, device=logits.device),
        )
    return (
        torch.logsumexp(logits, dim=1)
        - logits[:, :num_positives].mean(dim=1)
    ).mean()


class GroupedRetrievalLoss(nn.Module):
    def __init__(
        self,
        model: nn.Module,
        architecture: str,
        loss: str,
        candidates: int,
        num_positives: int,
        temperature: float,
        normalize_colbert_scores: bool,
    ):
        super().__init__()
        self.model = model
        self.architecture = architecture
        self.loss = loss
        self.candidates = candidates
        self.num_positives = num_positives
        self.temperature = temperature
        self.normalize_colbert_scores = normalize_colbert_scores

    def forward(self, sentence_features, labels=None):
        del labels
        features = list(sentence_features)

        if self.architecture == "dense":
            embeddings = [
                F.normalize(self.model(value)["sentence_embedding"], dim=-1)
                for value in features
            ]
            queries, documents = sorted(embeddings, key=len)
            batch_size = len(queries)
            assert len(documents) == batch_size * self.candidates
            documents = documents.reshape(
                batch_size, self.candidates, -1
            )
            scores = torch.einsum("bd,bcd->bc", queries, documents)
        else:
            embeddings = [
                F.normalize(self.model(value)["token_embeddings"], dim=-1)
                for value in features
            ]
            query_index, document_index = sorted(
                range(2), key=lambda index: len(embeddings[index])
            )
            queries = embeddings[query_index]
            documents = embeddings[document_index]
            batch_size = len(queries)
            assert len(documents) == batch_size * self.candidates
            model = self.model if hasattr(self.model, "skiplist") else self.model.module
            masks = [features[0]["attention_mask"].bool()] + [
                model.skiplist_mask(value["input_ids"]) & value["attention_mask"].bool()
                for value in features[1:]
            ]
            query_masks = masks[query_index]
            document_masks = masks[document_index].reshape(
                batch_size, self.candidates, masks[document_index].size(1)
            )
            documents = documents.reshape(
                batch_size,
                self.candidates,
                documents.size(1),
                documents.size(2),
            )
            scores = torch.einsum("ash,abth->abst", queries, documents)
            if not model.do_query_expansion:
                scores = scores * query_masks.unsqueeze(1).unsqueeze(3)
            scores = (scores * document_masks.unsqueeze(2)).max(dim=-1).values.sum(dim=-1)
            if self.normalize_colbert_scores:
                query_lengths = (
                    scores.new_full((batch_size, 1), queries.size(1))
                    if model.do_query_expansion
                    else query_masks.sum(dim=1, keepdim=True).clamp_min(1).to(scores)
                )
                scores = scores / query_lengths

        return retrieval_loss(
            scores,
            self.loss,
            self.num_positives,
            self.temperature,
        )
