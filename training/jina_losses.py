# Copyright (c) Microsoft Corporation.
# Licensed under the MIT license.
"""Jina v4 retrieval losses over grouped candidates."""

import torch
import torch.nn.functional as F
from torch import nn

from losses import retrieval_loss


MATRYOSHKA_DIMS = (128, 256, 512, 1024, 2048)


def dense_scores(queries, documents, dim, candidates):
    queries = F.normalize(queries[:, :dim], dim=-1)
    documents = F.normalize(documents[:, :dim], dim=-1).reshape(
        len(queries), candidates, dim
    )
    return torch.einsum("bd,bcd->bc", queries, documents)


def late_scores(queries, documents, query_mask, document_mask, candidates):
    documents = documents.reshape(
        len(queries), candidates, documents.size(1), documents.size(2)
    )
    document_mask = document_mask.reshape(
        len(queries), candidates, document_mask.size(1)
    )
    scores = torch.einsum("bqd,bckd->bcqk", queries, documents)
    scores = scores.masked_fill(
        ~document_mask[:, :, None, :],
        torch.finfo(scores.dtype).min,
    )
    scores = scores.max(dim=-1).values
    return (scores * query_mask[:, None, :]).sum(dim=-1) / query_mask.sum(
        dim=-1, keepdim=True
    ).clamp_min(1)


class JinaLoss(nn.Module):
    def __init__(
        self,
        mode,
        loss,
        candidates=32,
        num_positives=2,
        temperature=0.02,
    ):
        super().__init__()
        self.mode = mode
        self.loss = loss
        self.candidates = candidates
        self.num_positives = num_positives
        self.temperature = temperature

    def objective(self, scores):
        return retrieval_loss(
            scores,
            self.loss,
            self.num_positives,
            self.temperature,
        )

    def forward(self, queries, documents, query_mask, document_mask):
        if self.mode == "single":
            return torch.stack(
                [
                    self.objective(
                        dense_scores(queries, documents, dim, self.candidates)
                    )
                    for dim in MATRYOSHKA_DIMS
                ]
            ).mean()
        return self.objective(
            late_scores(
                queries,
                documents,
                query_mask,
                document_mask,
                self.candidates,
            )
        )

    def joint_components(
        self,
        query_output,
        document_output,
        query_mask,
        document_mask,
    ):
        dense = dense_scores(
            query_output.single_vec_emb,
            document_output.single_vec_emb,
            2048,
            self.candidates,
        )
        single = torch.stack(
            [
                self.objective(
                    dense_scores(
                        query_output.single_vec_emb,
                        document_output.single_vec_emb,
                        dim,
                        self.candidates,
                    )
                )
                for dim in MATRYOSHKA_DIMS
            ]
        ).mean()
        late = late_scores(
            query_output.multi_vec_emb,
            document_output.multi_vec_emb,
            query_mask,
            document_mask,
            self.candidates,
        )
        distillation = F.kl_div(
            F.log_softmax(late / self.temperature, dim=-1),
            F.softmax(dense / self.temperature, dim=-1),
            reduction="batchmean",
        )
        return {
            "single_retrieval": single,
            "multi_retrieval": self.objective(late),
            "kl_distillation": distillation,
        }
