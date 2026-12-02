# Copyright (c) Microsoft Corporation.
# Licensed under the MIT license.
"""Qwen dense retriever."""

from sentence_transformers import SentenceTransformer


def load_model(checkpoint: str, **kwargs) -> SentenceTransformer:
    return SentenceTransformer(checkpoint, **kwargs)
