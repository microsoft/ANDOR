#!/usr/bin/env python3
# Copyright (c) Microsoft Corporation.
# Licensed under the MIT license.
"""Sequential batches through an OpenAI-compatible embeddings endpoint."""

import argparse
import json
import os
import sys
from pathlib import Path
from typing import Sequence

from openai import OpenAI

from embedding_dataset import embed_jsonl


SCOPE = os.environ.get("OPENAI_TOKEN_SCOPE")
MODEL = os.environ.get("OPENAI_MODEL", "text-embedding-3-large")
BASE_URL = os.environ.get("OPENAI_BASE_URL")
BATCH_SIZE = 64


class EmbeddingClient:
    def __init__(self) -> None:
        venv_bin = str(Path(sys.executable).parent)
        os.environ["PATH"] = f"{venv_bin}:{os.environ.get('PATH', '')}"
        options = {"base_url": BASE_URL} if BASE_URL else {}
        if SCOPE:
            from azure.identity import (
                AzureCliCredential,
                ChainedTokenCredential,
                ManagedIdentityCredential,
                get_bearer_token_provider,
            )

            options["api_key"] = get_bearer_token_provider(
                ChainedTokenCredential(
                    AzureCliCredential(process_timeout=30),
                    ManagedIdentityCredential(),
                ),
                SCOPE,
            )
        self.client = OpenAI(**options)

    def embed_text(
        self,
        texts: Sequence[str],
        batch_size: int = BATCH_SIZE,
    ) -> list[list[float]]:
        embeddings = []
        for start in range(0, len(texts), batch_size):
            response = self.client.embeddings.create(
                model=MODEL,
                input=list(texts[start : start + batch_size]),
            )
            embeddings.extend(
                item.embedding for item in sorted(response.data, key=lambda item: item.index)
            )
        return embeddings


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("texts", nargs="*")
    parser.add_argument("--batch-size", type=int, default=BATCH_SIZE)
    parser.add_argument("--output")
    parser.add_argument("--input-jsonl", type=Path)
    parser.add_argument("--output-dir", type=Path)
    parser.add_argument("--text-field", default="natural_text")
    args = parser.parse_args()

    client = EmbeddingClient()
    if args.input_jsonl:
        assert args.output_dir and not args.texts and not args.output
        embed_jsonl(
            args.input_jsonl,
            args.output_dir,
            lambda texts: client.embed_text(texts, args.batch_size),
            args.batch_size,
            args.text_field,
            {
                "provider": "openai",
                "model": MODEL,
                "endpoint": BASE_URL,
                "expected_dimension": 3072,
            },
        )
        return

    assert args.texts
    embeddings = client.embed_text(args.texts, args.batch_size)
    print(f"Embedded {len(embeddings)} text(s); dim={len(embeddings[0])}")
    for text, embedding in zip(args.texts, embeddings):
        print(
            f"  {text[:50]:52s} -> "
            f"[{embedding[0]:.4f}, {embedding[1]:.4f}, {embedding[2]:.4f}, ...]"
        )

    if args.output:
        Path(args.output).write_text(
            json.dumps(
                [
                    {"input": text, "embedding": embedding}
                    for text, embedding in zip(args.texts, embeddings)
                ]
            )
        )
        print(f"Saved {len(embeddings)} embeddings -> {args.output}")


if __name__ == "__main__":
    main()
