#!/usr/bin/env python3
# -*- coding: utf-8 -*-
# Copyright (c) Microsoft Corporation.
# Licensed under the MIT license.
"""Inference-only Cohere ``embed-v-4-0`` text embeddings via Azure AI.

HTTP, authentication, and retry handling use the Python standard library.

Authentication
--------------
The configured Azure endpoint can use an Entra ID bearer token from the Azure
CLI:

    az account get-access-token \
        --scope https://cognitiveservices.azure.com/.default

Make sure you are logged in (``az login``) with an identity that has the
``Cognitive Services User`` role on the resource. Alternatively:
  * set  AZURE_INFERENCE_TOKEN  to supply your own bearer token, or
  * set  AZURE_INFERENCE_KEY    to try key auth (only if the endpoint allows it).

Usage
-----
    # Embed text -> prints dims (or JSON with --output)
    python models/cohere_embedding.py \
        text "a red sports car" "a sleepy cat"

    # Save raw embeddings to a JSON file
    python models/cohere_embedding.py \
        text "hello" --output emb.json

Text and image batches are submitted sequentially; the script never issues
concurrent API requests.
"""

import argparse
import json
import os
import subprocess
import sys
import time
import urllib.request
import urllib.error
from pathlib import Path
from typing import List, Optional, Sequence

from embedding_dataset import embed_jsonl

# --------------------------------------------------------------------------- #
# Configuration (override via CLI flags or env vars)
# --------------------------------------------------------------------------- #
DEFAULT_ENDPOINT = os.environ.get(
    "AZURE_INFERENCE_ENDPOINT",
    "",
)
DEFAULT_MODEL = os.environ.get("AZURE_INFERENCE_MODEL", "embed-v-4-0")
DEFAULT_API_VERSION = os.environ.get("AZURE_INFERENCE_API_VERSION", "")
TOKEN_SCOPE = "https://cognitiveservices.azure.com/.default"

TEXT_BATCH_SIZE = 96
HTTP_TIMEOUT = 120


# --------------------------------------------------------------------------- #
# Auth
# --------------------------------------------------------------------------- #
def get_auth_headers() -> dict:
    """Return HTTP auth headers, preferring an explicit token/key, else the az CLI."""
    token = os.environ.get("AZURE_INFERENCE_TOKEN")
    if token:
        return {"Authorization": "Bearer " + token.strip()}

    key = os.environ.get("AZURE_INFERENCE_KEY")
    if key:
        # AI-inference key auth uses the `api-key` header.
        return {"api-key": key.strip()}

    az = Path(sys.executable).with_name("az")
    try:
        token = subprocess.check_output(
            [str(az), "account", "get-access-token",
             "--scope", TOKEN_SCOPE,
             "--query", "accessToken", "-o", "tsv"],
            text=True, stderr=subprocess.PIPE,
        ).strip()
    except FileNotFoundError:
        sys.exit(f"ERROR: Azure CLI not found at {az}.")
    except subprocess.CalledProcessError as e:
        sys.exit(f"ERROR: `az account get-access-token` failed. Run `az login`.\n{e.stderr}")
    if not token:
        sys.exit("ERROR: empty access token from az. Run `az login`.")
    return {"Authorization": "Bearer " + token}


# --------------------------------------------------------------------------- #
# HTTP
# --------------------------------------------------------------------------- #
class EmbeddingClient:
    def __init__(self, endpoint: str = DEFAULT_ENDPOINT, model: str = DEFAULT_MODEL,
                 api_version: str = DEFAULT_API_VERSION, request_delay: float = 0):
        if not endpoint:
            raise RuntimeError("Set AZURE_INFERENCE_ENDPOINT or pass --endpoint.")
        self.endpoint = endpoint.rstrip("/")
        self.model = model
        self.api_version = api_version
        self.request_delay = request_delay
        self._last_request_at = 0.0
        self._headers = {"Content-Type": "application/json", **get_auth_headers()}
        self._refreshable_auth = not (
            os.environ.get("AZURE_INFERENCE_TOKEN")
            or os.environ.get("AZURE_INFERENCE_KEY")
        )

    def _throttle(self) -> None:
        remaining = self.request_delay - (time.monotonic() - self._last_request_at)
        if remaining > 0:
            time.sleep(remaining)
        self._last_request_at = time.monotonic()

    def _post(self, path: str, body: dict) -> dict:
        url = f"{self.endpoint}{path}"
        if self.api_version:
            url += f"?api-version={self.api_version}"
        data = json.dumps(body).encode("utf-8")
        refreshed_auth = False
        server_failures = 0
        while True:
            self._throttle()
            req = urllib.request.Request(
                url, data=data, headers=self._headers, method="POST",
            )
            try:
                with urllib.request.urlopen(req, timeout=HTTP_TIMEOUT) as resp:
                    return json.load(resp)
            except urllib.error.HTTPError as e:
                if e.code == 401 and not refreshed_auth and self._refreshable_auth:
                    self._headers = {"Content-Type": "application/json", **get_auth_headers()}
                    refreshed_auth = True
                    continue
                if e.code == 429:
                    retry_ms = e.headers.get("retry-after-ms")
                    retry_seconds = e.headers.get("Retry-After")
                    try:
                        delay = (
                            float(retry_ms) / 1000
                            if retry_ms
                            else float(retry_seconds)
                        )
                    except (TypeError, ValueError):
                        delay = 60
                    print(
                        f"Rate limited; sleeping {delay:.1f} seconds before retry",
                        file=sys.stderr,
                        flush=True,
                    )
                    time.sleep(delay)
                    continue
                if e.code in (500, 502, 503, 504) and server_failures < 5:
                    server_failures += 1
                    delay = min(30 * 2 ** (server_failures - 1), 300)
                    print(
                        f"HTTP {e.code}; sleeping {delay} seconds before retry "
                        f"{server_failures}/5",
                        file=sys.stderr,
                        flush=True,
                    )
                    time.sleep(delay)
                    continue
                detail = e.read().decode("utf-8", "ignore")[:600]
                raise RuntimeError(f"HTTP {e.code} from {path}: {detail}") from None

    # -- public API -------------------------------------------------------- #
    def embed_text(
        self,
        texts: Sequence[str],
        input_type: str = "query",
        batch_size: int = TEXT_BATCH_SIZE,
    ) -> List[List[float]]:
        out: List[List[float]] = []
        for i in range(0, len(texts), batch_size):
            batch = list(texts[i:i + batch_size])
            resp = self._post("/embeddings", {
                "input": batch, "input_type": input_type, "model": self.model,
            })
            out.extend(item["embedding"] for item in sorted(resp["data"], key=lambda d: d["index"]))
        return out

# --------------------------------------------------------------------------- #
# Commands
# --------------------------------------------------------------------------- #
def cmd_text(args):
    client = EmbeddingClient(args.endpoint, args.model, args.api_version)
    vecs = client.embed_text(args.inputs, input_type=args.input_type)
    print(f"Embedded {len(vecs)} text(s); dim={len(vecs[0])}")
    for t, v in zip(args.inputs, vecs):
        print(f"  {t[:50]:52s} -> [{v[0]:.4f}, {v[1]:.4f}, {v[2]:.4f}, ...]")
    _maybe_save(args, args.inputs, vecs)


def cmd_jsonl(args):
    client = EmbeddingClient(
        args.endpoint,
        args.model,
        args.api_version,
        args.request_delay,
    )
    embed_jsonl(
        args.input_jsonl,
        args.output_dir,
        lambda texts: client.embed_text(texts, args.input_type, args.batch_size),
        args.batch_size,
        args.text_field,
        {
            "provider": "cohere",
            "model": args.model,
            "endpoint": args.endpoint,
            "api_version": args.api_version,
            "input_type": args.input_type,
            "expected_dimension": 1536,
        },
    )


def _maybe_save(args, inputs, vecs):
    if args.output:
        payload = [{"input": t, "embedding": v} for t, v in zip(inputs, vecs)]
        with open(args.output, "w", encoding="utf-8") as f:
            json.dump(payload, f)
        print(f"Saved {len(vecs)} embeddings -> {args.output}")


# --------------------------------------------------------------------------- #
# CLI
# --------------------------------------------------------------------------- #
def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(description=__doc__,
                                formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--endpoint", default=DEFAULT_ENDPOINT)
    p.add_argument("--model", default=DEFAULT_MODEL)
    p.add_argument("--api-version", default=DEFAULT_API_VERSION)
    sub = p.add_subparsers(dest="command", required=True)

    pt = sub.add_parser("text", help="embed one or more text strings")
    pt.add_argument("inputs", nargs="+", help="text string(s) to embed")
    pt.add_argument("--input-type", default="query",
                    choices=["query", "document", "text"])
    pt.add_argument("--output", help="save embeddings to this JSON file")
    pt.set_defaults(func=cmd_text)

    pj = sub.add_parser("jsonl", help="embed one JSONL dataset sequentially")
    pj.add_argument("input_jsonl", type=Path)
    pj.add_argument("output_dir", type=Path)
    pj.add_argument("--text-field", default="natural_text")
    pj.add_argument("--input-type", required=True, choices=["query", "document", "text"])
    pj.add_argument("--batch-size", type=int, default=TEXT_BATCH_SIZE)
    pj.add_argument("--request-delay", type=float, default=0)
    pj.set_defaults(func=cmd_jsonl)

    return p


def main(argv: Optional[List[str]] = None) -> int:
    args = build_parser().parse_args(argv)
    try:
        rc = args.func(args)
        return rc if isinstance(rc, int) else 0
    except RuntimeError as e:
        print(f"ERROR: {e}", file=sys.stderr)
        return 1


if __name__ == "__main__":
    sys.exit(main())
