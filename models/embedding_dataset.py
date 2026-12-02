# Copyright (c) Microsoft Corporation.
# Licensed under the MIT license.
"""Resumable sequential embedding of a JSONL dataset into raw float32 arrays."""

from __future__ import annotations

import hashlib
import json
import os
import sys
from array import array
from pathlib import Path
from typing import Callable, Sequence


def _write_json(path: Path, payload: dict) -> None:
    temporary = path.with_suffix(f"{path.suffix}.tmp")
    temporary.write_text(json.dumps(payload, indent=2) + "\n")
    os.replace(temporary, path)


def _source_sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as source:
        for chunk in iter(lambda: source.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _write_ids(input_path: Path, output_path: Path) -> int:
    temporary = output_path.with_suffix(f"{output_path.suffix}.tmp")
    rows = 0
    with input_path.open() as source, temporary.open("w") as output:
        for line in source:
            output.write(json.dumps(json.loads(line)["id"]) + "\n")
            rows += 1
    os.replace(temporary, output_path)
    return rows


def embed_jsonl(
    input_path: Path,
    output_dir: Path,
    embed_batch: Callable[[Sequence[str]], list[list[float]]],
    batch_size: int,
    text_field: str,
    metadata: dict,
) -> None:
    assert batch_size > 0
    input_path = input_path.resolve()
    output_dir.mkdir(parents=True, exist_ok=True)
    vectors_path = output_dir / "embeddings.f32"
    progress_path = output_dir / "progress.json"
    metadata_path = output_dir / "metadata.json"
    complete_path = output_dir / "COMPLETE"
    source_sha256 = _source_sha256(input_path)
    identity = {
        **metadata,
        "source": str(input_path),
        "source_sha256": source_sha256,
        "text_field": text_field,
        "dtype": "float32",
        "byte_order": "little",
    }

    if complete_path.exists():
        saved = json.loads(metadata_path.read_text())
        assert all(saved[key] == value for key, value in identity.items())
        assert vectors_path.stat().st_size == saved["rows"] * saved["dimension"] * 4
        assert sum(1 for _ in (output_dir / "ids.jsonl").open()) == saved["rows"]
        print(f"Skip complete embeddings: {output_dir}")
        return

    if progress_path.exists():
        progress = json.loads(progress_path.read_text())
        assert all(progress[key] == value for key, value in identity.items())
        completed = progress["rows"]
        dimension = progress["dimension"]
        expected_size = completed * dimension * 4
        assert vectors_path.exists() and vectors_path.stat().st_size >= expected_size
    else:
        completed = 0
        dimension = None

    mode = "r+b" if vectors_path.exists() else "w+b"
    with vectors_path.open(mode) as vectors, input_path.open() as source:
        vectors.truncate(completed * (dimension or 0) * 4)
        vectors.seek(0, os.SEEK_END)
        texts = []
        total = 0

        def flush() -> None:
            nonlocal completed, dimension
            if not texts:
                return
            embeddings = embed_batch(texts)
            assert len(embeddings) == len(texts)
            if dimension is None:
                dimension = len(embeddings[0])
                assert dimension == metadata["expected_dimension"]
            values = array("f")
            for embedding in embeddings:
                assert len(embedding) == dimension
                values.extend(embedding)
            if sys.byteorder != "little":
                values.byteswap()
            values.tofile(vectors)
            vectors.flush()
            os.fsync(vectors.fileno())
            completed += len(texts)
            _write_json(
                progress_path,
                {**identity, "rows": completed, "dimension": dimension},
            )
            print(f"Embedded {completed} rows -> {output_dir}", flush=True)
            texts.clear()

        for line in source:
            record = json.loads(line)
            if total >= completed:
                texts.append(record[text_field])
                if len(texts) == batch_size:
                    flush()
            total += 1
        flush()

    assert completed == total and dimension is not None
    assert vectors_path.stat().st_size == completed * dimension * 4
    assert _write_ids(input_path, output_dir / "ids.jsonl") == completed
    _write_json(
        metadata_path,
        {**identity, "rows": completed, "dimension": dimension},
    )
    complete_path.write_text("validated\n")
    progress_path.unlink(missing_ok=True)
    print(f"Completed {completed}x{dimension} embeddings -> {output_dir}")
