#!/usr/bin/env python3
# Copyright (c) Microsoft Corporation.
# Licensed under the MIT license.
"""Fine-tune Jina v4 retrieval adapters on grouped KD rows."""

import argparse
import json
import os
import shutil
import sys
from pathlib import Path

import torch
import torch.distributed as dist
from transformers import get_linear_schedule_with_warmup

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "models"))
from jina import JinaRetrievalModel
from jina_losses import JinaLoss
from losses import one_pass_plan


def load_texts(path, id_key):
    rows = (json.loads(line) for line in path.read_text().splitlines() if line)
    return {str(row[id_key]): row["text"] for row in rows}


def sync_gradients(parameters, world_size):
    gradients = [
        parameter.grad for parameter in parameters if parameter.grad is not None
    ]
    assert gradients
    flat = torch.cat([gradient.flatten() for gradient in gradients])
    dist.all_reduce(flat)
    flat.div_(world_size)
    offset = 0
    for gradient in gradients:
        size = gradient.numel()
        gradient.copy_(flat[offset : offset + size].view_as(gradient))
        offset += size


def save_checkpoint(model, optimizer, scheduler, output, step, cursor, world_size):
    marker = output / "COMPLETE"
    marker.unlink(missing_ok=True)
    model.save(output)
    state_path = output / "training_state.pt"
    temporary = output / "training_state.tmp"
    torch.save(
        {
            "step": step,
            "cursor": cursor,
            "world_size": world_size,
            "optimizer": optimizer.state_dict(),
            "scheduler": scheduler.state_dict(),
        },
        temporary,
    )
    temporary.replace(state_path)
    marker.write_text("complete\n")


def checkpoint_step(path):
    return int(path.name.rsplit("-", 1)[1])


def latest_checkpoint(output):
    found = [
        path
        for path in output.glob("checkpoint-*")
        if (path / "COMPLETE").is_file()
    ]
    return max(found, key=checkpoint_step) if found else None


def clear_rolling_checkpoints(output, keep=None):
    for path in output.glob("checkpoint-rolling-*"):
        if path != keep:
            shutil.rmtree(path)


def resume_cursor(state, world_size, legacy_world_size):
    saved_world_size = state.get("world_size", legacy_world_size)
    if saved_world_size is None:
        assert world_size == 1, (
            "Legacy multi-GPU resume requires --resume-world-size"
        )
        saved_world_size = 1
    global_cursor = state["cursor"] * saved_world_size
    assert global_cursor % world_size == 0
    return global_cursor // world_size


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--mode", choices=("single", "multi", "joint"), default="joint")
    parser.add_argument("--loss", choices=("one_positive", "multi_positive"), default="multi_positive")
    parser.add_argument("--train-jsonl", type=Path, required=True)
    parser.add_argument("--queries-jsonl", type=Path, required=True)
    parser.add_argument("--corpus-jsonl", type=Path, required=True)
    parser.add_argument("--checkpoint", default="jinaai/jina-embeddings-v4")
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--query-length", type=int, default=320)
    parser.add_argument("--document-length", type=int, default=256)
    parser.add_argument("--candidates", type=int, default=32)
    parser.add_argument("--num-positives", type=int, default=2)
    parser.add_argument("--temperature", type=float, default=0.02)
    parser.add_argument("--max-steps", type=int, default=-1)
    parser.add_argument("--save-every", type=int, default=0)
    parser.add_argument("--rolling-save-every", type=int, default=0)
    parser.add_argument("--learning-rate", type=float, default=1e-5)
    parser.add_argument("--weight-decay", type=float, default=0.01)
    parser.add_argument("--warmup-steps", type=int, default=0)
    parser.add_argument("--batch-size", type=int, default=1)
    parser.add_argument("--grad-accum", type=int, default=8)
    parser.add_argument("--resume-from-checkpoint")
    parser.add_argument("--resume-world-size", type=int)
    parser.add_argument("--skip-final-save", action="store_true")
    args = parser.parse_args()
    if args.loss == "one_positive":
        assert args.num_positives == 1

    rank = int(os.environ.get("RANK", "0"))
    world_size = int(os.environ.get("WORLD_SIZE", "1"))
    local_rank = int(os.environ.get("LOCAL_RANK", "0"))
    torch.cuda.set_device(local_rank)
    if world_size > 1:
        dist.init_process_group("nccl", device_id=torch.device(f"cuda:{local_rank}"))

    queries = load_texts(args.queries_jsonl, "query_id")
    documents = load_texts(args.corpus_jsonl, "document_id")
    all_rows = [
        json.loads(line)
        for line in args.train_jsonl.read_text().splitlines()
        if line
    ]
    rows = all_rows[rank::world_size]
    target_microbatches, steps = one_pass_plan(
        len(all_rows),
        world_size,
        args.batch_size,
        args.grad_accum,
        args.max_steps,
    )
    assert steps > 0

    torch.manual_seed(42 + rank)
    resume = args.resume_from_checkpoint
    if resume == "latest":
        found = latest_checkpoint(args.output)
        resume = str(found) if found else None
    model = JinaRetrievalModel(
        resume or args.checkpoint,
        args.mode,
        args.query_length,
        args.document_length,
    ).cuda().train()
    criterion = JinaLoss(
        args.mode,
        args.loss,
        args.candidates,
        1 if args.loss == "one_positive" else args.num_positives,
        args.temperature,
    )
    trainable = [parameter for parameter in model.parameters() if parameter.requires_grad]
    optimizer = torch.optim.AdamW(
        trainable,
        lr=args.learning_rate,
        weight_decay=args.weight_decay,
    )
    scheduler = get_linear_schedule_with_warmup(
        optimizer, args.warmup_steps, steps
    )

    start_step = cursor = 0
    if resume:
        state = torch.load(
            Path(resume) / "training_state.pt",
            map_location=model.device,
            weights_only=False,
        )
        optimizer.load_state_dict(state["optimizer"])
        scheduler.load_state_dict(state["scheduler"])
        start_step = state["step"]
        cursor = resume_cursor(state, world_size, args.resume_world_size)

    for step in range(start_step + 1, steps + 1):
        optimizer.zero_grad()
        step_loss = 0.0
        step_components = {}
        accumulated = min(
            args.grad_accum,
            target_microbatches - cursor // args.batch_size,
        )
        for _ in range(accumulated):
            batch = rows[cursor : cursor + args.batch_size]
            cursor += args.batch_size
            query_texts = [queries[str(row["query_id"])] for row in batch]
            document_texts = [
                documents[str(document_id)]
                for row in batch
                for document_id in row["document_ids"][: args.candidates]
            ]
            with torch.autocast("cuda", dtype=torch.bfloat16):
                query_output, document_output, query_mask, document_mask = model(
                    query_texts, document_texts
                )
                if args.mode == "single":
                    loss = criterion(
                        query_output.single_vec_emb,
                        document_output.single_vec_emb,
                        query_mask,
                        document_mask,
                    )
                elif args.mode == "multi":
                    loss = criterion(
                        query_output.multi_vec_emb,
                        document_output.multi_vec_emb,
                        query_mask,
                        document_mask,
                    )
                else:
                    components = criterion.joint_components(
                        query_output,
                        document_output,
                        query_mask,
                        document_mask,
                    )
                    loss = sum(components.values())
                    for name, value in components.items():
                        step_components[name] = (
                            step_components.get(name, 0.0)
                            + float(value.detach()) / accumulated
                        )
                loss = loss / accumulated
            loss.backward()
            step_loss += float(loss.detach())

        if world_size > 1:
            sync_gradients(trainable, world_size)
        optimizer.step()
        scheduler.step()
        if rank == 0 and (step == 1 or step % 20 == 0):
            component_text = " ".join(
                f"{name}={value:.6f}"
                for name, value in step_components.items()
            )
            print(
                f"step={step}/{steps} loss={step_loss:.6f}"
                f"{' ' + component_text if component_text else ''}",
                flush=True,
            )
        if rank == 0 and args.save_every and step % args.save_every == 0:
            save_checkpoint(
                model,
                optimizer,
                scheduler,
                args.output / f"checkpoint-{step}",
                step,
                cursor,
                world_size,
            )
            clear_rolling_checkpoints(args.output)
        elif (
            rank == 0
            and args.rolling_save_every
            and step % args.rolling_save_every == 0
        ):
            rolling = args.output / f"checkpoint-rolling-{step}"
            save_checkpoint(
                model,
                optimizer,
                scheduler,
                rolling,
                step,
                cursor,
                world_size,
            )
            clear_rolling_checkpoints(args.output, keep=rolling)

    if rank == 0 and not args.skip_final_save:
        if args.save_every and steps % args.save_every:
            save_checkpoint(
                model,
                optimizer,
                scheduler,
                args.output / f"checkpoint-{steps}",
                steps,
                cursor,
                world_size,
            )
        model.save(args.output / "model")
        (args.output / "COMPLETE").write_text("complete\n")
        clear_rolling_checkpoints(args.output)
    if world_size > 1:
        dist.destroy_process_group()


if __name__ == "__main__":
    main()
