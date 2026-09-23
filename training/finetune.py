#!/usr/bin/env python3
"""Fine-tune dense or ColBERT retrievers on grouped KD rows."""

import argparse
import json
import os
import shutil
import sys
from pathlib import Path

import torch
from datasets import load_dataset
from sentence_transformers import (
    SentenceTransformer,
    SentenceTransformerTrainer,
    SentenceTransformerTrainingArguments,
)
from transformers import TrainerCallback

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "models"))
from colbert import load_model as load_colbert
from losses import GroupedRetrievalLoss


class DenseCollator:
    def __init__(
        self,
        model,
        queries,
        documents,
        candidates,
        query_length,
        document_length,
        query_prefix,
        document_prefix,
    ):
        self.model = model
        self.queries = queries
        self.documents = documents
        self.candidates = candidates
        self.query_length = query_length
        self.document_length = document_length
        self.query_prefix = query_prefix
        self.document_prefix = document_prefix
        self.valid_label_columns = []

    def __call__(self, rows):
        query_texts = []
        document_texts = []
        for row in rows:
            document_ids = [str(value) for value in row["document_ids"]]
            assert len(document_ids) == self.candidates
            query_texts.append(self.query_prefix + self.queries[str(row["query_id"])])
            document_texts.extend(
                self.document_prefix + self.documents[document_id]
                for document_id in document_ids
            )

        batch = {"return_loss": True}
        original_length = self.model.max_seq_length
        try:
            for name, texts, length in (
                ("query", query_texts, self.query_length),
                ("documents", document_texts, self.document_length),
            ):
                self.model.max_seq_length = length
                for key, value in self.model.tokenize(texts).items():
                    batch[f"{name}_{key}"] = value
        finally:
            self.model.max_seq_length = original_length
        return batch


def load_texts(dataset, id_column):
    return {
        str(identifier): text
        for identifier, text in zip(dataset[id_column], dataset["text"])
    }


def sanitize_colbert(path: Path) -> None:
    for config_path in path.glob("*_Dense/config.json"):
        config = json.loads(config_path.read_text())
        for key in ("module_input_name", "module_output_name"):
            config.pop(key, None)
        config_path.write_text(json.dumps(config, indent=4) + "\n")


class ColBERTCheckpointCallback(TrainerCallback):
    def on_save(self, args, state, control, **kwargs):
        del control, kwargs
        sanitize_colbert(Path(args.output_dir) / f"checkpoint-{state.global_step}")


def checkpoint_step(path: Path) -> int:
    return int(path.name.rsplit("-", 1)[1])


def clear_rolling_checkpoints(checkpoints: Path, keep: Path | None = None) -> None:
    for path in checkpoints.glob("checkpoint-rolling-*"):
        if path != keep:
            shutil.rmtree(path)


class RotatingCheckpointCallback(TrainerCallback):
    def __init__(self, milestone_steps: int, rolling_steps: int):
        self.milestone_steps = milestone_steps
        self.rolling_steps = rolling_steps

    def on_step_end(self, args, state, control, **kwargs):
        del args, kwargs
        step = state.global_step
        if (
            step % self.rolling_steps == 0
            or step % self.milestone_steps == 0
            or step == state.max_steps
        ):
            control.should_save = True
        return control

    def on_save(self, args, state, control, **kwargs):
        del kwargs
        checkpoints = Path(args.output_dir)
        step = state.global_step
        checkpoint = checkpoints / f"checkpoint-{step}"
        fixed = step % self.milestone_steps == 0 or step == state.max_steps
        if fixed:
            output = checkpoint
        else:
            output = checkpoints / f"checkpoint-rolling-{step}"
            if output.exists():
                shutil.rmtree(output)
            checkpoint.replace(output)
        (output / "COMPLETE").write_text("complete\n")
        clear_rolling_checkpoints(checkpoints, keep=None if fixed else output)
        return control


def latest_checkpoint(checkpoints: Path, require_complete: bool = False) -> Path | None:
    found = [
        path
        for path in checkpoints.glob("checkpoint-*")
        if (path / "trainer_state.json").is_file()
    ]
    if require_complete:
        complete = [path for path in found if (path / "COMPLETE").is_file()]
        found = complete or found
    return max(found, key=checkpoint_step) if found else None


def parse_args():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--architecture", choices=("dense", "colbert"), required=True)
    parser.add_argument("--model", required=True)
    parser.add_argument("--loss", choices=("one_positive", "multi_positive"), required=True)
    parser.add_argument("--train-jsonl", type=Path, required=True)
    parser.add_argument("--queries-jsonl", type=Path, required=True)
    parser.add_argument("--corpus-jsonl", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--query-length", type=int, default=320)
    parser.add_argument("--document-length", type=int, default=256)
    parser.add_argument("--query-prefix", default="")
    parser.add_argument("--document-prefix", default="")
    parser.add_argument("--query-expansion", action=argparse.BooleanOptionalAction, default=True)
    parser.add_argument("--candidates", type=int, default=32)
    parser.add_argument("--num-positives", type=int, default=2)
    parser.add_argument("--temperature", type=float, default=0.05)
    parser.add_argument(
        "--normalize-colbert-scores",
        action=argparse.BooleanOptionalAction,
        default=True,
    )
    parser.add_argument("--epochs", type=float, default=1)
    parser.add_argument("--max-steps", type=int, default=-1)
    parser.add_argument("--batch-size", type=int, default=1)
    parser.add_argument("--grad-accum", type=int, default=1)
    parser.add_argument("--learning-rate", type=float, default=1e-6)
    parser.add_argument("--weight-decay", type=float, default=0.01)
    parser.add_argument("--warmup-steps", type=int, default=0)
    parser.add_argument("--max-grad-norm", type=float, default=1)
    parser.add_argument("--num-workers", type=int, default=4)
    parser.add_argument("--precision", choices=("fp32", "fp16", "bf16"), default="bf16")
    parser.add_argument("--gradient-checkpointing", action=argparse.BooleanOptionalAction, default=True)
    parser.add_argument("--save-strategy", choices=("no", "steps", "epoch"), default="epoch")
    parser.add_argument("--save-steps", type=int, default=100)
    parser.add_argument("--save-total-limit", type=int, default=2)
    parser.add_argument("--milestone-save-steps", type=int, default=0)
    parser.add_argument("--rolling-save-steps", type=int, default=0)
    parser.add_argument("--logging-steps", type=int, default=10)
    parser.add_argument("--resume-from-checkpoint")
    parser.add_argument("--skip-final-save", action="store_true")
    parser.add_argument("--trust-remote-code", action="store_true")
    parser.add_argument("--seed", type=int, default=42)
    return parser.parse_args()


def main():
    args = parse_args()
    if args.loss == "one_positive":
        assert args.num_positives == 1
    expected_positives = 1 if args.loss == "one_positive" else args.num_positives
    assert 0 < expected_positives < args.candidates
    if args.rolling_save_steps:
        assert args.milestone_save_steps > 0
        assert args.milestone_save_steps % args.rolling_save_steps == 0
        assert args.max_steps > 0
    torch.manual_seed(args.seed)

    train_data = load_dataset("json", data_files=str(args.train_jsonl))
    query_data = load_dataset("json", data_files=str(args.queries_jsonl))
    document_data = load_dataset("json", data_files=str(args.corpus_jsonl))
    train = train_data["train"]
    queries = query_data["train"]
    documents = document_data["train"]
    world_size = int(os.environ.get("WORLD_SIZE", "1"))
    assert len(train) % world_size == 0, (
        f"{len(train)} rows cannot be divided exactly across {world_size} ranks"
    )

    if args.architecture == "dense":
        model = SentenceTransformer(
            args.model,
            trust_remote_code=args.trust_remote_code,
        )
        model.max_seq_length = max(args.query_length, args.document_length)
        collator = DenseCollator(
            model,
            load_texts(queries, "query_id"),
            load_texts(documents, "document_id"),
            args.candidates,
            args.query_length,
            args.document_length,
            args.query_prefix,
            args.document_prefix,
        )
    else:
        from pylate import utils

        model = load_colbert(
            args.model,
            document_length=args.document_length,
            query_length=args.query_length,
            do_query_expansion=args.query_expansion,
            trust_remote_code=args.trust_remote_code,
        )
        if not hasattr(model, "_model_config"):
            model._model_config = model._get_model_config()
        processor = utils.KDProcessing(
            queries=query_data,
            documents=document_data,
            n_ways=args.candidates,
        )
        train.set_transform(processor.transform)
        collator = utils.ColBERTCollator(tokenize_fn=model.tokenize)

    if args.gradient_checkpointing and args.architecture == "dense":
        backbone = model[0].auto_model
        backbone.gradient_checkpointing_enable(
            gradient_checkpointing_kwargs={"use_reentrant": False}
        )
        backbone.config.use_cache = False

    criterion = GroupedRetrievalLoss(
        model,
        args.architecture,
        args.loss,
        args.candidates,
        expected_positives,
        args.temperature,
        args.normalize_colbert_scores,
    )
    checkpoints = args.output / "checkpoints"
    rotating_checkpoints = args.rolling_save_steps > 0
    training_args = SentenceTransformerTrainingArguments(
        output_dir=str(checkpoints),
        num_train_epochs=args.epochs,
        max_steps=args.max_steps,
        per_device_train_batch_size=args.batch_size,
        gradient_accumulation_steps=args.grad_accum,
        dataloader_num_workers=args.num_workers,
        fp16=args.precision == "fp16",
        bf16=args.precision == "bf16",
        learning_rate=args.learning_rate,
        weight_decay=args.weight_decay,
        warmup_steps=args.warmup_steps,
        max_grad_norm=args.max_grad_norm,
        seed=args.seed,
        save_strategy="no" if rotating_checkpoints else args.save_strategy,
        save_steps=args.save_steps,
        save_total_limit=args.save_total_limit,
        logging_steps=args.logging_steps,
        report_to="none",
        remove_unused_columns=False,
        accelerator_config={"even_batches": False},
        gradient_checkpointing=args.gradient_checkpointing,
        gradient_checkpointing_kwargs={"use_reentrant": False},
    )
    callbacks = []
    if args.architecture == "colbert":
        callbacks.append(ColBERTCheckpointCallback())
    if rotating_checkpoints:
        callbacks.append(
            RotatingCheckpointCallback(
                args.milestone_save_steps,
                args.rolling_save_steps,
            )
        )
    trainer = SentenceTransformerTrainer(
        model=model,
        args=training_args,
        train_dataset=train,
        loss=criterion,
        data_collator=collator,
        callbacks=callbacks or None,
    )

    resume = args.resume_from_checkpoint
    if args.architecture == "colbert":
        for checkpoint in checkpoints.glob("checkpoint-*"):
            sanitize_colbert(checkpoint)
    if resume == "latest":
        found = latest_checkpoint(
            checkpoints,
            require_complete=rotating_checkpoints,
        )
        resume = str(found) if found else None
    trainer.train(resume_from_checkpoint=resume)

    if trainer.is_world_process_zero() and not args.skip_final_save:
        output = args.output / "model"
        trainer.save_model(str(output))
        if args.architecture == "colbert":
            sanitize_colbert(output)
        (args.output / "COMPLETE").write_text("complete\n")
        print(f"saved={output}")


if __name__ == "__main__":
    main()
