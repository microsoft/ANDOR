# Training

All models consume the same grouped KD files:

```json
{"query_id": "q1", "document_ids": ["positive", "negative"], "scores": [1, 0]}
```

Builders default to **one row per query**. Training defaults to **one epoch**, so
the 800 training queries are each seen once. Repetition is opt-in with
`SAMPLES_PER_QUERY` or `EPOCHS`.

## Qwen, Snowflake, ColBERT, or another dense model

`run_finetune.sh` selects the model independently from the loss:

```bash
MODEL_KIND=qwen LOSS=multi_positive bash run_finetune.sh
MODEL_KIND=snowflake LOSS=one_positive bash run_finetune.sh
MODEL_KIND=colbert LOSS=multi_positive bash run_finetune.sh
MODEL_KIND=dense MODEL=org/model bash run_finetune.sh
```

The two objectives are:

- `one_positive`: document 0 is relevant; the remaining documents are negatives.
- `multi_positive`: the leading `NUM_POSITIVES` documents are all relevant.

Model, loss, data paths, negative strategy, lengths, temperature, epochs,
steps, batch size, accumulation, learning rate, weight decay, warmup, precision,
checkpoint frequency, GPU count, and output path are environment overrides.
Use `DRY_RUN=1` to print the build and training commands.

Set `MILESTONE_SAVE_STEPS` and `ROLLING_SAVE_STEPS` to retain fixed milestone
checkpoints plus one rotating recovery checkpoint. For example, values 1000 and
20 retain every 1,000-step checkpoint while limiting interruption loss to 20
steps. Resume with `--resume-from-checkpoint latest`.

## Jina

Its forward path remains specialized, but it uses the same KD data and loss
names:

```bash
REPRESENTATION=joint LOSS=multi_positive bash run_jina_finetune.sh
```

`build_kd_training.py` samples random negatives.
`build_kd_hardneg.py` mines ANDOR near-miss negatives.

Prepare the two paper hard-negative families with one command:

```bash
bash experiments/prepare_width_sweep_hardneg_kd.sh
```

It writes two-positive rows for the dense and joint-Jina experiments and
one-positive rows for GTE ModernColBERT and separately trained Jina MV.

Jina training can retain fixed milestone checkpoints with `SAVE_EVERY` and one
rotating recovery checkpoint with `ROLLING_SAVE_EVERY`. Resume with
`RESUME_FROM_CHECKPOINT=latest`; completed milestones and the newest valid
rolling checkpoint are considered.

## Local Jina width-sweep smoke test

Prepare the production-shaped smoke dataset and eight-way hard-negative rows:

```bash
export LIMIT_CORPUS=/path/to/limit/corpus.jsonl
bash experiments/smoke_jina_width_sweep.sh prepare
```

Run the single-vector and multi-vector adapters independently:

```bash
bash experiments/smoke_jina_width_sweep.sh single
bash experiments/smoke_jina_width_sweep.sh multi
```

Each training run performs one optimizer step and validates its checkpoint
under `results/smoke/jina-width-sweep/checkpoints/`.

## Production Jina width training

Launch one representation and one training width per job:

```bash
bash experiments/run_jina_width_training.sh \
  single mean_5_5 0,1,2,3

bash experiments/run_jina_width_training.sh \
  multi mean_5_5 0,1,2,3

bash experiments/run_jina_width_training.sh \
  joint mean_5_5 0,1,2,3
```

The supported widths are `mean_5_5` through `mean_9_5`. The launcher preserves
an effective global batch size of 32 for one, two, or four GPUs and resumes from
the latest complete checkpoint.

The single-vector recipe uses query/document lengths 320/512 and two-positive
Matryoshka InfoNCE over dimensions 128, 256, 512, 1024, and 2048 with
temperature 0.05 and learning rate 3e-7. The multi-vector recipe uses lengths
320/512 and one-positive cross-entropy over length-normalized MaxSim scores with
temperature 0.003125 and learning rate 1e-6. Joint training uses the same
two-positive rows as the single-vector recipe and sums the Matryoshka retrieval,
MaxSim retrieval, and dense-to-late KL terms.

Evaluate every saved multi-vector checkpoint rather than assuming the final
step is best; the earlier one-positive run peaked before the end of training.
