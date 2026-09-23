# Evaluation

- `eval_recall.py` / `run_eval.sh`: generic dense, ColBERT, and Jina streaming retrieval.

All scripts use `../.venv` and write beneath `results/` here unless overridden.
Every evaluation writes `rankings.csv` with
`query_id,rank,document_id,score`. By default it contains the full corpus order
for every query, so Recall@150, Recall@200, or any later cutoff can be computed
without rerunning retrieval. Use `--ranking-depth N` only when a smaller saved
prefix is intentional.

```bash
CUDA_VISIBLE_DEVICES=0,1,2,3 NPROC=4 bash run_eval.sh \
  --encoder dense --model Qwen/Qwen3-Embedding-0.6B \
  --text-field natural_text \
  --queries ../results/output_andor/test_length_sweep/mean_3_5/test/queries.jsonl \
  --corpus ../results/output_andor/test_length_sweep/corpus/documents.jsonl \
  --qrels ../results/output_andor/test_length_sweep/mean_3_5/test/qrels.tsv \
  --output dense_test
```

Use `--model Qwen/Qwen3-Embedding-4B` to evaluate the 4B Qwen model. Snowflake
uses `--encoder dense --model Snowflake/snowflake-arctic-embed-l-v2.0` with
`--query-prefix "query: "`; Jina uses `--encoder jina_v4_sv` or
`--encoder jina_v4_mv`.

The `mrr` field is MRR at the largest requested cutoff (MRR@100 for the paper
commands). nDCG uses the integer relevance grade directly as gain.
