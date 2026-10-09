# Models

- `qwen.py`: dense SentenceTransformer loader.
- `cohere_embedding.py`: Cohere Embed v4 Azure API inference, including
  resumable sequential JSONL batches.
- `openai_embedding.py`: OpenAI-compatible `text-embedding-3-large` inference, including
  resumable sequential JSONL batches.
- `embedding_dataset.py`: shared raw-float32 dataset writer and resume logic.
- Snowflake Arctic Embed L v2.0 uses the generic SentenceTransformer loader.
- `colbert.py`: ColBERT model adapted from PyLate 1.4.0; loads PyLate
  checkpoints and keeps their fixed-length tokenization.
- `jina.py`: official Jina v4 retrieval adapter, eager-attention training, and
  adapter-only checkpoints.

Embed the width-sweep corpus and all nine test suites with both remote APIs:

```bash
bash experiments/embed_width_sweep_apis.sh
```

The OpenAI client uses the standard `OPENAI_API_KEY` flow by default. Set
`OPENAI_BASE_URL` and `OPENAI_TOKEN_SCOPE` for an Azure-authenticated compatible
endpoint. The Cohere experiment requires `AZURE_INFERENCE_ENDPOINT` plus either
an Azure CLI login, `AZURE_INFERENCE_TOKEN`, or `AZURE_INFERENCE_KEY`.

Requests remain sequential. Rerunning resumes the incomplete output and skips
validated outputs. Cohere requests are spaced by 5 seconds and automatically
sleep and retry when the endpoint returns HTTP 429. Transient HTTP 500, 502,
503, and 504 responses are retried up to five times with exponential backoff.
Results are written under `results/embeddings/width-sweep`; each split contains
`embeddings.f32`, `ids.jsonl`, `metadata.json`, and `COMPLETE`.

Load one array with:

```python
import json
import numpy as np

root = "results/embeddings/width-sweep/openai-text-embedding-3-large-1/corpus"
metadata = json.load(open(f"{root}/metadata.json"))
embeddings = np.fromfile(f"{root}/embeddings.f32", dtype="<f4").reshape(
    metadata["rows"], metadata["dimension"]
)
```

The 50,000 corpus documents are stored once per provider. Together with 9,000
test queries, float32 vectors require approximately 725 MB for the 3,072-D
OpenAI model and 362 MB for the 1,536-D Cohere model, approximately 1.09 GB
total before negligible metadata.

Evaluate the stored vectors with:

```bash
bash experiments/eval_width_sweep_embeddings.sh openai
bash experiments/eval_width_sweep_embeddings.sh cohere
```
