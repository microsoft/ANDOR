# ANDOR retrieval experiments

Code and compact result tables for *Retrieval Needs Multivectors: An Exponential
Separation*. ANDOR is a controlled shopping retrieval benchmark with mandatory
categories combined by AND and acceptable values within each category combined
by OR.

The repository compares single-vector and multi-vector retrieval as query width
increases while holding the corpus, query category skeletons, and test relevance
cardinality fixed.

## Installation

Use Python 3.12 and an isolated environment:

```bash
python3.12 -m venv .venv
source .venv/bin/activate
python -m pip install --upgrade 'pip>=26.2'
```

For a CPU-only environment, install the matching CPU wheels first; skip this
step for the normal GPU installation:

```bash
python -m pip install --index-url https://download.pytorch.org/whl/cpu \
  torch==2.14.1 torchvision==0.29.1
```

Then install and check the requirements:

```bash
python -m pip install -r requirements.txt
python -m pip check
```

`requirements.txt` pins the tested runtime, including the trainer and Jina v4
adapter dependencies. It is not a reconstruction of the original
paper environment. The command examples below assume this environment is active.

The pinned torch, Transformers, and Sentence Transformers releases include the
fixes for the repository's Dependabot alerts. PyLate is no longer a dependency;
`models/colbert.py` adapts its ColBERT code and loads PyLate checkpoints. The
official Jina v4 remote code does not load under Transformers 5, so
`models/jina.py` runs Jina v4 on Transformers' native Qwen2.5-VL at a pinned
model revision without executing code from the Hub. See
[the dependency security review](DEPENDENCY_SECURITY.md) for details. Do not
load untrusted model repositories, local model directories, or checkpoints.

## Running the generators

The named-query generators require a local copy of the full LIMIT corpus JSONL
as the shopper-name source. The generators do not download it. Set its path once:

```bash
export LIMIT_CORPUS=/path/to/limit/corpus.jsonl
```

To run the full generator:

```bash
python datasets/generate_width_sweep.py --limit-corpus "$LIMIT_CORPUS"
```

For a fast generation and invariant check:

```bash
python datasets/generate_width_sweep.py \
  --limit-corpus "$LIMIT_CORPUS" \
  --smoke --out /tmp/andor-width-sweep-smoke
```

See [datasets/README.md](datasets/README.md) for generator options and validation.

### Shopper-name provenance

See [the dataset documentation](datasets/README.md#shopper-name-provenance) for
the local-corpus extraction and unchanged name mapping, and [NOTICE.md](NOTICE.md)
for third-party attribution. No name-component tables are embedded in the
generator source.

## Paper workflow

Prepare both hard-negative row families used by the paper. The two-positive
family is used by the dense and joint-Jina runs; the one-positive family is used
by GTE ModernColBERT and separately trained Jina MV:

```bash
bash experiments/prepare_width_sweep_hardneg_kd.sh
```

Run the five training widths for Qwen, Snowflake, and GTE ModernColBERT:

```bash
bash experiments/run_qwen06b_hardneg_width_sweep_5gpu.sh
bash experiments/run_snowflake_hardneg_width_sweep_5gpu.sh
bash experiments/run_colbert_original_recipe_width_sweep_5gpu.sh
```

Run one Jina representation and training width per job. Repeat for widths
`mean_5_5` through `mean_9_5`:

```bash
bash experiments/run_jina_width_training.sh joint mean_5_5 0,1,2,3
bash experiments/run_jina_width_training.sh single mean_5_5 0,1,2,3
bash experiments/run_jina_width_training.sh multi mean_5_5 0,1,2,3
```

Evaluate saved checkpoints with the family wrappers in `experiments/eval_*` or
call `experiments/eval_width_sweep_family_checkpoints.sh` with `EVAL_FAMILY` set
to `qwen`, `snowflake`, `colbert`, `jina_sv`, or `jina_mv`.

Remote OpenAI and Cohere embeddings are prepared with
`experiments/embed_width_sweep_apis.sh` and evaluated with:

```bash
bash experiments/eval_width_sweep_embeddings.sh openai
bash experiments/eval_width_sweep_embeddings.sh cohere
```

The compact final tables are tracked in [results/reports](results/reports).
Regenerate the paper and appendix plots with:

```bash
python eval/plot_width_sweep_reports.py
```

## Repository layout

- `datasets/`: vocabulary, rendering, exact relevance, generation, validation
- `models/`: model adapters and API embedding clients
- `training/`: grouped-data builders, losses, and trainers
- `eval/`: streaming evaluation, precomputed evaluation, and plotting
- `experiments/`: paper experiment launchers
- `results/reports/`: compact committed result tables

Generated datasets, embeddings, rankings, checkpoints, plots, and local Python
environments remain ignored.

## Verification

The pinned requirements were installed in clean Python 3.12 environments with
the CPU wheels and with the default CUDA 13.0 wheels. Verification covered
generator validation, hard-negative preparation, numerical losses and ranking,
stored-embedding evaluation, plotting, and dense/ColBERT training to step 2
with resume, reload, and retrieval using a tiny local BERT model, on CPU and on
one NVIDIA A100. The adapted ColBERT matched PyLate 1.4.0 on tiny BERT and GTE
ModernColBERT. The Jina v4 port matched Jina's remote code bit for bit on CPU,
and on the GPU with the same torch version. On the A100 it trained, resumed,
and evaluated Jina adapters (see
[the dependency security review](DEPENDENCY_SECURITY.md#jina-embeddings-v4)).
API clients passed import checks. Multi-GPU runs and live OpenAI/Cohere
requests were not tested; those require more hardware and credentials. Jina
training requires CUDA.

## License

The code is licensed under the [MIT License](LICENSE). The ANDOR dataset and the
result tables in [results/reports](results/reports) are licensed under the
[Community Data License Agreement - Permissive, Version 2.0](LICENSE-DATA).
Third-party material and its licenses are listed in [NOTICE.md](NOTICE.md).

## Contributing

This project welcomes contributions and suggestions; see
[CONTRIBUTING.md](CONTRIBUTING.md). This project has adopted the
[Microsoft Open Source Code of Conduct](https://opensource.microsoft.com/codeofconduct/).
For help, see [SUPPORT.md](SUPPORT.md). Report security vulnerabilities
privately as described in [SECURITY.md](SECURITY.md), not in public issues.

## Trademarks

This project may contain trademarks or logos for projects, products, or
services. Authorized use of Microsoft trademarks or logos is subject to and must
follow [Microsoft's Trademark & Brand Guidelines](https://www.microsoft.com/en-us/legal/intellectualproperty/trademarks/usage/general).
Use of Microsoft trademarks or logos in modified versions of this project must
not cause confusion or imply Microsoft sponsorship. Any use of third-party
trademarks or logos are subject to those third-party's policies.
