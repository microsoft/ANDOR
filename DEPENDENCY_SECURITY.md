# Dependency security review

Snapshot: 2026-10-09. Scope: the nine Dependabot alerts on this repository and a
pip-audit of the tested environment.

## Summary

`requirements.txt` now pins torch 2.14.1, torchvision 0.29.1, Transformers
5.19.0, and Sentence Transformers 5.7.0. Each is at or above the first patched
version of every reviewed alert. PyLate was removed because no PyLate release
allows these versions; the parts of its ColBERT code that ANDOR uses were
adapted into this repository. A pip-audit of the resolved environment found no
known vulnerabilities.

The alerts close on GitHub only after this change reaches the default branch
and Dependabot rescans it. None were dismissed.

The official Jina Embeddings v4 remote code does not load under Transformers 5,
so `models/jina.py` now runs the model on Transformers' native Qwen2.5-VL
without remote code. See [Jina Embeddings v4](#jina-embeddings-v4).

## The nine alerts

Severities and patched versions are the GitHub advisory fields on 2026-10-08,
not an independent exploitability assessment.

| Alert | Package | Severity | Advisory | First patched version | Pinned |
| --- | --- | --- | --- | --- | --- |
| #9 | sentence-transformers | Critical | [GHSA-jhr6-gm9c-rqjv](https://github.com/advisories/GHSA-jhr6-gm9c-rqjv) | 5.6.0 | 5.7.0 |
| #8 | transformers | High | [GHSA-x9r9-c232-4q39](https://github.com/advisories/GHSA-x9r9-c232-4q39) | Not specified; affected <=5.8.1 | 5.19.0 |
| #7 | transformers | High | [GHSA-xrqw-3rrv-vx5w](https://github.com/advisories/GHSA-xrqw-3rrv-vx5w) | 5.10.0 | 5.19.0 |
| #6 | torch | Low | [GHSA-rrmf-rvhw-rf47](https://github.com/advisories/GHSA-rrmf-rvhw-rf47) | 2.13.0 | 2.14.1 |
| #5 | transformers | High | [GHSA-fgcw-684q-jj6r](https://github.com/advisories/GHSA-fgcw-684q-jj6r) | 5.5.0 | 5.19.0 |
| #4 | transformers | High | [GHSA-29pf-2h5f-8g72](https://github.com/advisories/GHSA-29pf-2h5f-8g72) | 5.3.0 | 5.19.0 |
| #3 | torch | Low | [GHSA-qfhq-4f3w-5fph](https://github.com/advisories/GHSA-qfhq-4f3w-5fph) | 2.10.0 | 2.14.1 |
| #2 | torch | Medium | [GHSA-vgrw-7cvw-pwgx](https://github.com/advisories/GHSA-vgrw-7cvw-pwgx) | 2.9.1 | 2.14.1 |
| #1 | transformers | Medium | [GHSA-69w3-r845-3855](https://github.com/advisories/GHSA-69w3-r845-3855) | 5.0.0rc3 | 5.19.0 |

Alert #8 lists versions >=4.49.0,<=5.8.1 as affected and has no first patched
version; 5.19.0 is outside that range.

## Why PyLate was removed

[PyLate 1.4.0](https://pypi.org/pypi/pylate/1.4.0/json) requires Sentence
Transformers 5.1.1, Transformers <=4.56.2, ujson 5.10.0, and fast-plaid
>=1.2.4.260,<=1.3.0.290; those fast-plaid releases require torch 2.9.0. The
latest release on 2026-10-08, [PyLate 1.6.0](https://pypi.org/pypi/pylate/1.6.0/json),
still pins Sentence Transformers 5.3.0 and caps Transformers at 5.3.0.

ANDOR used only PyLate's ColBERT model, tokenization, and scoring masks, not its
PLAID index. That code is now adapted from PyLate 1.4.0 (MIT License; see
[NOTICE.md](NOTICE.md)):

- `models/colbert.py`: the ColBERT model on Sentence Transformers 5.7, with
  PyLate's `[Q] `/`[D] ` prefixes, query expansion, punctuation skiplist, pad
  token, fixed lengths, and per-token normalized `encode`. It loads existing
  PyLate checkpoints and saves the same file layout and config keys.
- `training/losses.py`: PyLate's KD MaxSim query and document masks.
- `training/finetune.py`: a KD collator that replaces PyLate's `KDProcessing`.

Removing PyLate also removes ujson, sqlitedict, and fast-plaid from the
environment.

## Retained transitive pins

- `multidict==6.9.1` avoids
  [GHSA-54p9-h82j-f925](https://github.com/advisories/GHSA-54p9-h82j-f925).
- `PyJWT==2.15.1` covers
  [GHSA-42vr-xj54-vc7v](https://github.com/advisories/GHSA-42vr-xj54-vc7v) and
  [GHSA-x33g-cr3x-6449](https://github.com/advisories/GHSA-x33g-cr3x-6449).
- The installation instructions upgrade the installer to `pip>=26.2`; pip
  25.0.1 had advisory findings. pip is installation tooling, not an ANDOR
  runtime requirement.

## Dependency audit

A clean Python 3.12.12 CPU environment installed `requirements.txt` and passed
`pip check`. pip-audit then checked all 121 installed packages, including pip
and the audit tool's own dependencies, with no skips. The CPU PyTorch wheels
carry a `+cpu` local version suffix, which PyPI advisory lookups skip, so the
suffix was removed in the audit inventory only. Result: no known
vulnerabilities. The previous stack had 21 distinct advisory IDs across torch,
Transformers, Sentence Transformers, ujson, and sqlitedict.

On Linux, the default PyPI torch 2.14.1 wheel uses CUDA 13.0. An environment
with those wheels passed `pip check`, and none of its 109 packages, including
the NVIDIA CUDA libraries and Triton, had known vulnerabilities. pip-audit
checked 106 packages and omitted pip, setuptools, and packaging from the
requirements file, so those three versions were checked directly in OSV.

## Verification

The adapted ColBERT was compared with PyLate 1.4.0 on its original stack (torch
2.9.0, Transformers 4.56.2, Sentence Transformers 5.1.1), using the same inputs,
seeds, and offline weights:

- Tiny BERT ColBERT, with and without query expansion: config attributes, token
  IDs and masks, query and document encodings, the grouped retrieval loss with
  normalized and unnormalized scores, and Dense and embedding gradients were
  bit-identical.
- `lightonai/GTE-ModernColBERT-v1` in three query-length and expansion
  settings: attributes, token IDs, and masks were identical. Encodings differed
  by at most 5.3e-7, losses by at most 2e-6, and gradients by at most 1e-5
  (normalized scores) and 2e-4 (unnormalized scores) relative. These are
  floating-point differences from the newer torch and Transformers kernels.

The repository regression suite passed all 30 check groups on the new stack:

- Syntax checks for the 23 Python files and 33 shell scripts, CLI help, and
  runtime imports.
- Numerical checks for losses and gradients, MaxSim, embedding serialization,
  resume, ranking merges, and metrics.
- Tiny dense and ColBERT training to step 2 with checkpoint resume and reload,
  then exhaustive retrieval (recall@4 = 1).
- Saved ColBERT models and checkpoints keep PyLate's Dense module type and
  config. A checkpoint written by PyLate 1.4.0 loads, re-saves, and reloads with
  identical encodings.
- Generator validation, hard-negative preparation, and regeneration of 186 plot
  files.

The suite also passed all 30 check groups on one NVIDIA A100 with the CUDA 13.0
wheels, with dense and ColBERT training and evaluation on the GPU.

Not exercised: multi-GPU training, full pretrained Qwen and Snowflake models,
live OpenAI and Cohere requests, and reproduction of the paper results.

## Behavior changes

- New ColBERT checkpoints record Sentence Transformers 5.7's Transformer module
  path in `modules.json`, so PyLate 1.4.0 with Sentence Transformers 5.1.1
  cannot load them. Existing PyLate checkpoints load in the new code.
- The ColBERT KD collator raises `KeyError` for a document ID missing from the
  corpus instead of encoding an empty string.
- ColBERT training batches no longer carry the unused KD `scores` column.
- `ColBERT.encode` accepts only texts, `is_query`, `batch_size`, and `device`,
  and returns a list of per-text token tensors.

## Jina Embeddings v4

Jina's remote `qwen2_5_vl.py` targets Transformers 4.x (the model card requires
`transformers>=4.52.0`) and looks up `ROPE_INIT_FUNCTIONS["default"]`, which
Transformers 5 removed. On 2026-10-09, loading it with `trust_remote_code=True`
worked under Transformers 4.56.2 and failed with `KeyError: 'default'` under
5.19.0.

`models/jina.py` now ports the text path of that code and runs no code from the
Hub. It loads revision 853c867 of `jinaai/jina-embeddings-v4`, the latest on
2026-10-09:

- The backbone is Transformers' `Qwen2_5_VLForConditionalGeneration`. Every
  backbone weight loads with no missing or mismatched keys.
- The 128-dimensional multi-vector projector is read from the same checkpoint.
- PEFT applies the retrieval LoRA adapter from the repository's `adapters/`
  directory, and the loader checks that every adapter key matches.
- The tokenizer is the native `Qwen2Tokenizer`.
- Position IDs, the `Query: ` and `Passage: ` prefixes, mean pooling for the
  2048-dimensional single vector, and normalized 128-dimensional token
  projections follow the remote code's text path. Image inputs are not
  supported; ANDOR uses text only.

Fine-tuned adapters keep the remote code's parameter names, so checkpoints that
`training/jina_finetune.py` saved before this change still load. The cache
warm-up steps in `experiments/run_jina_width_training.sh` and
`experiments/eval_width_sweep_family_checkpoints.sh` download the pinned
revision, and the offline jobs that follow reuse it.

With the pinned PEFT 0.21.0, the remote loader reported all 1518 keys of the
official adapter file as missing: the file names them like
`lora_A.retrieval.weight`, while the remote model expects
`lora_A.default.retrieval.weight`. All 253 retrieval LoRA B matrices therefore
kept their zero initialization, so the official retrieval adapter had no
effect. Zero-shot Jina runs on that stack used the model without it, and
fine-tuning started from a fresh adapter. Saved fine-tuned adapters were still
evaluated as trained, because the loader copies their weights explicitly. The
port loads the official adapter. Whether the paper runs were affected was not
determined; their environment was not recorded.

Verification on 2026-10-09 used offline weights at revision 853c867, with the
official retrieval adapter applied explicitly to both implementations:

- Token IDs and attention masks matched Transformers 4.56.2's
  `Qwen2TokenizerFast` on six texts, including empty, non-Latin, and truncated
  inputs, for both prefixes and both padding modes.
- On CPU, the port and the remote code on the previous stack (torch 2.9.0,
  Transformers 4.56.2, PEFT 0.21.0) gave bit-identical single- and
  multi-vector query and document embeddings and joint loss components. Both
  train the same 506 adapter tensors and save the same adapter keys. An adapter
  saved by the remote-code trainer reloads in the port with identical
  embeddings.
- On an NVIDIA A100 with torch 2.9.0 (CUDA 12.8), the same comparison was
  bit-identical. `eval/run_eval.sh` also gave identical full-corpus rankings,
  scores, and metrics for `jina_v4_sv` and `jina_v4_mv` on a fine-tuned smoke
  checkpoint.
- With the pinned torch 2.14.1 (CUDA 13.0) on the same GPU, bf16 kernel
  changes shift outputs slightly. Document embeddings kept cosine similarity
  of at least 0.9995 with the previous stack. Multi-vector MaxSim scores, up to
  about 101, moved by at most 0.41, and single-vector scores by at most 0.003.
  Near-tied documents can swap ranks: on the eight-query smoke split,
  multi-vector recall@5 changed from 0.0625 to 0 and recall@50 from 0.875 to
  0.9375. Results therefore do not reproduce bit for bit across torch
  versions. The remote code's own CPU and GPU outputs differ more (minimum
  token cosine 0.9964).
- On the pinned CUDA stack, `experiments/smoke_jina_width_sweep.sh` trained
  single- and multi-vector adapters for one step. Joint training ran two
  steps, and resuming from its step-1 checkpoint gave a final adapter within
  9e-6 of the uninterrupted run. Both Jina encoders evaluated the resumed
  checkpoint.

Not verified: multi-GPU Jina training and evaluation. The `jina_mv` encoder in
`eval/eval_recall.py` is a generic Sentence Transformers path and was not
tested.

## Remaining risk

The pins cover published advisories only. Do not load untrusted model
repositories, local model directories, or checkpoints: model loading can execute
code.
