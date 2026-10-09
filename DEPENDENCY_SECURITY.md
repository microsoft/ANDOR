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

One known regression remains: the official Jina Embeddings v4 remote code does
not load under Transformers 5. See [Jina Embeddings v4](#jina-embeddings-v4).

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

Not exercised: CUDA and distributed training, full pretrained Qwen and Snowflake
models, live OpenAI and Cohere requests, and reproduction of the paper results.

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

`models/jina.py` loads `jinaai/jina-embeddings-v4` with
`trust_remote_code=True`. Its `qwen2_5_vl.py` targets Transformers 4.x (the
model card requires `transformers>=4.52.0`) and looks up
`ROPE_INIT_FUNCTIONS["default"]`, which Transformers 5 removed. On 2026-10-09,
`load_v4("jinaai/jina-embeddings-v4")` loaded and encoded under Transformers
4.56.2 but failed with `KeyError: 'default'` under 5.19.0. Revision 853c867 was
the latest on the Hub.

This breaks the `jina_v4`, `jina_v4_sv`, and `jina_v4_mv` encoders in
`eval/eval_recall.py` and `training/jina_finetune.py`. The `jina_mv` encoder
was not tested. Saved results are unaffected. Pinning Transformers 4.x for Jina
would bring back alerts #1, #4, #5, #7, and #8. A fix needs either a Jina
release for Transformers 5 or a local port of the Jina v4 wrapper onto
Transformers' native Qwen2.5-VL, checked against Transformers 4.56.2 outputs.

## Remaining risk

The pins cover published advisories only. Do not load untrusted model
repositories, local model directories, or checkpoints: model loading can execute
code, and the Jina loader explicitly enables remote model code.
