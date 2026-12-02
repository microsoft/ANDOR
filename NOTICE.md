# NOTICES

This repository and the ANDOR dataset incorporate third-party material as
described below. ANDOR's own code is licensed under the [MIT License](LICENSE)
and the ANDOR dataset under the [Community Data License Agreement - Permissive,
Version 2.0](LICENSE-DATA).

## LIMIT benchmark — fictional shopper-name components

### Incorporated material

ANDOR reuses the first-name and surname components from the first 44 records of
the published full LIMIT retrieval corpus. The named-query generators require
that corpus as a user-supplied local JSONL file via `--limit-corpus`. They read
the first 44 names, verify a fixed fingerprint of the ordered full names, and
recombine the components into the same deterministic 44 x 44 pool of 1,936
shopper names used for the paper.

The generator source no longer embeds the 44 first-name and 44 surname arrays.
No separate name-list file or LIMIT corpus is redistributed in this repository.
Generated ANDOR queries and the included dataset examples still contain derived
first-name + surname combinations, for example, "Olinda Posso is shopping for a
product." The local-corpus input preserves the original names and query text;
it does not remove the LIMIT-derived material from those outputs.

### Source

LIMIT accompanies *On the Theoretical Limitations of Embedding-Based Retrieval*
by Orion Weller, Michael Boratko, Iftekhar Naim, and Jinhyuk Lee.

- Repository: [google-deepmind/limit](https://github.com/google-deepmind/limit)
- Dataset mirror: [orionweller/LIMIT](https://huggingface.co/datasets/orionweller/LIMIT)
- Paper: [arXiv:2508.21038](https://arxiv.org/abs/2508.21038)

### Copyright and upstream license notices

Copyright 2025 Google LLC

The LIMIT repository README states that its software is licensed under the
Apache License, Version 2.0, and that all other materials are licensed under the
Creative Commons Attribution 4.0 International License.

- [Apache License 2.0](https://www.apache.org/licenses/LICENSE-2.0)
- [Creative Commons Attribution 4.0 International License (CC-BY 4.0)](https://creativecommons.org/licenses/by/4.0/legalcode)

Both upstream license notices are recorded here because the upstream sources
state LIMIT's license differently (see below). This notice preserves the
upstream copyright and attribution and describes the changes below.

### Indication of changes

Only the name components were reused. They were extracted from LIMIT's
published corpus and deterministically recombined for the independently
generated ANDOR corpus, query set, attribute vocabulary, and relevance schema.
No LIMIT documents, queries, relevance labels, schema, or generation code are
redistributed, apart from the derived name combinations described above.

Names do not determine relevance: labels are computed solely by the AND-of-OR
match between query attributes and document attributes. Each paired test query
retains the same name across all nine width suites. Requiring a local name
source instead of embedded component arrays does not change that query text.

### Upstream disclaimer

The LIMIT repository states that it is not an official Google product and that
materials distributed under Apache 2.0 or CC-BY are provided on an "AS IS" BASIS,
WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.

### Upstream license statements

| Source | License statement |
| --- | --- |
| GitHub README | Apache-2.0 for software; CC-BY-4.0 for all other materials |
| Repository LICENSE file | Apache-2.0; no separate CC-BY file |
| Hugging Face `orionweller/LIMIT` | `cc-by-4.0` card metadata; no LICENSE file |
| Hugging Face `orionweller/LIMIT-small` | `apache-2.0` |
| MTEB task metadata | `apache-2.0` for both |

LIMIT's generation notebook obtains names from two third-party GitHub Gists
with no license stated. ANDOR does not use those Gists
or execute their code. Its dataset generators perform no network fetches: they
take name components only from the user-supplied local published LIMIT corpus.
This statement concerns dataset generation, not the separate model-loading
paths used for training and evaluation.

## Synthetic data disclosure

All ANDOR data is synthetically generated. The corpus, queries, and relevance
labels are produced programmatically; no data was collected from an individual,
and no natural person is a data subject of this dataset. The attribute
vocabulary (20 categories x 20 values) was drafted with GPT-5.6 through GitHub
Copilot, prompted only for generic apparel and e-commerce terms, without
third-party data as a seed.

Brand values such as "Aria Wear", "Loom Lab", "Nova Stitch", and "Cedar Fashion"
are invented benchmark labels, not references to real companies. Any resemblance
to an existing trademark is coincidental.

Shopper names are fictional recombinations and do not refer to real individuals.
Any correspondence to a living person is coincidental and conveys no information
about that person.

## Retrieval models referenced

The following third-party models were evaluated in the accompanying research.
Their weights are not redistributed in this repository; each model remains
subject to its own license and terms.

- GTE ModernColBERT v1 (LightOn): [model page](https://huggingface.co/lightonai/GTE-ModernColBERT-v1)
- Jina Embeddings v4 (Jina AI)
- Qwen3 Embedding 0.6B (Alibaba)
- Snowflake Arctic Embed L v2 (Snowflake)
- Cohere Embed v4 (Cohere)
- OpenAI text-embedding-3-large (OpenAI)

## PyLate: adapted ColBERT code

`models/colbert.py`, the ColBERT masks and scores in `training/losses.py`, and
the ColBERT batch collator in `training/finetune.py` are adapted from
[PyLate](https://github.com/lightonai/pylate) 1.4.0 by LightOn. ANDOR changed the
code to run on newer PyTorch, Transformers, and Sentence Transformers releases
and kept only the loading, tokenization, encoding, and scoring paths it uses.
PyLate is distributed under the following license:

```
MIT License

Copyright (c) 2024 LightOn

Permission is hereby granted, free of charge, to any person obtaining a copy
of this software and associated documentation files (the "Software"), to deal
in the Software without restriction, including without limitation the rights
to use, copy, modify, merge, publish, distribute, sublicense, and/or sell
copies of the Software, and to permit persons to whom the Software is
furnished to do so, subject to the following conditions:

The above copyright notice and this permission notice shall be included in all
copies or substantial portions of the Software.

THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR
IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY,
FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT. IN NO EVENT SHALL THE
AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER
LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING FROM,
OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS IN THE
SOFTWARE.
```

## Jina Embeddings v4: ported text path

`models/jina.py` reimplements the text-embedding path of
[Jina Embeddings v4](https://huggingface.co/jinaai/jina-embeddings-v4) by Jina AI
on Transformers' native Qwen2.5-VL model, following Jina's reference code at
revision `853c867b65b749f3c3c72a06868140d842e04f06`: query and passage
prefixes, text position IDs, mean pooling for single-vector embeddings, and the
projection, normalization, and padding masks for multi-vector embeddings. No
Jina source files or model weights are redistributed. The weights are
downloaded from Hugging Face and remain subject to Jina AI's
[license](https://huggingface.co/jinaai/jina-embeddings-v4/blob/853c867b65b749f3c3c72a06868140d842e04f06/LICENSE).
