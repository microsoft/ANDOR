# ANDOR dataset generation

A controlled AND/OR facet-coverage retrieval benchmark for
comparing single-vector vs multi-vector retrievers. The final shared-corpus
width sweep is documented in [`WIDTH_SWEEP_DATASET.md`](WIDTH_SWEEP_DATASET.md).

## Layout

```
datasets/
├── categories.py               # fixed 20×20 attribute vocabulary
├── facet_core.py               # masks, relevance, rendering, output records
├── generate_dataset.py         # ANDOR composition-mode generator
├── hard_negatives.py           # optional ANDOR near-miss injection
├── generate_andor.py           # ANDOR variant A/B generator
├── generate_width_sweep.py     # paired train/test OR-width sweep
├── validate_dataset.py         # ANDOR composition-mode invariant checker
└── README.md

results/                        # generated datasets and experiment results
```

Source and generated output are kept in **separate folders**.

## Quick start

The named-query generators require the released full LIMIT corpus as a local
JSONL file. Set `LIMIT_CORPUS` to that file's absolute path before running these
commands; no dataset download is performed by the code.

```bash
cd datasets
PY=../.venv/bin/python
$PY generate_dataset.py  # full 50k, both modes -> ../results/output
$PY validate_dataset.py ../results/output/mode1_noholdout ../results/output/mode2_holdout
$PY generate_andor.py --limit-corpus "$LIMIT_CORPUS" --variant A --out ../results/output_andor/variantA
$PY generate_andor.py --limit-corpus "$LIMIT_CORPUS" --variant B --out ../results/output_andor/variantB
```

The ANDOR composition-mode validator reloads the written corpus and recomputes
every qrel. The ANDOR variant generator performs exact-two-positive and
cross-query collision checks inside generation before writing either variant.

Generate the shared-corpus width sweep with:

```bash
$PY generate_width_sweep.py --limit-corpus "$LIMIT_CORPUS"
```

This writes `results/output_andor/test_length_sweep`: nine paired exact-two
test suites with mean accepted values/category from 3.5 through 11.5, plus seven
dense paired training suites from 5.5 through 11.5. All suites share one
50,000-document corpus.

For local smoke tests, generate the same layout and invariants with 500
documents, eight paired test queries, and twelve paired training queries:

```bash
$PY generate_width_sweep.py --limit-corpus "$LIMIT_CORPUS" --smoke \
  --out ../results/smoke/jina-width-sweep/dataset
```

See [`WIDTH_SWEEP_DATASET.md`](WIDTH_SWEEP_DATASET.md) for the complete
generation procedure, validation guarantees, file layout, and final statistics.

Train, dev, and test queries use the same canonical `natural_text` template.
Alternative query paraphrases remain available in `natural_text_variants`.

## Shopper-name provenance

The ANDOR width sweep and variant A/B generator read only the first 44 records
of the user-supplied local [full LIMIT corpus](https://github.com/google-deepmind/limit).
They extract the 44 first names and 44 surnames from the document text and check
a fixed SHA-256 fingerprint of the ordered full names. A different ordering,
the small LIMIT dataset, or a changed name source is rejected.

The components are recombined deterministically into the same 44 x 44 pool used
for the paper: `first[index % 44] + " " + last[index // 44]`. The final sweep
uses indices 0–999 for test and 1000–1799 for training; each paired query keeps
its name across widths. The query text and relevance rules are unchanged.

No first-name or surname table, separate name-list file, or LIMIT corpus is
bundled in this repository. The generators make no network calls and do not use
LIMIT's upstream Gists or execute downloaded code. Generated queries and the
included dataset examples still contain the derived names; see
[NOTICE.md](../NOTICE.md). The older composition-mode generator retains its
original single shopper label and does not require the LIMIT corpus.

## ANDOR variants and count controls

- **Variant A** defaults to exactly one value in every present document
  category.
- **Variant B** defaults to 2–10 values per present document category, strongly
  weighted toward 2–3 values. Positives, hard negatives, and distractors use the
  same document-richness distribution.

Both variants use the same AND-of-OR relevance rule, query construction,
exact-two-positive guarantee, and `g-1`/`g-2`/`g-3` hard negatives. Explicit
document count arguments override the A/B document-richness preset.

Each count override takes `MIN MAX AVG`; AVG is the expected mean of a bounded
integer distribution. Controls omitted from the command retain the existing
variant preset.

```bash
$PY generate_andor.py \
  --limit-corpus "$LIMIT_CORPUS" \
  --variant B \
  --out ../results/output_andor/custom \
  --doc-categories 15 20 17.5 \
  --doc-attributes 2 10 2.64 \
  --test-categories 5 10 8 \
  --test-attributes 2 10 6 \
  --train-categories 5 10 8 \
  --train-attributes 2 10 6 \
  --dev-categories 5 10 8 \
  --dev-attributes 2 10 6
```

Documents share one corpus, so they have one global pair of controls. Query
category and attribute controls are independent for test, train, and dev.
Requested controls and realized statistics are written to `manifest.json`.

### Positive-count controls

ANDOR defaults to exactly two positives for every train, dev, and test query.
Pass one integer for an exact count or two integers for an inclusive range:

```bash
$PY generate_andor.py \
  --limit-corpus "$LIMIT_CORPUS" \
  --variant B \
  --out ../results/output_andor/train_dense_test_sparse \
  --train-positives 200 250 \
  --test-positives 2
```

`--test-positives` also controls dev. Documents may be relevant to multiple
queries, which is necessary for dense settings in a shared 50,000-document
corpus. Qrels are always recomputed from document/query attributes.

For a custom sparsity setting, each query first receives its configured category
count and attributes-per-category shape. The generator retries only category and
value assignments for that fixed shape until the realized positive count is in
range. If the requested sparsity is incompatible with the richness controls, it
fails with the observed count range instead of silently changing the query
distribution.

Custom-sparsity corpora use the neutral document role `document`, because one
document may be positive for one query and a hard negative for another. Qrels
remain the authoritative relevance labels. Omitting both positive-count options
preserves the original exact-two output.
