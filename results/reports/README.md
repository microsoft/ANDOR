# ANDOR paper result tables

These are the compact result tables used by
`eval/plot_width_sweep_reports.py`. Raw rankings, checkpoints, embeddings, and
per-run evaluation directories remain outside Git because they are much larger.

- [Zero-shot width sweep](zero-shot-width-sweep.md)
- [Joint hard-negative fine-tuning](finetuned-hardneg.md)
- [Separate Jina SV/MV fine-tuning](finetuned-jina-separate.md)

The original result snapshot was generated on 2026-07-25 and the corrected
separate Jina MV results were refreshed on 2026-07-27. The tables cover the
paper's five training widths (`5.5` through `9.5`), nine test widths (`3.5`
through `11.5`), and the recorded checkpoints through step 6250.

The `mrr` column in these frozen tables is MRR@100: the evaluator retained the
top 100 documents when computing reciprocal rank. nDCG uses the stored linear
relevance grades.

Regenerate the figures with:

```bash
python eval/plot_width_sweep_reports.py
```
