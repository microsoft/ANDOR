# Dependency security review

Snapshot: 2026-10-08. This is a partial hardening change, **not a clean security
assessment**. All nine reviewed Dependabot alerts remain unresolved in the
retained research stack. Passing runtime tests does not remove those findings.

## Compatible changes

- Pin `multidict==6.9.1` to avoid the vulnerable version selected by the earlier
  environment ([GHSA-54p9-h82j-f925](https://github.com/advisories/GHSA-54p9-h82j-f925)).
- Pin `PyJWT==2.15.1`, covering
  [GHSA-42vr-xj54-vc7v](https://github.com/advisories/GHSA-42vr-xj54-vc7v) and
  [GHSA-x33g-cr3x-6449](https://github.com/advisories/GHSA-x33g-cr3x-6449).
- Upgrade the installer to `pip>=26.2` in the installation instructions. The
  earlier environment's pip 25.0.1 also had advisory findings; pip is installation
  tooling, not an ANDOR runtime requirement.

The test environment resolved multidict 6.9.1, PyJWT 2.15.1, and pip 26.2.1.
The updated scan reported no findings for those three versions. No model,
tokenization, loss, query text, or saved result table was changed.

## Why the Dependabot updates cannot simply be merged

The published [PyLate 1.4.0 package metadata](https://pypi.org/pypi/pylate/1.4.0/json)
requires Sentence Transformers 5.1.1, Transformers <=4.56.2, ujson 5.10.0, and
fast-plaid >=1.2.4.260,<=1.3.0.290. Its supported fast-plaid versions in turn
require older PyTorch releases; the installed
[fast-plaid 1.3.0.290](https://pypi.org/pypi/fast-plaid/1.3.0.290/json)
requires torch 2.9.0.

A clean resolution attempt with torch 2.13.0 and matching torchvision 0.28.0
failed because of that fast-plaid constraint. The incompatible pins were not
retained. Upgrading only Transformers or Sentence Transformers also contradicts
PyLate's declared requirements.

The latest [PyLate 1.6.0 metadata](https://pypi.org/pypi/pylate/1.6.0/json), checked
on the snapshot date, still pins Sentence Transformers 5.3.0 and caps Transformers
at 5.3.0. It therefore does not solve all the alerts either. PyLate 1.0.0 has
broader dependency metadata but lacks the query-expansion and scoring-mask APIs
used here; it is not a drop-in replacement.

Do not bypass the resolver with `--no-deps` when installing this runtime, edit
installed package metadata to conceal the conflict, or dismiss these alerts
merely because an affected API is not directly called by ANDOR.

## The nine reviewed alerts

Every row below remains unresolved. Severities and fixed versions are the
GitHub advisory fields at the snapshot date, not an independent exploitability
assessment.

| Alert | Package | Severity | Advisory | First patched version |
| --- | --- | --- | --- | --- |
| #9 | sentence-transformers | Critical | [GHSA-jhr6-gm9c-rqjv](https://github.com/advisories/GHSA-jhr6-gm9c-rqjv) | 5.6.0 |
| #8 | transformers | High | [GHSA-x9r9-c232-4q39](https://github.com/advisories/GHSA-x9r9-c232-4q39) | Not specified in the alert |
| #7 | transformers | High | [GHSA-xrqw-3rrv-vx5w](https://github.com/advisories/GHSA-xrqw-3rrv-vx5w) | 5.10.0 |
| #6 | torch | Low | [GHSA-rrmf-rvhw-rf47](https://github.com/advisories/GHSA-rrmf-rvhw-rf47) | 2.13.0 |
| #5 | transformers | High | [GHSA-fgcw-684q-jj6r](https://github.com/advisories/GHSA-fgcw-684q-jj6r) | 5.5.0 |
| #4 | transformers | High | [GHSA-29pf-2h5f-8g72](https://github.com/advisories/GHSA-29pf-2h5f-8g72) | 5.3.0 |
| #3 | torch | Low | [GHSA-qfhq-4f3w-5fph](https://github.com/advisories/GHSA-qfhq-4f3w-5fph) | 2.10.0 |
| #2 | torch | Medium | [GHSA-vgrw-7cvw-pwgx](https://github.com/advisories/GHSA-vgrw-7cvw-pwgx) | 2.9.1 |
| #1 | transformers | Medium | [GHSA-69w3-r845-3855](https://github.com/advisories/GHSA-69w3-r845-3855) | 5.0.0rc3 |

For #8, the alert lists versions >=4.49.0,<=5.8.1 as affected and references an
[upstream patch](https://github.com/huggingface/transformers/commit/cbc1651a032b923da7f4b44b3d0e6f68e6ba6b55).
The empty first-patched-version field does not prove that no patch exists. A
future upgrade must verify that its selected release contains that patch.

For #1, the described unsafe checkpoint path also requires torch<2.6; the
retained torch 2.9.0 does not meet that condition. That is a reachability caveat,
not a change to the vulnerable Transformers version or the alert's status.

## Broader dependency audit

The resolved CPU environment was also audited with pip-audit, including its
transitive dependencies and installer. The official PyTorch wheels have `+cpu`
local version suffixes, which a direct PyPI audit skipped. Those suffixes were
removed **only in the audit inventory**, not in installed package metadata, to
query the corresponding public-version advisories. All 89 installed packages
were then included without skips. Duplicate advisory IDs were counted once.

The hardened environment still has 21 distinct advisory IDs across five
packages: torch (5), Transformers (10), Sentence Transformers (1), ujson (4),
and sqlitedict (1). This count is broader than the nine repository Dependabot
alerts and is not a count of demonstrated exploits in ANDOR. The additional
findings also need triage; ujson is pinned by PyLate, and the scan lists no fixed
sqlitedict release. The audit exits nonzero, as it should; no findings were
suppressed.

## Local verification

A separate Python 3.12.12 CPU environment installed the retained requirements
with the two new security pins and passed `pip check`. Verification on the
snapshot date completed 28 check groups, including:

- Syntax checks for all 23 tracked Python files and 33 shell scripts; 11 CLI
  help checks; runtime, Jina processor, and API adapter imports.
- Sixteen numerical/artifact checks covering losses and gradients, MaxSim,
  embedding serialization and interrupted resume, ranking merges, and metrics.
- Actual tiny-BERT dense and ColBERT training, checkpoint save/resume to step 2,
  model reload, and exhaustive retrieval over the four-document test fixture.
- Offline generator validation and hard-negative preparation on a 500-document
  smoke corpus; regeneration of 186 plot files, including 31 PDFs.

These are local regression checks, not a reproduction of the paper results or
an exploitability assessment. Full pretrained ModernColBERT/Jina/Qwen/Snowflake,
CUDA/distributed training, and live embedding APIs were not exercised. The
machine had no usable NVIDIA driver; no remote jobs or paid API calls were run.

## Work required for a complete fix

Use an upstream PyLate release, or an explicitly maintained patch, that supports
patched core libraries and removes or updates its incompatible indexing
dependencies. ANDOR's exhaustive evaluator does not use the fast-plaid index,
but the dependency cannot be removed merely by deleting it from ANDOR's
requirements: it is imposed by PyLate's package metadata.

That change needs regression checks for ColBERT token IDs, query expansion,
document masks, MaxSim values and gradients, checkpoint save/reload/resume, and
the actual ModernColBERT and Jina model paths. Preserve the paper's protocol;
do not replace model behavior just to satisfy dependency resolution. Re-run the
complete dependency audit afterwards, including ujson and sqlitedict.

Until then, do not treat this environment as safe for untrusted model
repositories, local model directories, checkpoints, or serialized indexes.
`trust_remote_code=False` is not a sufficient boundary for the affected
Sentence Transformers local-directory vulnerability. The current Jina loader
also explicitly enables remote model code. Keeping the GitHub repository
private does not mitigate execution-time dependency vulnerabilities.
