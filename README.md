# growthref — environment-conditioned growth references for children under five

Standard growth charts score a child's height against age and sex alone. This project fits
distributional models to multi-country survey anthropometry to build growth references that also
condition on maternal and household context, producing a conditional height-for-age z-score
(cHAZ) that asks whether a child is short *relative to children like them*. It then quantifies how
that conditioning changes which children would be flagged as unusually short.

DHS is the derivation programme (36 surveys, 36 countries). MICS is a fully independent external
test (39 surveys, 39 countries). **No country appears in both.**

This repository holds the analysis code only — everything that produces the figures, tables and
numbers, and nothing else. The manuscript, its LaTeX sources and the manuscript-checking tooling
are not here.

## Requirements

Python 3.11, managed with [uv](https://docs.astral.sh/uv/):

```bash
uv sync
```

## Data

The DHS and MICS microdata **cannot be redistributed** — both programmes' licences forbid it, and
nothing under `data/` is committed. Obtain the archives yourself from
[dhsprogram.com](https://dhsprogram.com) and [mics.unicef.org](https://mics.unicef.org) and place
them under `data/raw/`, which the pipeline treats as read-only and never writes to.

The WHO 2006 LMS tables are read at run time from the WHO `anthro` R package source, vendored
read-only under `data/raw/anthro-master/`.

## Running the pipeline

Each step reads only the code in this repository plus the outputs of earlier steps.

```bash
uv run python scripts/00_download_dhs.py            # DHS archives (needs DHS_EMAIL / DHS_PASSWORD)
uv run python scripts/00_extract.py                 # raw archives -> data/extracted
uv run python scripts/00_inventory.py               # what is present, per programme
uv run python scripts/00_variable_audit.py          # variable availability, from file metadata
uv run python scripts/00_survey_assignment.py       # each country to exactly one programme
uv run python scripts/01_audit_metadata.py          # survey audit, stage 1 (metadata)
uv run python scripts/03_audit_data.py              # survey audit, stage 2 (microdata)
uv run python scripts/04_build_package.py           # per-survey evidence package
uv run python scripts/00f_verify_decisions.py       # config agrees with the evidence and the disk
uv run python scripts/01a_ingest_dhs.py --all       # DHS -> data/interim, one parquet per survey
uv run python scripts/01b_sanity_check.py --all     # DHS anthropometry reproduction gate
uv run python scripts/01c_mics_edu_audit.py         # is maternal education comparable at all?
uv run python scripts/01d_education_map.py          # harmonised education, per survey per category
uv run python scripts/01e_bh_audit.py               # MICS birth-order usability
uv run python scripts/01f_mics_anthro_evidence.py   # MICS sentinel and variable evidence
uv run python scripts/01g_ingest_mics.py            # MICS -> data/interim
uv run python scripts/01h_mics_validation_gate.py   # MICS anthropometry reproduction gate
uv run python scripts/02_clean.py                   # exclusion cascade -> data/processed
uv run python scripts/02c_specification_options.py  # cost of each open specification choice
uv run python scripts/03a_decision_evidence.py      # covariate decisions, DHS training data only
uv run python scripts/04_validate_and_external.py   # validation, model freeze, external MICS
uv run python scripts/05_analysis.py                # reclassification, gradient, sensitivity
uv run python scripts/09_external_rowmatch.py       # external comparison on common support
uv run python scripts/10_gradient_robustness.py     # is the gradient inversion broad?
uv run python scripts/11_crps_vs_burden.py          # accuracy gap against stunting burden
uv run python scripts/16_uncertainty.py             # bootstrap and design-based intervals
uv run python scripts/06_figures.py                 # table-driven figures
uv run python scripts/12_manuscript_figures.py      # main figures (refits models)
uv run python scripts/15_submission_assets.py       # graphical abstract, study-design flow
uv run python scripts/07_audit.py                   # leakage and traceability audit
uv run pytest                                       # test suite
```

`scripts/04_validate_and_external.py` is the expensive step: leave-one-country-out across 36
countries, for several specifications, each fitting one quantile-regression model per point of the
quantile grid.

## Layout

```
config.yaml         seed, paths, quantile grid, locked survey/country assignment, thresholds
src/growthref/      the importable package
scripts/            numbered entry points, run in the order above
tests/              pytest suite
data/               microdata and derived cohorts (git-ignored, not redistributable)
outputs/            manifests, result tables, figures, frozen models (git-ignored)
```

`src/growthref/` holds the logic; `scripts/` holds I/O and orchestration. Anything that could be
unit-tested lives in the package rather than in a script.

The study design is pinned in two places, both of them code. `config.yaml` carries the seed, the
train and external survey lists, the frozen specifications and every pre-registered threshold.
`src/growthref/preregistration.py` carries the per-survey counts recorded at pre-registration
time — these define the S7 sensitivity analysis and the design checks, so they stay fixed even as
the exclusion cascade is regenerated.

## Randomness

Every RNG — numpy, scikit-learn, LightGBM, NGBoost, every train/test split, every bootstrap —
draws its seed from `seed:` in `config.yaml`. There are no hard-coded seeds anywhere in the code,
so changing that one value changes the whole pipeline reproducibly.

## Two rules the code is written to

**No variable's meaning is inferred from memory.** Every decimal divisor, categorical decoding and
design variable is transcribed from the *Guide to DHS Statistics* or from the survey's own
embedded codebook. That is what caught MICS `brthord`: it is labelled "Birth order" but its own
value labels make it a four-category band, and using it as an integer rank would have compared a
band code against a count across programmes.

**Every merge and every filter logs its row counts.** No row is dropped silently, and the
exclusion cascade records the criterion, threshold, reason and evidence reference for every step.
This is how a join key that half-fails, or a filter that quietly deletes a country, gets caught.

## Scope

This is a reference-model and screening-prioritisation study. The survey data contain
anthropometric measurements and **no clinical diagnostic labels**, so no diagnostic performance is
claimed, no causal claim is made, and a conditional z-score is never described as indicating
disease. Statistical expectedness is not clinical normality.

## Note on `scripts/15_submission_assets.py`

This script reads one quantity from `outputs/tables/claim_verification.csv`, which was produced by
the manuscript-verification tooling that is not part of this repository. Every other figure and
table regenerates from the steps above alone.
