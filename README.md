# growthref — environment-conditioned growth references for children under five

Standard growth charts score a child's height against age and sex alone. A child in the poorest
quintile of a low-income country is therefore compared with the same distribution as a child in
the richest quintile of a middle-income one, and the shortness that follows from environment is
scored identically to the shortness that does not.

This repository fits distributional models to multi-country survey anthropometry to build growth
references that additionally condition on household and maternal context. The result is a
**conditional height-for-age z-score (cHAZ)**, which asks whether a child is short *relative to
children like them* rather than relative to a single global standard. The analysis then quantifies
how that conditioning changes **which** children would be flagged as unusually short — who the WHO
standard over-flags because their shortness is environmentally explained, and who it misses
despite being anomalous within their own context.

DHS is the derivation programme: **36 surveys, 36 countries**. MICS is a fully independent
external test: **39 surveys, 39 countries**. **No country appears in both**, so the external
evaluation is a genuine test of transport to unseen populations rather than a re-split of the
same data.

This repository contains the analysis code only — everything that produces the figures, tables and
numbers, and nothing else. The manuscript, its LaTeX sources and the manuscript-checking tooling
are not here.

---

## Contents

1. [Requirements](#1-requirements)
2. [Getting the data](#2-getting-the-data)
3. [Configuration](#3-configuration)
4. [Running the pipeline](#4-running-the-pipeline)
5. [What each stage does](#5-what-each-stage-does)
6. [Methods reference](#6-methods-reference)
7. [Sensitivity analyses](#7-sensitivity-analyses)
8. [Where the outputs land](#8-where-the-outputs-land)
9. [Figures](#9-figures)
10. [Tests](#10-tests)
11. [The two rules the code is written to](#11-the-two-rules-the-code-is-written-to)
12. [Reproducibility](#12-reproducibility)
13. [Scope and limitations](#13-scope-and-limitations)

---

## 1. Requirements

Python 3.11, managed with [uv](https://docs.astral.sh/uv/):

```bash
uv sync
```

That installs the package in editable mode along with pandas, pyarrow, pyreadstat, numpy, scipy,
scikit-learn, LightGBM, NGBoost, statsmodels, matplotlib, seaborn, shap, pyyaml and pytest.
Every command below is run through `uv run` so it picks up that environment.

## 2. Getting the data

The DHS and MICS microdata **cannot be redistributed** — both programmes' licences forbid it, and
nothing under `data/` enters version control. You must obtain them yourself:

| Source | What you need | Where it goes |
|---|---|---|
| [dhsprogram.com](https://dhsprogram.com) | The KR (children), IR (women) and, where present, HW recodes in Stata format | `data/raw/DHS_Datasets/` |
| [mics.unicef.org](https://mics.unicef.org) | Each survey's distribution zip (`ch`, `wm`, `hh`, `hl`, `bh` in SPSS format) | `data/raw/` |
| [WHO `anthro` R package source](https://cran.r-project.org/package=anthro) | The package source tree, for its LMS tables | `data/raw/anthro-master/` |

DHS access requires an approved research request; the download step reads your credentials from
the environment (below) and never writes them anywhere.

`data/raw/` is treated as **immutable evidence**. No script in this repository writes, moves,
renames or deletes anything under it. Extraction reads from `data/raw/` and writes to
`data/extracted/`; everything downstream reads from there.

The WHO 2006 LMS tables are read **at run time** from the vendored `anthro` source rather than
re-keyed into Python, so the z-score engine cannot drift from its authority.

## 3. Configuration

`config.yaml` is the single source of truth for the study design. It carries:

- **`seed`** — the one random seed for the entire project (see [Reproducibility](#12-reproducibility)).
- **`paths`** — every directory the pipeline reads or writes.
- **`train_surveys` / `external_test_surveys` / `excluded_surveys`** — the locked assignment of all
  118 surveys, each exclusion carrying its reason.
- **`covariates`** — the tiered covariate lists (structural/biological, environmental,
  sensitivity-only, excluded).
- **`analysis_specifications`** — the five frozen model specifications.
- **`model_config`** — the frozen learner configuration and quantile grid.
- **`thresholds`** — every pre-registered cut-point and quality bound.
- **`sensitivity_analyses`** — S1 through S13, each with the parameter it varies and whether it was
  pre-registered.
- **`uncertainty`** — bootstrap draws, confidence level and resampling unit.

A second file pins the rest of the design: `src/growthref/preregistration.py` holds the per-survey
counts recorded at pre-registration time. These define the S7 restriction and several design
checks, so they must stay fixed even as the exclusion cascade is regenerated. They live in code
rather than in a data file so the specification cannot drift from what applies it.

Changing any pre-registered value after modelling is a protocol deviation and is reported as one.

## 4. Running the pipeline

Run the stages in order. Each reads only the code in this repository plus the outputs of earlier
stages, so the sequence is resumable — if a stage fails, fix it and re-run from that point.

### Stage 0 — acquire, extract, inventory

```bash
export DHS_EMAIL='you@example.com'
export DHS_PASSWORD='...'
uv run python scripts/00_download_dhs.py
```

```bash
uv run python scripts/00_extract.py
uv run python scripts/00_inventory.py
uv run python scripts/00_variable_audit.py
uv run python scripts/00_survey_assignment.py
```

### Stage 1 — audit the surveys before trusting any of them

```bash
uv run python scripts/01_audit_metadata.py
uv run python scripts/03_audit_data.py
uv run python scripts/04_build_package.py
uv run python scripts/00f_verify_decisions.py
```

### Stage 2 — ingest and harmonise, with validation gates

```bash
uv run python scripts/01a_ingest_dhs.py --pilot
uv run python scripts/01b_sanity_check.py --all
uv run python scripts/01a_ingest_dhs.py --all
```

```bash
uv run python scripts/01c_mics_edu_audit.py
uv run python scripts/01d_education_map.py
uv run python scripts/01e_bh_audit.py
uv run python scripts/01f_mics_anthro_evidence.py
uv run python scripts/01g_ingest_mics.py
uv run python scripts/01h_mics_validation_gate.py
```

Run the pilot ingest and the DHS gate **before** the full ingest. The gate is what establishes
that the decimal divisors and the length/height convention are right; nothing downstream is valid
until it passes.

### Stage 3 — clean, and settle the open specification choices

```bash
uv run python scripts/02_clean.py
uv run python scripts/02c_specification_options.py
uv run python scripts/03a_decision_evidence.py
```

### Stage 4 — fit, validate, freeze, and test externally

```bash
uv run python scripts/04_validate_and_external.py
```

This is the expensive stage: leave-one-country-out across 36 countries, for several
specifications, each fitting one quantile-regression model per point of a 27-point grid. Budget
accordingly — everything after it is comparatively fast.

### Stage 5 — the substantive analyses

```bash
uv run python scripts/05_analysis.py
uv run python scripts/09_external_rowmatch.py
uv run python scripts/10_gradient_robustness.py
uv run python scripts/11_crps_vs_burden.py
uv run python scripts/16_uncertainty.py
```

### Stage 6 — figures and the final audit

```bash
uv run python scripts/06_figures.py
uv run python scripts/12_manuscript_figures.py
uv run python scripts/15_submission_assets.py
uv run python scripts/07_audit.py
uv run pytest
```

Run `07_audit.py` last. It is the end-to-end check that nothing in the preceding stages leaked a
country between train and test, transported a non-transportable covariate, or unfroze the model.
It exits non-zero if any hard check fails.

## 5. What each stage does

### Stage 0 — acquisition

| Script | Does | Writes |
|---|---|---|
| `00_download_dhs.py` | Downloads the DHS archives listed in `data/raw/urlslist_239536.txt`. Probes the first file before fetching the rest, because a failed login silently returns an HTML page with a `.zip` name. Idempotent. | `dhs_download_log.csv` |
| `00_extract.py` | Extracts only the recodes needed — DHS KR/IR/HW, MICS `ch`/`wm`/`hh`/`hl`/`bh`. Everything else stays zipped. | `extract_skiplog.csv`, `mics_extraction_status.csv` |
| `00_inventory.py` | Catalogues `data/raw/` without extracting. Flags DHS surveys missing a KR or IR. | `dhs_inventory.csv`, `mics_inventory.csv` |
| `00_variable_audit.py` | Variable availability from file metadata only — no data rows read. | `*_variable_availability.csv`, `*_variable_coverage.csv`, `surveys_missing_maternal_height.csv` |
| `00_survey_assignment.py` | Resolves the DHS/MICS country overlap so each country lands in exactly one programme. | `survey_assignment.csv`, updates `config.yaml` |

### Stage 1 — audit

| Script | Does | Writes |
|---|---|---|
| `01_audit_metadata.py` | Everything computable from metadata plus the single cheapest data read per survey: file completeness, MICS concept mapping, survey years, temporal gaps, multi-round countries. | `file_completeness.csv`, `mics_name_mapping.csv`, `dhs_survey_years.csv`, `temporal_gaps.csv`, `multiround.csv`, `survey_metadata.csv` |
| `03_audit_data.py` | Reads the microdata (chunked, column-subset) and computes the full evidence base: sample-size cascade, missingness, anthropometric quality, maternal-height quality, age distributions, calendar resolution. **Excludes nothing.** | `sample_size_evidence.csv`, `missingness_evidence.csv`, `anthropometric_quality.csv`, `age_distribution.csv`, `dhs_calendar_resolution.csv`, `zero_haz_resolution.csv` |
| `04_build_package.py` | Reshapes the audit into the per-survey evidence package the design decisions were made from. Produces no recommendation and no aggregate quality score. | `outputs/decision_package/` |
| `00f_verify_decisions.py` | Asserts the locked config agrees with the evidence and with what is on disk, then prints cohort sizes. Fails loudly. | *(console; exits non-zero on failure)* |

### Stage 2 — ingest

| Script | Does | Writes |
|---|---|---|
| `01a_ingest_dhs.py` | Harmonises each DHS survey into the fixed schema, one row per child under five, mother and household covariates merged from the IR file. | `data/interim/*.parquet`, `dhs_ingest_coverage.csv` |
| `01b_sanity_check.py` | **The DHS gate.** Three checks: comparison against DHS's published indicators; per-child reconstruction of HAZ from raw measurements through the WHO LMS tables; and a power demonstration that reruns the reconstruction under four deliberate corruptions to prove the check would actually fail. | `dhs_sanity_check_*.csv`, `dhs_lenhei_basis_check.csv` |
| `01c_mics_edu_audit.py` | Establishes from the surveys' own value labels that single-year education does not exist in MICS and that raw `welevel` codes are not comparable across surveys. | `mics_education_audit.csv` |
| `01d_education_map.py` | Resolves every DHS `v106` and MICS `welevel` category to the harmonised scales, one auditable row per survey per code. Fails on any label not in the explicit span table. | `education_level_map.csv`, `education_level_coverage.csv` |
| `01e_bh_audit.py` | Establishes that MICS `brthord` is a four-category band, not an integer rank, and reconstructs true birth order from the birth history. | `mics_birth_history_audit.csv` |
| `01f_mics_anthro_evidence.py` | Records MICS variable presence, measurement ranges, sentinel values and z-score ranges before and after sentinel removal. | `mics_anthro_evidence.csv` |
| `01g_ingest_mics.py` | Harmonises each MICS survey into the **same** schema as DHS. Applies no filter. | `data/interim/*.parquet`, `mics_ingest_coverage.csv` |
| `01h_mics_validation_gate.py` | **The MICS gate.** Same objective as the DHS gate, against each survey's own stored `HAZ2`/`WAZ2`/`WHZ2`. A data-integrity check on the harmonisation — no model is fitted and nothing is tuned. | `mics_gate_*.csv` |

### Stage 3 — clean

| Script | Does | Writes |
|---|---|---|
| `02_clean.py` | The exclusion cascade, z-score recomputation, plausibility rules and the per-survey quality scorecard. Every step records input count, output count, criterion, threshold, reason and evidence reference. | `data/processed/pooled_train.parquet`, `pooled_external.parquet`, `exclusion_cascade.csv`, `quality_scorecard.csv`, `specification_completeness.csv` |
| `02c_specification_options.py` | Measures what each still-open choice would cost — education representation, birth order, design-based inference, sentinel handling, ambiguous roster keys. Reports numbers; decides nothing. | `education_options.csv`, `birth_order_options.csv`, `design_availability.csv`, `sentinel_*.csv` |
| `03a_decision_evidence.py` | Evidence for the two open covariate decisions, fitted on DHS training data with a country-grouped split, judged on whether they move the *reference* rather than on sample size. | `decision_evidence_education.csv`, `decision_evidence_birth_order.csv` |

### Stage 4 — model

| Script | Does | Writes |
|---|---|---|
| `04_validate_and_external.py` | Internal validation, then freeze, then external evaluation — in that order, enforced by the structure of the script. No model touches MICS until every internal result is computed, and the models applied to MICS are refitted from the frozen configuration with no reference to external data. | `data/processed/chaz_train.parquet`, `chaz_external.parquet`, `main_results.csv`, `country_results.csv`, `outputs/models/frozen_model_config.json` |

### Stage 5 — analysis

| Script | Does | Writes |
|---|---|---|
| `05_analysis.py` | Reclassification WHO vs conditional, on DHS out-of-fold and on MICS; stratified reclassification; the normalising-disadvantage decomposition; characterisation of the two reclassified groups; the S1 constitutional-vs-environmental split; sensitivity analyses. | `reclassification_*.csv`, `disadvantage_gradient.csv`, `s1_*.csv`, `enriched_phenotype.csv`, `sensitivity_results.csv` |
| `09_external_rowmatch.py` | Rescores the external comparison on common support. Necessary because WHO and POOLED need only age and sex while COND also needs wealth and education, so the headline comparison would otherwise be computed on different samples for different references — and the missing rows concentrate rather than scatter. | `external_crps_rowmatched.csv`, `external_rowmatch_gap.csv`, `age_monotonicity.csv` |
| `10_gradient_robustness.py` | Asks whether the external wealth-gradient result is broad or driven by a handful of small surveys, under the pooled sample, the pre-registered S7 restriction and a per-country view. | `gradient_robustness.csv` |
| `11_crps_vs_burden.py` | Regresses the per-country accuracy gap on national stunting prevalence and mean height-for-age, on the row-matched sample. | `crps_vs_stunting_burden.csv` |
| `16_uncertainty.py` | Country-block bootstrap intervals for the accuracy quantities, design-based intervals for the flagging quantities. Verifies each pooled point estimate is exactly rebuildable from its per-country rows before resampling anything. | `uncertainty_intervals.csv` |

### Stage 6 — figures and audit

| Script | Does | Writes |
|---|---|---|
| `06_figures.py` | Table-driven figures. Reads committed CSVs, needs no model, runs in seconds. | `fig01`–`fig11` PNGs |
| `12_manuscript_figures.py` | The seven main figures. Four need refitted models — stratified reference curves, SHAP attributions, worm plots — hence the heavier dependency profile. Kept separate so the fast figures are not hostage to the slow ones. | `figure1`–`figure7` PNGs |
| `15_submission_assets.py` | Graphical abstract and study-design flow diagram. | `graphical_abstract.png`, `study_design_flow.png` |
| `07_audit.py` | Country leakage, programme separation, cohort integrity, covariate transportability, weighting and design labelling, model freeze, artifact traceability. PASS/FAIL per check. | `final_audit.csv` |

## 6. Methods reference

### The five specifications

| Name | Conditions on | Fitted? | Transportable? |
|---|---|---|---|
| `WHO` | age, sex | No — the WHO 2006 standard | Yes |
| `POOLED` | age, sex | Yes, to pooled training data | Yes |
| `COND` | age, sex, wealth quintile, urban/rural, maternal education (2-level) | Yes | Yes |
| `C_A` | age, sex, country, maternal height | Yes | **No** |
| `C_AB` | age, sex, country, maternal height, wealth quintile, region, urban/rural, maternal education | Yes | **No** |

`WHO`, `POOLED` and `COND` are the transportable set: they are evaluated out-of-country and on the
external MICS programme. `C_A` and `C_AB` contain country identity and maternal height, so they
cannot transport at all; they exist only for the S1 decomposition, and the audit checks that
neither was ever scored externally.

Country identity, region and within-country wealth score are deliberately **absent** from `COND`.
They are identifiers and within-country scalings, not transportable measurements: on held-out
countries, retaining them is worse on both proper scoring rules and materially displaces the
reference median.

### The learner

LightGBM quantile regression, frozen after selection on DHS training data alone:

```
n_estimators      300
num_leaves        31
learning_rate     0.05
min_child_samples 500
tau grid          27 points, 0.010 … 0.990 (denser in both tails)
rearrangement     sort within row (enforces monotone quantiles)
cHAZ construction linear in z, with linear tail extrapolation
```

One model is fitted per quantile. Predicted quantiles are sorted within each row to repair any
crossing, then a child's observed height is located in its own predicted distribution and mapped
to a z-score.

### Validation

Two designs, matched to what each specification can claim:

- **Leave-one-country-out**, for the transportable specifications. For each of the 36 training
  countries, fit on the other 35 and evaluate on the held-out one. This is the internal analogue of
  the external test. A random child-level split would leak country-level information into training
  and is not used.
- **5-fold cross-validation grouped by sampling cluster**, for the DHS-internal specifications.
  The country is seen — as it must be for these specifications to mean anything — but no child's
  own cluster is in its training set.

The external test is then a third, stronger design: a different survey programme, different
countries, different fieldwork.

### Evaluation

Every metric scores a predicted *distribution* against an observed height; nothing scores a
conditional mean. CRPS, pinball loss, empirical coverage of nominal centiles, and PIT-based
calibration.

Sampling weights exist in all 75 surveys, so every population-level estimate is weighted. The
clustering needed for a correct *variance* is missing in 12 MICS surveys, so the estimator
reports whether the interval it returns is design-based and never presents a non-design interval
as one.

### Reclassification and the decomposition

A child is flagged at cHAZ or HAZ below **−2.0** (sensitivity at −1.5 and −2.5). Reclassification
asks who changes side of that cut-point and in which direction; the two groups are named
`down_shift` and `up_shift` — descriptions of movement between two statistical references, never
clinical terms.

The **normalising-disadvantage decomposition** is the primary result: how much of the
socioeconomic gradient in flagging the conditional reference absorbs, measured as the
poorest-to-richest flagging ratio under each reference.

### Uncertainty

Country-block bootstrap, 2,000 draws, 95% percentile intervals. **The resampling unit is the
country**, because that is the unit both validation designs operate on. Resampling children would
answer "what if we had measured different children in these same countries", which is not the
question — the question is whether the ordering of the references survives a different draw of
countries. Before anything is resampled, each published pooled figure is checked to be exactly
rebuildable from its per-country rows, to a tolerance of 1e-9.

## 7. Sensitivity analyses

Run by `05_analysis.py` unless noted; results land in `sensitivity_results.csv`.

| | Varies | Pre-registered |
|---|---|---|
| **S1** | Conditional reference: structural-only (`C_A`) vs structural + environmental (`C_AB`). **Primary, not optional** — this is the normalising-disadvantage effect. | Yes |
| **S2** | Excludes low-quality surveys by HAZ SD, Myers index and percent flagged. | Yes |
| **S3** | Reinstates two excluded surveys with z recomputed from raw. | Yes |
| **S4** | Alternative anchor round for Kyrgyzstan, moving the country between programmes. | Yes |
| **S5** | Reclassification cut-point at −1.5 and −2.5. | Yes |
| **S6** | Reweights or caps India's ~49% contribution to the training sample. | Yes |
| **S7** | Restricts the external test to surveys with ≥ 2,000 children (29 on the pre-registered basis). Run by `10_gradient_robustness.py` on all three defensible readings of that threshold. | Yes |
| **S8** | De jure (MICS) vs de facto (DHS) population definition — reported, not refitted. | Yes |
| **S9** | The four surveys that do not reproduce their own programme's stored z-scores, kept separate by cause rather than pooled into one "failure" category. No survey-specific parameter is fitted in either the primary analysis or S9. | **No** — post-hoc |
| **S10** | Maternal education on the 3-level scale instead of the 2-level primary scale. | **No** — post-hoc |
| **S11** | Country-indexed DHS-internal specification, to quantify how much of the within-DHS fit is country identity rather than transportable context. | **No** — post-hoc |
| **S12** | Adds birth order to `COND`, on the 33 external surveys that support it. | **No** — post-hoc |
| **S13** | Excludes the 12 MICS surveys without a usable PSU or stratum. | **No** — post-hoc |

Post-hoc analyses are labelled as such everywhere they appear.

## 8. Where the outputs land

```
data/raw/          survey archives and the vendored WHO anthro source — READ ONLY
data/extracted/    unzipped survey files
data/interim/      one harmonised parquet per survey
data/processed/    pooled cohorts and per-child conditional scores
outputs/manifests/ inventories and audit tables
outputs/tables/    result tables
outputs/figures/   figures, 300 dpi PNG
outputs/models/    the frozen model configuration
```

All of `data/` and `outputs/` is git-ignored: the microdata cannot be redistributed, and
everything derived from it regenerates from the code here.

Repository layout:

```
config.yaml         seed, paths, survey assignment, specifications, thresholds, sensitivity plan
src/growthref/      the importable package — all logic, all of it unit-testable
scripts/            numbered entry points — I/O and orchestration only
tests/              pytest suite
```

Anything that could be unit-tested lives in the package rather than in a script. The package
modules are `who_lms` (the WHO z-score engine), `ingest_dhs` / `ingest_mics`, `clean`, `quality`,
`references` (the three growth references), `evaluate`, `reclassify`, `education`,
`birth_history`, `calendar_resolve`, `assignment`, `metadata`, `mics_map`, `naming`,
`audit_stats`, `evidence` and `preregistration`.

## 9. Figures

| Figure | Produced by |
|---|---|
| `figure1_reference_curves` — reference curves by maternal-height tertile | `12_manuscript_figures.py` |
| `figure2_calibration_worm` — worm plots | `12_manuscript_figures.py` |
| `figure3_alluvial` — reclassification flow | `12_manuscript_figures.py` |
| `figure4_gradient` — the disadvantage gradient | `12_manuscript_figures.py` |
| `figure5_crps_vs_burden` — accuracy gap against stunting burden | `12_manuscript_figures.py` |
| `figure6_upshift_forest` — up-shift group, per country | `12_manuscript_figures.py` |
| `figure7_shap` — SHAP attributions at two quantiles | `12_manuscript_figures.py` |
| `fig01_study_flow`, `fig02_cohort_composition` | `06_figures.py` |
| `fig03_anthropometric_validation` — both reproduction gates | `06_figures.py` |
| `fig04_reference_curves`, `fig05a`/`fig05b_score_distributions` | `06_figures.py` |
| `fig06_calibration`, `fig07_reclassification` | `06_figures.py` |
| `fig08_disadvantage_gradient`, `fig09_country_performance` | `06_figures.py` |
| `fig10_s1_decomposition`, `fig11_sensitivity` | `06_figures.py` |
| `graphical_abstract`, `study_design_flow` | `15_submission_assets.py` |

Every figure is drawn from a committed artifact under `outputs/tables/` or from the saved
per-child scores. No figure contains a number that is not in an artifact.

## 10. Tests

```bash
uv run pytest
```

174 tests covering the WHO z-score engine, both ingests, the cleaning cascade, the quality
diagnostics, the reference models and the conditional z-score, the evaluation metrics, the
reclassification analysis, the education and birth-order derivations, calendar resolution, and
the filename and metadata parsers.

The z-score engine's tests deserve a note: they pin the behaviours that a from-memory
reimplementation gets wrong, each checked against the vendored WHO `anthro` source rather than
against a remembered convention.

## 11. The two rules the code is written to

Both exist because violating either one silently produces plausible-looking garbage, which is the
dominant failure mode of a project like this.

**Never infer a variable's meaning from memory.** Every decimal divisor, categorical decoding and
design variable is transcribed from the *Guide to DHS Statistics* or from the survey's own
embedded codebook. Divisors live in a single module-level dict rather than scattered through the
ingest. This is what caught MICS `brthord`: it is labelled "Birth order" and looks like DHS
`bord`, but its own value labels are `{1: '1', 2: '2-3', 3: '4-6', 4: '7+'}` — a four-category
band. Treating it as an integer rank agrees with the truth only 39–84% of the time, because ranks
1 and 2 coincide with bands 1 and 2 while higher ranks do not. Using it would have compared a band
code against a count across programmes.

**Every merge and every filter logs its row counts.** Input count, output count, and for merges
the match rate. No row is dropped silently, and the exclusion cascade records the criterion,
threshold, reason and evidence reference for every step. This is how a join key that half-fails,
or a filter that quietly deletes a country, gets caught.

Two structural rules follow from the same instinct. Individual-level quality never triggers a
survey-level exclusion — the cascade acts on rows, and the quality scorecard produces a
*recommendation* that nothing downstream reads. And the evidence stages decide nothing: they
measure what each option would cost and stop there.

## 12. Reproducibility

**One seed.** Every RNG — numpy, scikit-learn, LightGBM, NGBoost, every train/test split, every
bootstrap — draws from `seed:` in `config.yaml`. There are no hard-coded seeds anywhere in the
code, so changing that one value changes the whole pipeline reproducibly.

**One frozen configuration.** The learner configuration was chosen on DHS training data alone and
written to `outputs/models/frozen_model_config.json` at the freeze point. `07_audit.py` verifies
that what was applied to MICS matches what was frozen.

**Ordering is enforced, not assumed.** Every internal result is computed before any model touches
MICS, and that ordering is a property of the script structure rather than of the operator running
things in the right sequence.

**Stage 4 is the cost centre.** Leave-one-country-out across 36 countries, several specifications,
one model per quantile per fold. Everything else is fast by comparison.

## 13. Scope and limitations

This is a reference-model and screening-prioritisation study.

The survey data contain anthropometric measurements and **no clinical diagnostic labels**. No
diagnostic performance is claimed, no causal claim is made, and a conditional z-score is never
described as indicating disease. **Statistical expectedness is not clinical normality.** A child
in the up-shift group is short relative to the stated conditional distribution and nothing more:
no endocrine, genetic or clinical inference is available from survey anthropometry, and none is
made.

The conditional reference describes attained height in populations as they are, including their
deprivation. That is the point of the comparison — and also its central ethical tension, which the
S1 decomposition exists to measure rather than to obscure.

Twelve MICS surveys lack a usable PSU or stratum, so their intervals are not design-based; this is
labelled wherever it applies and is the subject of S13. Maternal education is harmonised to a
coarser scale than pre-registered, because a finer one is not expressible in MICS; that deviation
and its consequences are measured in `education_options.csv` and varied in S10.

---

### One known gap

`scripts/15_submission_assets.py` reads one quantity from `outputs/tables/claim_verification.csv`,
which was produced by the manuscript-verification tooling that is not part of this repository.
Every other figure and table regenerates from the stages above alone.
