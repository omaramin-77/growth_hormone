#!/usr/bin/env python
"""Runs the exclusion cascade, recomputes z-scores, and builds the per-survey quality scorecard.
Writes the pooled DHS and MICS analysis cohorts to data/processed/ and the full audit trail to
outputs/tables/.
"""

from __future__ import annotations

from pathlib import Path

import pandas as pd
import yaml

from growthref import quality
from growthref.clean import run_cascade, specification_completeness

REPO_ROOT = Path(__file__).resolve().parents[1]
INTERIM = REPO_ROOT / "data" / "interim"
PROCESSED = REPO_ROOT / "data" / "processed"
TABLES = REPO_ROOT / "outputs" / "tables"

#: Specifications whose completeness is accounted for. C_A / C_AB / REDUCED / FULL come from
#: config model_variants; the education and birth-order variants are the alternatives Phase 2 is
#: asked to quantify before any of them is locked.
def _variants(cfg: dict) -> dict[str, list[str]]:
    base = {name: list(cols) for name, cols in cfg["model_variants"].items()}
    reduced = base["REDUCED"]
    c_ab = base["C_AB"]
    return {
        **base,
        # Education alternatives (Phase 2 requirement 3).
        "REDUCED_edu2": [c if c != "mother_edu_level3" else "mother_edu_level2" for c in reduced],
        "REDUCED_edu4": [c if c != "mother_edu_level3" else "mother_edu_level4" for c in reduced],
        "REDUCED_no_edu": [c for c in reduced if c != "mother_edu_level3"],
        "C_AB_edu2": [c if c != "mother_edu_level3" else "mother_edu_level2" for c in c_ab],
        "C_AB_no_edu": [c for c in c_ab if c != "mother_edu_level3"],
        # Birth-order alternatives (Phase 2 requirement 4).
        "REDUCED_no_birth_order": [c for c in reduced if c != "birth_order"],
        "C_AB_no_birth_order": [c for c in c_ab if c != "birth_order"],
    }


def main() -> int:
    cfg = yaml.safe_load((REPO_ROOT / "config.yaml").read_text(encoding="utf-8"))
    PROCESSED.mkdir(parents=True, exist_ok=True)
    TABLES.mkdir(parents=True, exist_ok=True)
    variants = _variants(cfg)

    cohorts = {
        "train": ("DHS", cfg["train_surveys"], "pooled_train.parquet"),
        "external": ("MICS", cfg["external_test_surveys"], "pooled_external.parquet"),
    }

    cascade_rows: list[dict] = []
    scorecard_rows: list[dict] = []
    completeness_rows: list[dict] = []
    missing_inputs: list[str] = []

    for cohort, (programme, surveys, filename) in cohorts.items():
        frames: list[pd.DataFrame] = []
        print(f"\n{'=' * 90}\n{cohort.upper()} ({programme}) — {len(surveys)} surveys\n{'=' * 90}")
        for survey in surveys:
            path = INTERIM / f"{survey}.parquet"
            if not path.exists():
                missing_inputs.append(survey)
                print(f"  {survey}: MISSING {path.name} — run the ingest first")
                continue
            raw = pd.read_parquet(path)
            cleaned, rows = run_cascade(raw, cfg)
            cascade_rows.extend(rows)

            # % flagged is measured against the step-10 input, which is what MR16 means by
            # "the percentage of flagged cases in the data" (quality_criteria.md §4).
            step10 = next(r for r in rows if r["order"] == 10)
            scorecard_rows.append(quality.scorecard(
                cleaned, n_before_flags=step10["n_in"], n_flagged=step10["n_dropped"]))

            spec = specification_completeness(cleaned, variants)
            spec.insert(0, "survey", survey)
            spec.insert(0, "programme", programme)
            completeness_rows.append(spec)
            frames.append(cleaned)
            print(f"  {survey:32s} {len(raw):>7,} -> {len(cleaned):>7,} "
                  f"({100 * len(cleaned) / len(raw):5.1f}% retained)")

        if frames:
            pooled = pd.concat(frames, ignore_index=True)
            pooled.to_parquet(PROCESSED / filename, index=False)
            print(f"\n  wrote {filename}: {len(pooled):,} children across {len(frames)} surveys")

    cascade = pd.DataFrame(cascade_rows)
    cascade.to_csv(TABLES / "exclusion_cascade.csv", index=False)
    score = pd.DataFrame(scorecard_rows)
    score.to_csv(TABLES / "quality_scorecard.csv", index=False)
    completeness = pd.concat(completeness_rows, ignore_index=True)
    completeness.to_csv(TABLES / "specification_completeness.csv", index=False)

    # ---- pooled cascade summary -------------------------------------------
    print(f"\n\n{'#' * 100}\n# EXCLUSION CASCADE — pooled by programme\n{'#' * 100}")
    for programme in ("DHS", "MICS"):
        sub = cascade[cascade["programme"] == programme]
        if sub.empty:
            continue
        agg = (sub.groupby(["order", "step", "criterion", "threshold"], as_index=False)
               .agg(n_in=("n_in", "sum"), n_out=("n_out", "sum"), n_dropped=("n_dropped", "sum"))
               .sort_values("order"))
        start = int(agg.loc[agg["order"] == 0, "n_out"].iloc[0])
        agg["pct_of_start"] = (100 * agg["n_out"] / start).round(2)
        agg["pct_dropped"] = (100 * agg["n_dropped"] / start).round(3)
        print(f"\n{programme} (start N = {start:,})")
        print(agg[["order", "step", "threshold", "n_in", "n_out", "n_dropped",
                   "pct_dropped", "pct_of_start"]].to_string(index=False))

    # ---- quality scorecard --------------------------------------------------
    print(f"\n\n{'#' * 100}\n# QUALITY SCORECARD (descriptive — nothing is excluded on this)\n"
          f"{'#' * 100}")
    with pd.option_context("display.max_columns", None, "display.width", 250,
                           "display.max_rows", None):
        cols = ["programme", "survey", "n_analysed", "haz_mean", "haz_sd", "pct_flagged",
                "myers_height", "myers_age_months", "haz_slope_per_year",
                "pct_missing_maternal_height", "severity", "recommendation"]
        print(score[cols].to_string(index=False))
    print(f"\nSeverity: {score['severity'].value_counts().to_dict()}")
    flagged = score[score["severity"] != "none"]
    if len(flagged):
        print("Surveys with a quality concern (RECORDED, NOT EXCLUDED — they remain in the "
              "primary analysis; config S2 is the labelled alternative):")
        for _, r in flagged.iterrows():
            print(f"  {r['survey']:8s} [{r['severity']:8s}] {r['concerns']}")

    if missing_inputs:
        print(f"\n!! {len(missing_inputs)} survey(s) had no interim parquet: {missing_inputs}")
    print(f"\nWrote 3 tables to {TABLES}")
    return 1 if missing_inputs else 0


if __name__ == "__main__":
    raise SystemExit(main())
