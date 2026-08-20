#!/usr/bin/env python
"""Runs the DHS ingest over a six-survey pilot set (--pilot) or over every training survey (--all).
The full run writes one harmonised parquet per survey to data/interim/.
"""

from __future__ import annotations

import argparse
from pathlib import Path

import pandas as pd
import yaml

from growthref.ingest_dhs import SCHEMA, load_dhs_survey

REPO_ROOT = Path(__file__).resolve().parents[1]
MANIFESTS = REPO_ROOT / "outputs" / "manifests"
INTERIM = REPO_ROOT / "data" / "interim"

# Pilot set (per Phase 1a instruction): span regions, include the largest survey (IA7E) and the
# one survey with v116 fully missing (BO51).
PILOT = ["EG61", "NG8B", "IA7E", "PE6I", "BD81", "BO51"]

# Report-only identity columns. Kept separate from the SCHEMA coverage columns so a schema column
# of the same name cannot overwrite the identity value in the coverage table.
_ID_COLS = ["survey", "iso3", "year", "n_rows"]


def _load_config() -> dict:
    return yaml.safe_load((REPO_ROOT / "config.yaml").read_text(encoding="utf-8"))


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    grp = ap.add_mutually_exclusive_group()
    grp.add_argument("--pilot", action="store_true", help="run the six-survey pilot (default)")
    grp.add_argument("--all", action="store_true", help="run all config train_surveys and write parquet")
    args = ap.parse_args()

    cfg = _load_config()
    full = bool(args.all)
    surveys = list(cfg["train_surveys"]) if full else PILOT
    label = "FULL (train_surveys)" if full else "PILOT"

    MANIFESTS.mkdir(parents=True, exist_ok=True)
    if full:
        INTERIM.mkdir(parents=True, exist_ok=True)

    reports: list[dict] = []
    coverage_rows: list[dict] = []
    failures: list[tuple[str, str]] = []

    for code in surveys:
        print(f"\n{'=' * 70}\n{code}\n{'=' * 70}")
        try:
            df = load_dhs_survey(code)
        except Exception as exc:  # recorded, never swallowed — a failed survey is a finding
            print(f"[ingest-dhs] {code}: FAILED — {type(exc).__name__}: {exc}")
            failures.append((code, f"{type(exc).__name__}: {exc}"))
            continue
        rep = df.attrs["report"]
        reports.append(rep)
        row = {"survey": code, "iso3": rep["country_iso3"],
               "year": rep["survey_year"], "n_rows": rep["n_rows"]}
        for col in SCHEMA:
            row[f"pct_{col}"] = rep["coverage"][col]["pct_non_missing"]
        coverage_rows.append(row)
        if full:
            out_path = INTERIM / f"{code}.parquet"
            df.to_parquet(out_path, index=False)
            print(f"[ingest-dhs] {code}: wrote {out_path} ({len(df):,} rows)")

    cov = pd.DataFrame(coverage_rows)
    cov_name = "dhs_ingest_coverage.csv" if full else "dhs_ingest_pilot_coverage.csv"
    cov.to_csv(MANIFESTS / cov_name, index=False)

    # ---- Per-survey headline: rows, merge rate, fallbacks, b19 disagreement, age-days source ----
    print(f"\n\n{'#' * 100}\n# {label} SUMMARY\n{'#' * 100}")
    summary = pd.DataFrame([{
        "survey": r["survey_code"],
        "iso3": r["country_iso3"],
        "year": r["survey_year"],
        "n_rows": r["n_rows"],
        "n_kr": r["n_kr"],
        "n_ir": r["n_ir"],
        "merge_rate": f"{r['merge_rate']:.4%}",
        "psu_source": r["psu_source"],
        "strata_source": r["strata_source"],
        "b19_disagree": ("b19 absent" if r["b19_disagreement_rate"] is None
                         else f"{r['b19_disagreement_rate']:.4%} (n={r['b19_n_compared']})"),
        "calendar": r["calendar_system"],
        "age_days_src": ", ".join(f"{k}={v}" for k, v in sorted(r["age_days_sources"].items())),
    } for r in reports])
    with pd.option_context("display.max_columns", None, "display.width", 250):
        print(summary.to_string(index=False))
    summary.to_csv(MANIFESTS / ("dhs_ingest_summary.csv" if full
                                else "dhs_ingest_pilot_summary.csv"), index=False)

    # ---- Missing optional columns per survey (recorded, never silently dropped) ----
    print("\nMissing optional source vars (-> NA columns):")
    for r in reports:
        miss = list(r["kr_missing_vars"]) + list(r["ir_missing_vars"])
        print(f"  {r['survey_code']}: {miss if miss else 'none'}")

    # ---- Coverage table: percent non-missing per column ----
    print("\n\nCOVERAGE - percent non-missing per schema column")
    covi = cov.set_index("survey")
    disp = covi[[f"pct_{c}" for c in SCHEMA]].T
    disp.index = [i[4:] for i in disp.index]
    with pd.option_context("display.max_columns", None, "display.width", 250,
                           "display.max_rows", None):
        print(disp.to_string())
    print("\nn_rows: " + ", ".join(f"{s}={int(covi.loc[s, 'n_rows']):,}" for s in covi.index))
    print(f"TOTAL rows ingested: {int(covi['n_rows'].sum()):,} across {len(covi)} surveys")

    # ---- Departures from the pilot pattern (flagged, not acted on) ----
    if full and not summary.empty:
        print("\nFLAGS (departures worth inspecting):")
        flagged = False
        for r in reports:
            notes = []
            if r["merge_rate"] < 0.99:
                notes.append(f"merge rate {r['merge_rate']:.2%}")
            hgt = r["coverage"]["child_height_cm"]["pct_non_missing"]
            if hgt < 50:
                notes.append(f"child_height_cm only {hgt}% non-missing")
            mh = r["coverage"]["mother_height_cm"]["pct_non_missing"]
            if mh < 50:
                notes.append(f"mother_height_cm only {mh}% non-missing")
            if r["age_days_sources"].get("months_x_30.4375", 0) > 0.01 * r["n_rows"]:
                notes.append("age-in-days largely reconstructed from months")
            if r["psu_source"] != "v021" or not r["strata_source"].startswith("v023"):
                notes.append(f"design fallback: psu={r['psu_source']}, strata={r['strata_source']}")
            if notes:
                flagged = True
                print(f"  {r['survey_code']}: " + "; ".join(notes))
        if not flagged:
            print("  none")

    if failures:
        print(f"\n{'!' * 78}\nFAILED SURVEYS ({len(failures)}):")
        for code, msg in failures:
            print(f"  {code}: {msg}")
        print("!" * 78)

    print(f"\nWrote {MANIFESTS / cov_name}")
    if not full:
        print("\nSTOP: pilot complete. Run scripts/01b_sanity_check.py before the full ingest.")
    return 1 if failures else 0


if __name__ == "__main__":
    raise SystemExit(main())
