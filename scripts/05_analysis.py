#!/usr/bin/env python
"""Reclassification between the WHO and conditional references, the normalising-disadvantage
decomposition, the constitutional-versus-environmental split, and the pre-specified sensitivity
analyses. Writes the reclassification, gradient and sensitivity tables.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd
import yaml

from growthref import evaluate, reclassify, references

REPO_ROOT = Path(__file__).resolve().parents[1]
PROCESSED = REPO_ROOT / "data" / "processed"
TABLES = REPO_ROOT / "outputs" / "tables"

#: Surveys whose reproduction against their own programme's z-scores misses the gate (S9).
S9_SURVEYS = ["ML8A", "MW81", "CUB_2019_MICS6_v01_M", "IRQ_2018_MICS6_v01_M"]
#: Surveys flagged by the MR16 quality bands (S2).
S2_SURVEYS = ["EG61", "KH82", "TL71", "TR71", "VUT_2023_MICS6_v01_M"]


def _log(msg: str = "") -> None:
    print(msg, flush=True)


def _headline(df: pd.DataFrame, label: str, cutpoint: float) -> dict:
    table = reclassify.reclassification_table(df, "chaz_WHO", "chaz_COND", cutpoint)
    if not table:
        return {}
    return {"analysis": label, "n": table["n_compared"],
            "who_flagged_pct": table["who_flagged_pct"],
            "cond_flagged_pct": table["cond_flagged_pct"],
            "down_shift_pct": table["down_shift"]["pct_weighted"],
            "up_shift_pct": table["up_shift"]["pct_weighted"],
            "pct_reclassified": table["pct_reclassified"],
            "net_change_pct": table["net_change_pct"]}


def main() -> int:
    cfg = yaml.safe_load((REPO_ROOT / "config.yaml").read_text(encoding="utf-8"))
    cut = float(cfg["thresholds"]["reclass_cutpoint"])
    TABLES.mkdir(parents=True, exist_ok=True)

    train = pd.read_parquet(PROCESSED / "chaz_train.parquet")
    external = pd.read_parquet(PROCESSED / "chaz_external.parquet")
    _log("=" * 100)
    _log("PHASES 7-8 — RECLASSIFICATION AND SENSITIVITY")
    _log("=" * 100)
    _log(f"DHS out-of-fold: {len(train):,}   MICS external: {len(external):,}   cut-point {cut}")

    cohorts = {"DHS (leave-one-country-out)": train, "MICS (external test)": external}

    # ---- 1. headline reclassification -------------------------------------
    _log("\n" + "-" * 100)
    _log("1. RECLASSIFICATION — WHO vs the conditional reference")
    _log("-" * 100)
    headline_rows = [r for label, df in cohorts.items()
                     if (r := _headline(df, label, cut))]
    headline = pd.DataFrame(headline_rows)
    headline.to_csv(TABLES / "reclassification_headline.csv", index=False)
    with pd.option_context("display.width", 250, "display.max_columns", None):
        _log(headline.to_string(index=False))

    # Full 2x2 tables.
    detail_rows = []
    for label, df in cohorts.items():
        table = reclassify.reclassification_table(df, "chaz_WHO", "chaz_COND", cut)
        for cell in ("both_flagged", "neither_flagged", "down_shift", "up_shift"):
            detail_rows.append({"analysis": label, "cell": cell,
                                "n": table[cell]["n"], "pct_weighted": table[cell]["pct_weighted"]})
    pd.DataFrame(detail_rows).to_csv(TABLES / "reclassification_2x2.csv", index=False)

    # ---- 2. stratified ----------------------------------------------------
    _log("\n" + "-" * 100)
    _log("2. STRATIFIED RECLASSIFICATION")
    _log("-" * 100)
    strata_frames = []
    for label, df in cohorts.items():
        for by in ("wealth_quintile", "mother_edu_level2", "urban_rural", "child_sex"):
            if by not in df.columns:
                continue
            part = reclassify.stratified_reclassification(df, "chaz_WHO", "chaz_COND", by, cut)
            if not part.empty:
                part.insert(0, "analysis", label)
                strata_frames.append(part)
    strat = pd.concat(strata_frames, ignore_index=True)
    strat.to_csv(TABLES / "reclassification_stratified.csv", index=False)
    _log(strat[strat.stratifier == "wealth_quintile"].to_string(index=False))

    # ---- 3. the normalising-disadvantage decomposition --------------------
    _log("\n" + "-" * 100)
    _log("3. NORMALISING DISADVANTAGE — flagged share by wealth quintile, per reference")
    _log("-" * 100)
    grad_frames = []
    for label, df in cohorts.items():
        cols = {name[5:]: name for name in df.columns if name.startswith("chaz_")}
        # Common support, as for every other between-reference comparison in this study. Each
        # column of this table would otherwise have its own denominator -- WHO over every child
        # with a wealth quintile, COND over the subset it can score -- and the external Q1:Q5
        # ratio came out 2.43 here against 2.48 everywhere else (DEVIATIONS D26).
        table = reclassify.disadvantage_gradient(df[df.chaz_COND.notna()], cols,
                                                 "wealth_quintile", cut)
        table.insert(0, "analysis", label)
        grad_frames.append(table)
        _log(f"\n  {label}")
        _log(table.drop(columns=["analysis"]).to_string(index=False))
        for ref in cols:
            key = f"gradient_{ref}"
            if key in table.attrs:
                _log(f"    gradient (Q1 - Q5) under {ref:8s}: "
                     f"{table.attrs[key]:+.2f} percentage points")
    gradient = pd.concat(grad_frames, ignore_index=True)
    gradient.to_csv(TABLES / "disadvantage_gradient.csv", index=False)

    # ---- 4. characterise the reclassified groups --------------------------
    _log("\n" + "-" * 100)
    _log("4. WHO ARE THE RECLASSIFIED CHILDREN?")
    _log("-" * 100)
    char_frames = []
    variables = ["child_age_months", "haz", "whz", "wealth_quintile", "mother_edu_level2",
                 "mother_height_cm", "birth_order"]
    for label, df in cohorts.items():
        ok = df["chaz_WHO"].notna() & df["chaz_COND"].notna()
        sub = df.loc[ok]
        for group, mask in (
            ("down_shift", (sub["chaz_WHO"] < cut) & (sub["chaz_COND"] >= cut)),
            ("up_shift", (sub["chaz_WHO"] >= cut) & (sub["chaz_COND"] < cut)),
        ):
            part = reclassify.characterise(sub, mask, variables)
            part.insert(0, "group", group)
            part.insert(0, "analysis", label)
            char_frames.append(part)
    pd.concat(char_frames, ignore_index=True).to_csv(
        TABLES / "reclassification_groups.csv", index=False)
    _log("  written to reclassification_groups.csv")

    # ---- 5. enriched descriptive phenotype --------------------------------
    _log("\n" + "-" * 100)
    _log("5. LOW CONDITIONAL HEIGHT-FOR-AGE AND NOT WASTED (descriptive)")
    _log("-" * 100)
    ep_rows = []
    for label, df in cohorts.items():
        got = reclassify.enriched_phenotype(df, "chaz_COND", "whz", cut)
        if got:
            ep_rows.append({"analysis": label, **got})
            _log(f"  {label}: {got['n']:,} children ({got['pct_weighted']:.3f}% weighted)")
    pd.DataFrame(ep_rows).to_csv(TABLES / "enriched_phenotype.csv", index=False)

    # ---- 6. S1: constitutional vs environmental (DHS-internal) -----------
    _log("\n" + "-" * 100)
    _log("6. S1 — CONSTITUTIONAL (C_A) vs ENVIRONMENTAL (C_AB), DHS-internal")
    _log("-" * 100)
    s1_rows = []
    if {"chaz_C_A", "chaz_C_AB"} <= set(train.columns):
        for ref in ("C_A", "C_AB"):
            table = reclassify.reclassification_table(train, "chaz_WHO", f"chaz_{ref}", cut)
            if table:
                s1_rows.append({"reference": ref, "n": table["n_compared"],
                                "flagged_pct": table["cond_flagged_pct"],
                                "down_shift_pct": table["down_shift"]["pct_weighted"],
                                "up_shift_pct": table["up_shift"]["pct_weighted"]})
        pair = reclassify.reclassification_table(train, "chaz_C_A", "chaz_C_AB", cut)
        if pair:
            s1_rows.append({"reference": "C_A -> C_AB (direct)", "n": pair["n_compared"],
                            "flagged_pct": pair["cond_flagged_pct"],
                            "down_shift_pct": pair["down_shift"]["pct_weighted"],
                            "up_shift_pct": pair["up_shift"]["pct_weighted"]})
        s1 = pd.DataFrame(s1_rows)
        s1.to_csv(TABLES / "s1_constitutional_vs_environmental.csv", index=False)
        _log(s1.to_string(index=False))
        gradient_cols = {"C_A": "chaz_C_A", "C_AB": "chaz_C_AB", "WHO": "chaz_WHO"}
        s1_grad = reclassify.disadvantage_gradient(train, gradient_cols, "wealth_quintile", cut)
        s1_grad.to_csv(TABLES / "s1_disadvantage_gradient.csv", index=False)
        _log("\n  flagged share by wealth quintile under each DHS-internal reference:")
        _log(s1_grad.to_string(index=False))
    else:
        _log("  C_A / C_AB scores absent — run scripts/04_validate_and_external.py first")

    # ---- 7. sensitivity ---------------------------------------------------
    _log("\n" + "-" * 100)
    _log("7. SENSITIVITY ANALYSES")
    _log("-" * 100)
    sens_rows = []
    primary_ext = _headline(external, "primary", cut)
    primary_dhs = _headline(train, "primary", cut)
    sens_rows.append({"analysis": "PRIMARY", "cohort": "MICS external", **primary_ext})
    sens_rows.append({"analysis": "PRIMARY", "cohort": "DHS LOCO", **primary_dhs})

    def add(tag: str, cohort: str, df: pd.DataFrame, note: str) -> None:
        got = _headline(df, tag, cut)
        if got:
            base = primary_ext if "MICS" in cohort else primary_dhs
            got.update({"analysis": tag, "cohort": cohort, "note": note,
                        "abs_change_up_shift": round(
                            got["up_shift_pct"] - base["up_shift_pct"], 4),
                        "rel_change_up_shift_pct": (
                            round(100 * (got["up_shift_pct"] - base["up_shift_pct"])
                                  / base["up_shift_pct"], 2) if base["up_shift_pct"] else np.nan)})
            sens_rows.append(got)

    add("S2", "MICS external", external[~external.survey_code.isin(S2_SURVEYS)],
        "drop MR16 quality-flagged surveys")
    add("S2", "DHS LOCO", train[~train.survey_code.isin(S2_SURVEYS)],
        "drop MR16 quality-flagged surveys")
    add("S9", "MICS external", external[~external.survey_code.isin(S9_SURVEYS)],
        "drop anthropometric-reproduction exceptions")
    add("S9", "DHS LOCO", train[~train.survey_code.isin(S9_SURVEYS)],
        "drop anthropometric-reproduction exceptions")
    if "design_based_ci_available" in external.columns:
        add("S13", "MICS external", external[external.design_based_ci_available],
            "restrict to surveys supporting design-based intervals")
    add("S5_cut_-1.5", "MICS external", external, "cut-point -1.5")
    add("S5_cut_-2.5", "MICS external", external, "cut-point -2.5")

    # S5 needs its own cut-points, so recompute those two rows properly.
    for alt in cfg["thresholds"]["reclass_sensitivity_cutpoints"]:
        got = _headline(external, f"S5_cut_{alt}", float(alt))
        got.update({"analysis": f"S5 (cut {alt})", "cohort": "MICS external",
                    "note": f"reclassification cut-point {alt}"})
        sens_rows.append(got)
    sens_rows = [r for r in sens_rows if not str(r.get("analysis", "")).startswith("S5_cut")]

    sens = pd.DataFrame(sens_rows)
    sens.to_csv(TABLES / "sensitivity_results.csv", index=False)
    with pd.option_context("display.width", 250, "display.max_columns", None):
        _log(sens.to_string(index=False))

    moved = sens[sens.get("rel_change_up_shift_pct").abs() > 20] if "rel_change_up_shift_pct" \
        in sens.columns else pd.DataFrame()
    _log(f"\n  sensitivities moving the up-shift prevalence by more than 20%: {len(moved)}")
    if len(moved):
        _log(moved[["analysis", "cohort", "up_shift_pct", "rel_change_up_shift_pct"]]
             .to_string(index=False))

    _log(f"\nWrote analysis tables to {TABLES}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
