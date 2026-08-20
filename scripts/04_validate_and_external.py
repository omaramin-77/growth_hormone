#!/usr/bin/env python
"""Internal validation, model freeze, and external MICS evaluation, in that order. Transportable
specifications are validated leave-one-country-out and DHS-internal specifications by cluster-
grouped 5-fold cross-validation; the frozen models are then refitted and applied to MICS.
"""

from __future__ import annotations

import hashlib
import json
import time
from pathlib import Path

import numpy as np
import pandas as pd
import yaml

from growthref import evaluate, references

REPO_ROOT = Path(__file__).resolve().parents[1]
PROCESSED = REPO_ROOT / "data" / "processed"
TABLES = REPO_ROOT / "outputs" / "tables"
MODELS = REPO_ROOT / "outputs" / "models"


def _log(msg: str = "") -> None:
    print(msg, flush=True)


def build_model(name: str, covariates: list[str], cfg: dict) -> object:
    """A reference from the frozen configuration. ``WHO`` is fixed and takes no covariates."""
    if name == "WHO":
        return references.WHOReference()
    mc = cfg["model_config"]
    return references.QuantileGBM(
        covariates=list(covariates), seed=int(cfg["seed"]), name=name,
        n_estimators=int(mc["n_estimators"]), num_leaves=int(mc["num_leaves"]),
        learning_rate=float(mc["learning_rate"]),
        min_child_samples=int(mc["min_child_samples"]),
        who_offset=bool(mc["who_offset"]),
    )


def score(model, train: pd.DataFrame, test: pd.DataFrame) -> tuple[np.ndarray, np.ndarray]:
    """Fit (unless fixed) and return ``(quantiles, chaz)`` on the test rows."""
    if not isinstance(model, references.WHOReference):
        model.fit(train)
    q = model.predict_quantiles(test)
    z = references.chaz(test["child_height_cm"].to_numpy(dtype=float), q, references.TAU_GRID)
    return q, z


def metrics_row(name: str, split: str, test: pd.DataFrame, q: np.ndarray,
                z: np.ndarray) -> dict:
    weights = test["sample_weight"].to_numpy(dtype=float)
    row = evaluate.evaluate_reference(
        test["child_height_cm"].to_numpy(dtype=float), q, references.TAU_GRID, z, weights)
    row.update({"specification": name, "split": split})
    return row


def leave_one_country_out(spec_name: str, covariates: list[str], train_all: pd.DataFrame,
                          cfg: dict) -> tuple[pd.Series, list[dict]]:
    """Out-of-fold cHAZ and per-country metrics for one transportable specification."""
    needed = [c for c in covariates if c in train_all.columns]
    usable = train_all.dropna(subset=needed) if needed else train_all
    out = pd.Series(np.nan, index=train_all.index, dtype=float)
    rows: list[dict] = []
    countries = sorted(usable["country_iso3"].unique())
    for i, country in enumerate(countries, 1):
        is_test = usable["country_iso3"] == country
        train, test = usable[~is_test], usable[is_test]
        if len(test) < 50 or len(train) < 1000:
            continue
        model = build_model(spec_name, needed, cfg)
        q, z = score(model, train, test)
        out.loc[test.index] = z
        row = metrics_row(spec_name, "LOCO", test, q, z)
        row.update({"country_iso3": country, "survey_code": test["survey_code"].iloc[0]})
        rows.append(row)
        if i % 6 == 0 or i == len(countries):
            _log(f"      {spec_name} LOCO {i}/{len(countries)} countries")
    return out, rows


def grouped_cv(spec_name: str, covariates: list[str], train_all: pd.DataFrame, cfg: dict,
               n_folds: int = 5) -> tuple[pd.Series, list[dict]]:
    """Out-of-fold cHAZ for a DHS-internal specification, folds grouped by sampling cluster.

    Country must be seen for these specifications to be meaningful, so folds are *not* grouped by
    country. They are grouped by ``survey_code`` + ``cluster`` so that a child never appears in a
    fold that also contains its own sampling cluster — which would leak the local environment.
    """
    needed = [c for c in covariates if c in train_all.columns]
    usable = train_all.dropna(subset=needed)
    out = pd.Series(np.nan, index=train_all.index, dtype=float)
    rows: list[dict] = []
    if usable.empty:
        return out, rows
    key = usable["survey_code"].astype(str) + "|" + usable["cluster"].astype(str)
    codes = pd.factorize(key)[0]
    rng = np.random.default_rng(int(cfg["seed"]))
    fold_of_group = rng.integers(0, n_folds, codes.max() + 1)
    fold = fold_of_group[codes]
    for f in range(n_folds):
        train, test = usable[fold != f], usable[fold == f]
        if len(test) < 50:
            continue
        model = build_model(spec_name, needed, cfg)
        q, z = score(model, train, test)
        out.loc[test.index] = z
        rows.append(metrics_row(spec_name, "CV-cluster", test, q, z) | {"fold": f})
        _log(f"      {spec_name} fold {f + 1}/{n_folds}")
    return out, rows


def main() -> int:
    cfg = yaml.safe_load((REPO_ROOT / "config.yaml").read_text(encoding="utf-8"))
    specs = cfg["analysis_specifications"]
    transportable = cfg["transportable_specifications"]
    internal = cfg["dhs_internal_specifications"]
    TABLES.mkdir(parents=True, exist_ok=True)
    MODELS.mkdir(parents=True, exist_ok=True)

    train_all = pd.read_parquet(PROCESSED / "pooled_train.parquet")
    _log("=" * 100)
    _log("PHASES 4-6 — internal validation, freeze, external evaluation")
    _log("=" * 100)
    _log(f"DHS training cohort: {len(train_all):,} children, "
         f"{train_all['country_iso3'].nunique()} countries, "
         f"{train_all['survey_code'].nunique()} surveys")

    all_metrics: list[dict] = []
    country_rows: list[dict] = []
    chaz_train = train_all[["survey_code", "country_iso3", "cluster", "psu", "strata",
                            "sample_weight", "child_age_months", "child_sex", "haz",
                            "whz", "wealth_quintile", "urban_rural", "mother_edu_level2",
                            "mother_edu_level3", "mother_height_cm", "birth_order"]].copy()

    # ---------------- Phase 4a: transportable specs, leave-one-country-out ----------------
    _log("\n" + "-" * 100)
    _log("PHASE 4a — leave-one-country-out within DHS (transportable specifications)")
    _log("-" * 100)
    for name in transportable:
        t0 = time.time()
        _log(f"  {name}: {specs[name] or 'fixed WHO-2006 standard'}")
        z, rows = leave_one_country_out(name, specs[name], train_all, cfg)
        chaz_train[f"chaz_{name}"] = z
        country_rows.extend(rows)
        pooled = metrics_row(name, "LOCO-pooled", train_all.loc[z.notna()],
                             np.full((int(z.notna().sum()), len(references.TAU_GRID)), np.nan),
                             z.dropna().to_numpy())
        # CRPS needs quantiles; recompute pooled CRPS as the sample-size-weighted mean of folds.
        fold_df = pd.DataFrame(rows)
        if not fold_df.empty:
            for metric in ("crps", "pinball"):
                pooled[metric] = float(np.average(fold_df[metric], weights=fold_df["n"]))
            pooled["n"] = int(fold_df["n"].sum())
        all_metrics.append(pooled)
        _log(f"    -> CRPS {pooled['crps']:.4f}  cHAZ mean {pooled['chaz_mean']:+.3f} "
             f"SD {pooled['chaz_sd']:.3f}  gate={pooled['passes_normality_gate']} "
             f"({time.time() - t0:.0f}s)")

    # ---------------- Phase 4b: DHS-internal specs, cluster-grouped CV ----------------
    _log("\n" + "-" * 100)
    _log("PHASE 4b — cluster-grouped cross-validation within DHS (country-indexed specs)")
    _log("-" * 100)
    for name in internal:
        t0 = time.time()
        _log(f"  {name}: {specs[name]}")
        z, rows = grouped_cv(name, specs[name], train_all, cfg)
        chaz_train[f"chaz_{name}"] = z
        fold_df = pd.DataFrame(rows)
        pooled = metrics_row(name, "CV-pooled", train_all.loc[z.notna()],
                             np.full((int(z.notna().sum()), len(references.TAU_GRID)), np.nan),
                             z.dropna().to_numpy())
        if not fold_df.empty:
            for metric in ("crps", "pinball"):
                pooled[metric] = float(np.average(fold_df[metric], weights=fold_df["n"]))
            pooled["n"] = int(fold_df["n"].sum())
        all_metrics.append(pooled)
        _log(f"    -> CRPS {pooled['crps']:.4f}  cHAZ mean {pooled['chaz_mean']:+.3f} "
             f"SD {pooled['chaz_sd']:.3f}  gate={pooled['passes_normality_gate']} "
             f"({time.time() - t0:.0f}s)")

    chaz_train.to_parquet(PROCESSED / "chaz_train.parquet", index=False)
    _log(f"\n  wrote chaz_train.parquet ({len(chaz_train):,} rows)")

    # ---------------- Phase 5: freeze ----------------
    _log("\n" + "-" * 100)
    _log("PHASE 5 — FREEZE. Nothing below this line may change the model.")
    _log("-" * 100)
    frozen = {"analysis_specifications": {k: specs[k] for k in transportable},
              "model_config": cfg["model_config"], "seed": cfg["seed"],
              "train_surveys": cfg["train_surveys"]}
    blob = json.dumps(frozen, sort_keys=True)
    digest = hashlib.sha256(blob.encode()).hexdigest()[:16]
    (MODELS / "frozen_model_config.json").write_text(
        json.dumps({"sha256_16": digest, **frozen}, indent=2), encoding="utf-8")
    _log(f"  frozen configuration hash: {digest}")
    _log(f"  written to {MODELS / 'frozen_model_config.json'}")

    # ---------------- Phase 6: external MICS ----------------
    _log("\n" + "-" * 100)
    _log("PHASE 6 — EXTERNAL MICS EVALUATION (first and only look)")
    _log("-" * 100)
    external = pd.read_parquet(PROCESSED / "pooled_external.parquet")
    _log(f"  MICS external cohort: {len(external):,} children, "
         f"{external['country_iso3'].nunique()} countries, "
         f"{external['survey_code'].nunique()} surveys")
    overlap = set(train_all["country_iso3"]) & set(external["country_iso3"])
    if overlap:
        raise RuntimeError(f"COUNTRY LEAKAGE: {sorted(overlap)} appear in both cohorts")
    _log("  country-leakage check: PASS (no country appears in both cohorts)")

    chaz_ext = external[["survey_code", "country_iso3", "cluster", "psu", "strata",
                         "sample_weight", "child_age_months", "child_sex", "haz", "whz",
                         "wealth_quintile", "urban_rural", "mother_edu_level2",
                         "mother_edu_level3", "design_based_ci_available"]].copy()
    for name in transportable:
        t0 = time.time()
        needed = [c for c in specs[name] if c in train_all.columns]
        fit_on = train_all.dropna(subset=needed) if needed else train_all
        model = build_model(name, needed, cfg)
        evaluable = external.dropna(subset=needed) if needed else external
        q, z = score(model, fit_on, evaluable)
        series = pd.Series(np.nan, index=external.index, dtype=float)
        series.loc[evaluable.index] = z
        chaz_ext[f"chaz_{name}"] = series
        row = metrics_row(name, "EXTERNAL-MICS", evaluable, q, z)
        all_metrics.append(row)
        # Per-country external performance.
        for country, grp in evaluable.groupby("country_iso3"):
            idx = grp.index
            gq = q[evaluable.index.get_indexer(idx)]
            gz = z[evaluable.index.get_indexer(idx)]
            crow = metrics_row(name, "EXTERNAL-MICS", grp, gq, gz)
            crow.update({"country_iso3": country, "survey_code": grp["survey_code"].iloc[0],
                         "design_based_ci_available": bool(
                             grp["design_based_ci_available"].iloc[0])})
            country_rows.append(crow)
        _log(f"  {name}: n={row['n']:,}  CRPS {row['crps']:.4f}  "
             f"cHAZ mean {row['chaz_mean']:+.3f} SD {row['chaz_sd']:.3f}  "
             f"gate={row['passes_normality_gate']}  ({time.time() - t0:.0f}s)")

    chaz_ext.to_parquet(PROCESSED / "chaz_external.parquet", index=False)
    _log(f"\n  wrote chaz_external.parquet ({len(chaz_ext):,} rows)")

    results = pd.DataFrame(all_metrics)
    results.to_csv(TABLES / "main_results.csv", index=False)
    pd.DataFrame(country_rows).to_csv(TABLES / "country_results.csv", index=False)

    _log("\n" + "#" * 100)
    _log("# MAIN RESULTS")
    _log("#" * 100)
    cols = ["specification", "split", "n", "crps", "pinball", "chaz_mean", "chaz_sd",
            "mean_calibration_error", "max_calibration_error", "passes_normality_gate"]
    with pd.option_context("display.width", 250, "display.max_columns", None):
        _log(results[cols].to_string(index=False))
    _log(f"\nWrote {TABLES / 'main_results.csv'} and {TABLES / 'country_results.csv'}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
