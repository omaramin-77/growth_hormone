#!/usr/bin/env python
"""Rescores the external comparison on the common-support sample, so every reference is evaluated
on the same children rather than on whichever rows it happens to be able to score. Characterises
the gap first, then reports the repaired per-country CRPS.
"""

from __future__ import annotations

import io
import json
import sys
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

#: The refit must reproduce the frozen model exactly, not approximately. LightGBM is deterministic
#: given identical data, parameters and seed; a mismatch means something about the environment or
#: the inputs has moved, and every number downstream would be from a different model.
DETERMINISM_TOL = 1e-10

def _utf8_stdout() -> None:
    """Console encoding for the run-as-a-script path only; see scripts/08_verify_claims.py."""
    if hasattr(sys.stdout, "buffer"):
        sys.stdout = io.TextIOWrapper(sys.stdout.buffer, encoding="utf-8", errors="replace")


def _log(msg: str = "") -> None:
    print(msg, flush=True)


def build_model(name: str, covariates: list[str], cfg: dict) -> object:
    """Identical to scripts/04_validate_and_external.py:build_model — the frozen learner."""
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


def metrics(test: pd.DataFrame, q: np.ndarray, z: np.ndarray) -> dict:
    return evaluate.evaluate_reference(
        test["child_height_cm"].to_numpy(dtype=float), q, references.TAU_GRID, z,
        test["sample_weight"].to_numpy(dtype=float))


# --------------------------------------------------------------------------------------------
# Stage 1 — characterise the gap
# --------------------------------------------------------------------------------------------

def characterise_gap(external: pd.DataFrame, cond_covariates: list[str]) -> pd.DataFrame:
    """Per country: how many rows COND cannot score, why, and whether WHO currently wins there."""
    optional = [c for c in cond_covariates if c not in ("child_age_months", "child_sex")]
    missing_any = external[optional].isna().any(axis=1)

    unmatched = pd.read_csv(TABLES / "country_results.csv")
    unmatched = unmatched[unmatched.split != "LOCO"].pivot_table(
        index="country_iso3", columns="specification", values="crps")

    rows = []
    for country, grp in external.groupby("country_iso3"):
        miss = missing_any.loc[grp.index]
        driver = {c: int(grp[c].isna().sum()) for c in optional}
        rows.append({
            "country_iso3": country,
            "survey_code": grp["survey_code"].iloc[0],
            "n_external": len(grp),
            "n_unscorable_by_COND": int(miss.sum()),
            "pct_unscorable": round(100 * miss.mean(), 3),
            **{f"n_missing_{c}": v for c, v in driver.items()},
            "dominant_missing_covariate": max(driver, key=driver.get) if any(driver.values()) else "",
            "crps_WHO_unmatched": unmatched.loc[country, "WHO"],
            "crps_COND_unmatched": unmatched.loc[country, "COND"],
            "who_wins_unmatched": bool(unmatched.loc[country, "WHO"]
                                       < unmatched.loc[country, "COND"]),
            "margin_WHO_minus_COND_unmatched": round(
                float(unmatched.loc[country, "WHO"] - unmatched.loc[country, "COND"]), 4),
        })
    gap = pd.DataFrame(rows).sort_values("n_unscorable_by_COND", ascending=False)
    return gap


# --------------------------------------------------------------------------------------------
# Stage 4 — age monotonicity (the diagnostic FINAL_LIMITATIONS section 12 quotes)
# --------------------------------------------------------------------------------------------

def age_monotonicity(model: references.QuantileGBM, train: pd.DataFrame,
                     n_profiles: int = 200) -> dict:
    """Sweep real covariate profiles across the age range and measure descent in every quantile.

    ``references.QuantileGBM.age_monotonicity`` returns only the pooled violation rate and the worst
    drop. ``FINAL_LIMITATIONS.md`` section 12 additionally asserts that the *median* curve is
    strictly monotone and that the median drop is below the 0.1 cm recording precision, so those
    are computed here rather than assumed.
    """
    rng = np.random.default_rng(model.seed)
    pool = train.dropna(subset=[c for c in model.covariates if c != "child_age_months"])
    take = pool.iloc[rng.choice(len(pool), size=min(n_profiles, len(pool)), replace=False)]
    ages = np.arange(0, 60, 1.0)
    grid = take.loc[take.index.repeat(len(ages))].copy()
    grid["child_age_months"] = np.tile(ages, len(take))

    q = model.predict_quantiles(grid).reshape(len(take), len(ages), -1)
    diffs = np.diff(q, axis=1)                       # profile x age-step x tau
    drops = -diffs[diffs < -1e-9]

    median_tau = int(np.argmin(np.abs(references.TAU_GRID - 0.5)))
    median_diffs = diffs[:, :, median_tau]

    return {
        "specification": model.name,
        "n_profiles": len(take),
        "n_age_steps_checked": int(diffs.size),
        "violation_rate_pct": round(float(100 * (diffs < -1e-9).mean()), 4),
        "max_drop_cm": round(float(drops.max()) if drops.size else 0.0, 4),
        "median_drop_cm": round(float(np.median(drops)) if drops.size else 0.0, 4),
        "p95_drop_cm": round(float(np.percentile(drops, 95)) if drops.size else 0.0, 4),
        "median_curve_strictly_monotone": bool((median_diffs > 0).all()),
        "median_curve_violation_rate_pct": round(float(100 * (median_diffs < -1e-9).mean()), 4),
        "pct_of_violations_in_outer_taus": round(float(
            100 * ((diffs < -1e-9) & _outer_tau_mask(diffs.shape)).sum()
            / max((diffs < -1e-9).sum(), 1)), 2),
    }


def _outer_tau_mask(shape: tuple[int, ...]) -> np.ndarray:
    """True for the four outermost quantiles at each end of the grid (the sparse tails)."""
    mask = np.zeros(shape[-1], dtype=bool)
    mask[:4] = mask[-4:] = True
    return np.broadcast_to(mask, shape)


# --------------------------------------------------------------------------------------------

def main() -> int:
    _utf8_stdout()
    cfg = yaml.safe_load((REPO_ROOT / "config.yaml").read_text(encoding="utf-8"))
    specs = cfg["analysis_specifications"]
    transportable = cfg["transportable_specifications"]

    frozen = json.loads((MODELS / "frozen_model_config.json").read_text(encoding="utf-8"))
    if frozen["model_config"] != cfg["model_config"] or frozen["seed"] != cfg["seed"]:
        raise RuntimeError("config.yaml has drifted from the frozen model configuration; "
                           "the external evaluation cannot be reproduced from it")
    _log(f"frozen configuration hash: {frozen['sha256_16']}  (matches config.yaml)")

    train_all = pd.read_parquet(PROCESSED / "pooled_train.parquet")
    external = pd.read_parquet(PROCESSED / "pooled_external.parquet")
    _log(f"DHS training cohort : {len(train_all):,} children, "
         f"{train_all.country_iso3.nunique()} countries")
    _log(f"MICS external cohort: {len(external):,} children, "
         f"{external.country_iso3.nunique()} countries")

    overlap = set(train_all.country_iso3) & set(external.country_iso3)
    if overlap:
        raise RuntimeError(f"COUNTRY LEAKAGE: {sorted(overlap)} appear in both cohorts")

    # ---------------- Stage 1 — the gap, described before it is repaired ----------------
    _log("\n" + "-" * 100)
    _log("STAGE 1 — characterising the row-match gap")
    _log("-" * 100)
    gap = characterise_gap(external, specs["COND"])
    gap.to_csv(TABLES / "external_rowmatch_gap.csv", index=False)

    total_missing = int(gap.n_unscorable_by_COND.sum())
    in_who_wins = int(gap.loc[gap.who_wins_unmatched, "n_unscorable_by_COND"].sum())
    _log(f"  {total_missing:,} of {len(external):,} external children "
         f"({100 * total_missing / len(external):.1f}%) cannot be scored by COND")
    _log(f"  {in_who_wins:,} of them ({100 * in_who_wins / total_missing:.1f}%) fall in the "
         f"{int(gap.who_wins_unmatched.sum())} countries where WHO currently wins")
    worst = gap.nlargest(8, "pct_unscorable")
    _log("\n  worst-affected countries:")
    for _, r in worst.iterrows():
        _log(f"    {r.country_iso3}  {r.pct_unscorable:5.1f}% missing  "
             f"(n={r.n_external:,}, driver={r.dominant_missing_covariate}, "
             f"WHO{'wins' if r.who_wins_unmatched else 'loses'} by "
             f"{abs(r.margin_WHO_minus_COND_unmatched):.3f})")

    # ---------------- Stage 2 — refit, gate, persist ----------------
    _log("\n" + "-" * 100)
    _log("STAGE 2 — refitting the frozen specifications and persisting their quantile grids")
    _log("-" * 100)

    published = pd.read_csv(TABLES / "main_results.csv")
    published = published[published.split == "EXTERNAL-MICS"].set_index("specification")

    quantile_frames = []
    fitted: dict[str, object] = {}
    for name in transportable:
        t0 = time.time()
        needed = [c for c in specs[name] if c in train_all.columns]
        fit_on = train_all.dropna(subset=needed) if needed else train_all
        model = build_model(name, needed, cfg)
        if not isinstance(model, references.WHOReference):
            model.fit(fit_on)
        fitted[name] = model

        evaluable = external.dropna(subset=needed) if needed else external
        q = model.predict_quantiles(evaluable)
        z = references.chaz(evaluable["child_height_cm"].to_numpy(dtype=float),
                            q, references.TAU_GRID)

        # --- determinism gate, before anything derived from this model is used ---
        got = metrics(evaluable, q, z)
        want = published.loc[name]
        for metric in ("crps", "pinball", "chaz_mean", "chaz_sd"):
            delta = abs(float(got[metric]) - float(want[metric]))
            if delta > DETERMINISM_TOL:
                raise RuntimeError(
                    f"DETERMINISM GATE FAILED for {name}: {metric} refits to {got[metric]!r} "
                    f"but main_results.csv records {want[metric]!r} (|delta| = {delta:.3e} > "
                    f"{DETERMINISM_TOL:g}). The refit is not the frozen model; stopping rather "
                    f"than reporting numbers from a different one.")
        _log(f"  {name}: n={got['n']:,}  CRPS {got['crps']:.10f}  "
             f"determinism gate PASS  ({time.time() - t0:.0f}s)")

        frame = pd.DataFrame(q.astype(np.float32),
                             columns=[f"q{i:02d}" for i in range(q.shape[1])])
        frame.insert(0, "specification", name)
        frame.insert(0, "row_index", evaluable.index.to_numpy())
        quantile_frames.append(frame)

    persisted = pd.concat(quantile_frames, ignore_index=True)
    persisted.attrs["tau_grid"] = list(references.TAU_GRID)
    persisted.to_parquet(PROCESSED / "quantiles_external.parquet", index=False)
    _log(f"\n  wrote quantiles_external.parquet "
         f"({len(persisted):,} rows x {len(references.TAU_GRID)} quantiles; "
         f"{(PROCESSED / 'quantiles_external.parquet').stat().st_size / 1e6:.0f} MB)")

    # ---------------- Stage 3 — row-matched evaluation ----------------
    _log("\n" + "-" * 100)
    _log("STAGE 3 — recomputing every external metric on the common-support sample")
    _log("-" * 100)

    common = external.index
    for name in transportable:
        needed = [c for c in specs[name] if c in train_all.columns]
        if needed:
            common = common.intersection(external.dropna(subset=needed).index)
    matched = external.loc[common]
    _log(f"  common support: {len(matched):,} of {len(external):,} children "
         f"({100 * len(matched) / len(external):.1f}%), "
         f"{matched.country_iso3.nunique()} countries")

    rows = []
    for name in transportable:
        sub = persisted[persisted.specification == name].set_index("row_index")
        q = sub.loc[common, [f"q{i:02d}" for i in range(len(references.TAU_GRID))]].to_numpy(float)
        z = references.chaz(matched["child_height_cm"].to_numpy(dtype=float),
                            q, references.TAU_GRID)

        pooled = metrics(matched, q, z)
        pooled.update({"specification": name, "scope": "pooled", "country_iso3": "",
                       "survey_code": "", "sample": "row-matched"})
        rows.append(pooled)

        for country, grp in matched.groupby("country_iso3"):
            pos = common.get_indexer(grp.index)
            row = metrics(grp, q[pos], z[pos])
            row.update({"specification": name, "scope": "country", "country_iso3": country,
                        "survey_code": grp.survey_code.iloc[0], "sample": "row-matched"})
            rows.append(row)

    out = pd.DataFrame(rows)
    out.to_csv(TABLES / "external_crps_rowmatched.csv", index=False)

    # ---------------- The count that motivated the repair ----------------
    matched_crps = out[out.scope == "country"].pivot_table(
        index="country_iso3", columns="specification", values="crps")
    matched_n = out[(out.scope == "country") & (out.specification == "WHO")].set_index(
        "country_iso3")["n"]

    unmatched_crps = pd.read_csv(TABLES / "country_results.csv")
    unmatched_crps = unmatched_crps[unmatched_crps.split != "LOCO"].pivot_table(
        index="country_iso3", columns="specification", values="crps")
    unmatched_n = gap.set_index("country_iso3")["n_external"]

    def summarise(crps_tbl: pd.DataFrame, n: pd.Series, label: str) -> dict:
        who_wins = crps_tbl.WHO < crps_tbl.COND
        return {"sample": label, "n_countries": len(crps_tbl),
                "who_beats_cond": int(who_wins.sum()),
                "cond_beats_pooled": int((crps_tbl.COND < crps_tbl.POOLED).sum()),
                "pct_children_in_who_win_countries": round(
                    100 * n[who_wins[who_wins].index].sum() / n.sum(), 1)}

    comparison = pd.DataFrame([summarise(unmatched_crps, unmatched_n, "unmatched (as published)"),
                               summarise(matched_crps, matched_n, "row-matched")])

    _log("\n  pooled metrics, row-matched:")
    for _, r in out[out.scope == "pooled"].iterrows():
        _log(f"    {r.specification:7s} n={int(r.n):,}  CRPS {r.crps:.4f}  "
             f"pinball {r.pinball:.4f}  cHAZ mean {r.chaz_mean:+.4f}  SD {r.chaz_sd:.4f}")

    _log("\n  country counts, unmatched vs row-matched:")
    _log(comparison.to_string(index=False))

    flipped = matched_crps.index[(matched_crps.WHO < matched_crps.COND)
                                 != (unmatched_crps.WHO < unmatched_crps.COND)]
    if len(flipped):
        _log(f"\n  countries whose verdict changed under row-matching: {sorted(flipped)}")
        for c in sorted(flipped):
            _log(f"    {c}: unmatched WHO-COND {unmatched_crps.loc[c, 'WHO'] - unmatched_crps.loc[c, 'COND']:+.4f}"
                 f"  ->  row-matched {matched_crps.loc[c, 'WHO'] - matched_crps.loc[c, 'COND']:+.4f}")
    else:
        _log("\n  no country changed its verdict under row-matching")

    # ---------------- Stage 4 — age monotonicity ----------------
    _log("\n" + "-" * 100)
    _log("STAGE 4 — age-monotonicity diagnostic (persisting what FINAL_LIMITATIONS section 12 quotes)")
    _log("-" * 100)
    mono = []
    for name in transportable:
        model = fitted[name]
        if isinstance(model, references.WHOReference):
            continue
        needed = [c for c in specs[name] if c in train_all.columns]
        mono.append(age_monotonicity(model, train_all.dropna(subset=needed)))
    mono_df = pd.DataFrame(mono)
    mono_df.to_csv(TABLES / "age_monotonicity.csv", index=False)
    _log(mono_df.to_string(index=False))

    _log(f"\nWrote {TABLES / 'external_rowmatch_gap.csv'}")
    _log(f"Wrote {TABLES / 'external_crps_rowmatched.csv'}")
    _log(f"Wrote {TABLES / 'age_monotonicity.csv'}")
    _log(f"Wrote {PROCESSED / 'quantiles_external.parquet'}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
