#!/usr/bin/env python
"""Evidence for the two open covariate decisions -- whether birth order belongs in the principal
model, and how maternal education should be represented -- fitted and evaluated on DHS training
data with a country-grouped split.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd
import yaml

from growthref import references

REPO_ROOT = Path(__file__).resolve().parents[1]
PROCESSED = REPO_ROOT / "data" / "processed"
TABLES = REPO_ROOT / "outputs" / "tables"

#: Held-out countries for the comparison. A fixed, seed-driven country split, so the covariate
#: contrast is measured out of sample and no country appears on both sides.
HOLDOUT_FRACTION = 0.25


def _log(msg: str = "") -> None:
    print(msg)


def pinball_loss(y: np.ndarray, q: np.ndarray, taus: np.ndarray) -> float:
    e = y[:, None] - q
    return float(np.nanmean(np.maximum(taus[None, :] * e, (taus[None, :] - 1) * e)))


def crps_from_quantiles(y: np.ndarray, q: np.ndarray, taus: np.ndarray) -> float:
    """CRPS approximated by the quantile decomposition: 2 * mean pinball over a tau grid.

    The identity ``CRPS = 2 * integral_0^1 pinball_tau dtau`` is exact; the grid makes it an
    approximation, applied identically to every model so comparisons are fair.
    """
    e = y[:, None] - q
    pinball = np.maximum(taus[None, :] * e, (taus[None, :] - 1) * e)
    return float(2 * np.nanmean(np.trapezoid(pinball, x=taus, axis=1) / (taus[-1] - taus[0])))


def compare(train: pd.DataFrame, test: pd.DataFrame, specs: dict[str, list[str]],
            seed: int, reference_spec: str) -> tuple[pd.DataFrame, dict[str, np.ndarray]]:
    """Fit each specification on the same training countries and compare on the held-out ones."""
    rows: list[dict] = []
    chaz_by_spec: dict[str, np.ndarray] = {}
    quantiles_by_spec: dict[str, np.ndarray] = {}
    y = test["child_height_cm"].to_numpy(dtype=float)

    for name, covariates in specs.items():
        needed = [c for c in covariates if c in train.columns]
        sub_train = train.dropna(subset=needed)
        model = references.QuantileGBM(needed, seed=seed, name=name).fit(sub_train)
        # Evaluated on the SAME rows for every specification, so differences are the covariates
        # and not the sample: rows missing any specification's covariates are excluded from all.
        q = model.predict_quantiles(test)
        quantiles_by_spec[name] = q
        z = references.chaz(y, q, references.TAU_GRID)
        chaz_by_spec[name] = z
        rows.append({
            "specification": name, "n_train": len(sub_train), "n_test": len(test),
            "n_covariates": len(needed),
            "pinball": round(pinball_loss(y, q, references.TAU_GRID), 5),
            "crps": round(crps_from_quantiles(y, q, references.TAU_GRID), 5),
            "chaz_mean": round(float(np.nanmean(z)), 4),
            "chaz_sd": round(float(np.nanstd(z)), 4),
            "pct_below_-2": round(100 * float(np.nanmean(z < -2)), 3),
        })

    table = pd.DataFrame(rows)
    base_q = quantiles_by_spec[reference_spec]
    base_z = chaz_by_spec[reference_spec]
    median_idx = int(np.argmin(np.abs(references.TAU_GRID - 0.5)))
    third_idx = int(np.argmin(np.abs(references.TAU_GRID - 0.03)))
    deltas = []
    for name, q in quantiles_by_spec.items():
        z = chaz_by_spec[name]
        deltas.append({
            "specification": name,
            "median_shift_cm_p50": round(float(np.nanmedian(np.abs(q[:, median_idx]
                                                                  - base_q[:, median_idx]))), 4),
            "median_shift_cm_p95": round(float(np.nanpercentile(
                np.abs(q[:, median_idx] - base_q[:, median_idx]), 95)), 4),
            "third_centile_shift_cm_p95": round(float(np.nanpercentile(
                np.abs(q[:, third_idx] - base_q[:, third_idx]), 95)), 4),
            "chaz_shift_p95": round(float(np.nanpercentile(np.abs(z - base_z), 95)), 4),
            "pct_chaz_change_gt_0.25": round(100 * float(np.nanmean(np.abs(z - base_z) > 0.25)), 3),
            "pct_crossing_minus2": round(100 * float(np.nanmean((z < -2) != (base_z < -2))), 3),
        })
    return table.merge(pd.DataFrame(deltas), on="specification"), chaz_by_spec


def main() -> int:
    cfg = yaml.safe_load((REPO_ROOT / "config.yaml").read_text(encoding="utf-8"))
    seed = int(cfg["seed"])
    TABLES.mkdir(parents=True, exist_ok=True)
    train_all = pd.read_parquet(PROCESSED / "pooled_train.parquet")

    countries = np.sort(train_all["country_iso3"].unique())
    rng = np.random.default_rng(seed)
    holdout = set(rng.choice(countries, size=max(1, int(round(HOLDOUT_FRACTION * len(countries)))),
                             replace=False))
    _log("=" * 100)
    _log("DECISION EVIDENCE — DHS TRAINING DATA ONLY (MICS is never read here)")
    _log("=" * 100)
    _log(f"country-grouped split: {len(countries) - len(holdout)} training countries, "
         f"{len(holdout)} held out -> {sorted(holdout)}")

    # Restrict to rows complete on every covariate any specification uses, so all specifications
    # are compared on identical children.
    universe = ["child_age_months", "child_sex", "country_iso3", "wealth_score",
                "wealth_quintile", "urban_rural", "region", "birth_order",
                "mother_edu_level2", "mother_edu_level3"]
    common = train_all.dropna(subset=[c for c in universe if c in train_all.columns])
    train = common[~common["country_iso3"].isin(holdout)]
    test = common[common["country_iso3"].isin(holdout)]
    _log(f"complete-case rows: {len(common):,}  (train {len(train):,} / test {len(test):,})")

    # TRANSPORTABLE covariate set. country_iso3, region and wealth_score are deliberately
    # ABSENT, and this is the central covariate finding of Phase 3 (DEVIATIONS D19):
    #   * country_iso3 has no value for a country the model has not seen — which is every
    #     country under leave-one-country-out and every country in MICS;
    #   * region is a within-survey integer code, so "region 3" in Egypt and in Nigeria are
    #     unrelated; pooling them across countries is meaningless;
    #   * wealth_score (DHS v191 / MICS wscore) is a country-specific factor score whose scale
    #     is not comparable across countries.
    # wealth_quintile survives because it is a RELATIVE position within the national
    # distribution, and that meaning does transport.
    base = ["child_age_months", "child_sex", "wealth_quintile", "urban_rural"]
    non_transportable = ["child_age_months", "child_sex", "country_iso3", "region",
                         "wealth_score", "wealth_quintile", "urban_rural"]

    # ---- Decision 2: birth order -----------------------------------------
    _log("\n" + "-" * 100)
    _log("DECISION 2 — does birth order change the conditional reference?")
    _log("-" * 100)
    bo_specs = {
        "with_birth_order": base + ["mother_edu_level2", "birth_order"],
        "without_birth_order": base + ["mother_edu_level2"],
        # Included to EVIDENCE the transportability finding, not as a candidate: this is the
        # pre-registered covariate list, which cannot be applied to an unseen country.
        "non_transportable_country_region_wealthscore":
            non_transportable + ["mother_edu_level2", "birth_order"],
    }
    bo_table, _ = compare(train, test, bo_specs, seed, "without_birth_order")
    bo_table.to_csv(TABLES / "decision_evidence_birth_order.csv", index=False)
    with pd.option_context("display.width", 250, "display.max_columns", None):
        _log(bo_table.to_string(index=False))

    # ---- Decision 1: education representation ----------------------------
    _log("\n" + "-" * 100)
    _log("DECISION 1 — does the education representation change the conditional reference?")
    _log("-" * 100)
    edu_specs = {
        "edu_level3": base + ["mother_edu_level3"],
        "edu_level2": base + ["mother_edu_level2"],
        "no_education": base,
    }
    edu_table, _ = compare(train, test, edu_specs, seed, "no_education")
    edu_table.to_csv(TABLES / "decision_evidence_education.csv", index=False)
    with pd.option_context("display.width", 250, "display.max_columns", None):
        _log(edu_table.to_string(index=False))

    _log("\nInterpretation guide (applied in FINAL_DECISIONS.md, not here):")
    _log("  height is recorded to 0.1 cm, so a reference shift below ~0.1 cm is below the")
    _log("  measurement precision of the outcome and cannot be doing scientific work.")
    _log(f"\nWrote 2 tables to {TABLES}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
