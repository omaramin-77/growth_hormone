#!/usr/bin/env python
"""Regresses the per-country CRPS difference between the WHO and conditional references on national
stunting prevalence and mean height-for-age, using the row-matched common-support sample.
"""

from __future__ import annotations

import io
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import statsmodels.api as sm
import yaml

REPO_ROOT = Path(__file__).resolve().parents[1]
PROCESSED = REPO_ROOT / "data" / "processed"
TABLES = REPO_ROOT / "outputs" / "tables"


def _utf8_stdout() -> None:
    if hasattr(sys.stdout, "buffer"):
        sys.stdout = io.TextIOWrapper(sys.stdout.buffer, encoding="utf-8", errors="replace")


def _log(msg: str = "") -> None:
    print(msg, flush=True)


def fit(y: pd.Series, x: pd.Series, weights: pd.Series | None, label: str) -> dict:
    """OLS (or WLS) of y on x with HC3-robust standard errors, reported honestly at n = 39."""
    design = sm.add_constant(x.to_numpy(dtype=float))
    model = (sm.OLS(y.to_numpy(dtype=float), design) if weights is None
             else sm.WLS(y.to_numpy(dtype=float), design, weights=weights.to_numpy(dtype=float)))
    res = model.fit(cov_type="HC3")
    lo, hi = res.conf_int()[1]
    return {"model": label, "n_countries": int(len(y)),
            "slope": round(float(res.params[1]), 5),
            "slope_ci_low": round(float(lo), 5), "slope_ci_high": round(float(hi), 5),
            "slope_p": float(res.pvalues[1]),
            "intercept": round(float(res.params[0]), 5),
            "r_squared": round(float(res.rsquared), 4),
            "pearson_r": round(float(np.corrcoef(y, x)[0, 1]), 4),
            "spearman_rho": round(float(pd.Series(y.to_numpy()).corr(
                pd.Series(x.to_numpy()), method="spearman")), 4)}


def main() -> int:
    _utf8_stdout()
    cfg = yaml.safe_load((REPO_ROOT / "config.yaml").read_text(encoding="utf-8"))
    cut = float(cfg["thresholds"]["reclass_cutpoint"])

    rm = pd.read_csv(TABLES / "external_crps_rowmatched.csv")
    rm = rm[rm.scope == "country"]
    crps = rm.pivot_table(index="country_iso3", columns="specification", values="crps")
    n_by_country = rm[rm.specification == "WHO"].set_index("country_iso3")["n"]

    ext = pd.read_parquet(PROCESSED / "chaz_external.parquet")
    matched = ext[ext.chaz_COND.notna()]

    burden = matched.groupby("country_iso3").apply(
        lambda g: pd.Series({
            "stunting_prevalence_pct": 100 * float(np.average(
                (g.haz < cut).astype(float), weights=g.sample_weight)),
            "mean_haz": float(np.average(g.haz, weights=g.sample_weight)),
            "sd_haz": float(g.haz.std()),
        }), include_groups=False)

    df = burden.join(crps).join(n_by_country.rename("n"))
    df["crps_WHO_minus_COND"] = df.WHO - df.COND
    df["crps_WHO_minus_POOLED"] = df.WHO - df.POOLED
    df["crps_POOLED_minus_COND"] = df.POOLED - df.COND
    df["who_wins"] = df.WHO < df.COND
    df = df.reset_index().rename(columns={"WHO": "crps_WHO", "POOLED": "crps_POOLED",
                                          "COND": "crps_COND"})

    fits = [
        fit(df.crps_WHO_minus_COND, df.stunting_prevalence_pct, None,
            "WHO-COND CRPS ~ stunting prevalence (OLS)"),
        fit(df.crps_WHO_minus_COND, df.mean_haz, None,
            "WHO-COND CRPS ~ mean HAZ (OLS)"),
        fit(df.crps_WHO_minus_COND, df.stunting_prevalence_pct, df.n,
            "WHO-COND CRPS ~ stunting prevalence (WLS by n)"),
        fit(df.crps_WHO_minus_COND, df.mean_haz, df.n,
            "WHO-COND CRPS ~ mean HAZ (WLS by n)"),
        # The contrast that isolates conditioning from fitting: does the *incremental* benefit of
        # conditioning also track burden, or only the benefit of fitting at all?
        fit(df.crps_POOLED_minus_COND, df.stunting_prevalence_pct, None,
            "POOLED-COND CRPS ~ stunting prevalence (OLS)"),
    ]
    fits_df = pd.DataFrame(fits)

    # One tidy artefact: per-country rows, then the fitted models appended with a scope marker.
    out = df.assign(scope="country")
    models = fits_df.assign(scope="model")
    pd.concat([out, models], ignore_index=True).to_csv(
        TABLES / "crps_vs_stunting_burden.csv", index=False)

    # ---- Report --------------------------------------------------------------------------------
    _log(f"{len(df)} external countries, row-matched common support "
         f"(n = {int(df.n.sum()):,} children)")
    _log(f"stunting prevalence ranges {df.stunting_prevalence_pct.min():.1f}% "
         f"({df.loc[df.stunting_prevalence_pct.idxmin(), 'country_iso3']}) to "
         f"{df.stunting_prevalence_pct.max():.1f}% "
         f"({df.loc[df.stunting_prevalence_pct.idxmax(), 'country_iso3']})")

    _log("\n" + "-" * 100)
    _log("REGRESSIONS  (positive slope on prevalence = the fitted reference helps more where "
         "burden is higher)")
    _log("-" * 100)
    for f in fits:
        _log(f"  {f['model']}")
        _log(f"    slope {f['slope']:+.4f}  95% CI [{f['slope_ci_low']:+.4f}, "
             f"{f['slope_ci_high']:+.4f}]  p {f['slope_p']:.2}  "
             f"R2 {f['r_squared']:.3f}  r {f['pearson_r']:+.3f}  rho {f['spearman_rho']:+.3f}")

    _log("\n" + "-" * 100)
    _log("WHERE THE VERDICT FLIPS")
    _log("-" * 100)
    ordered = df.sort_values("stunting_prevalence_pct")
    losing = ordered[ordered.who_wins]
    winning = ordered[~ordered.who_wins]
    _log(f"  WHO wins in {len(losing)} countries: stunting prevalence "
         f"{losing.stunting_prevalence_pct.min():.1f}-{losing.stunting_prevalence_pct.max():.1f}% "
         f"(median {losing.stunting_prevalence_pct.median():.1f}%)")
    _log(f"  COND wins in {len(winning)} countries: stunting prevalence "
         f"{winning.stunting_prevalence_pct.min():.1f}-"
         f"{winning.stunting_prevalence_pct.max():.1f}% "
         f"(median {winning.stunting_prevalence_pct.median():.1f}%)")

    # The prevalence at which the fitted advantage crosses zero, from the primary OLS.
    slope, intercept = fits[0]["slope"], fits[0]["intercept"]
    crossover = -intercept / slope if slope else float("nan")
    _log(f"  fitted crossover: WHO-COND CRPS difference reaches zero at "
         f"{crossover:.1f}% stunting prevalence")
    misclassified = int(((df.stunting_prevalence_pct > crossover) != (~df.who_wins)).sum())
    _log(f"  a threshold at that prevalence would call {len(df) - misclassified} of {len(df)} "
         f"countries correctly")

    _log(f"\nWrote {TABLES / 'crps_vs_stunting_burden.csv'}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
