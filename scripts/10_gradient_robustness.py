#!/usr/bin/env python
"""Tests whether the external wealth-gradient inversion is broad or driven by a few small surveys,
under the pooled sample, the pre-registered minimum-size restriction, and a per-country view.
"""

from __future__ import annotations

import io
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import yaml

from growthref.preregistration import mics_assignment

REPO_ROOT = Path(__file__).resolve().parents[1]
PROCESSED = REPO_ROOT / "data" / "processed"
TABLES = REPO_ROOT / "outputs" / "tables"
MANIFESTS = REPO_ROOT / "outputs" / "manifests"

SPECS = ("WHO", "POOLED", "COND")
MIN_N = 2000            # pre-registered S7 threshold (study protocol, section 5)


def _utf8_stdout() -> None:
    if hasattr(sys.stdout, "buffer"):
        sys.stdout = io.TextIOWrapper(sys.stdout.buffer, encoding="utf-8", errors="replace")


def _log(msg: str = "") -> None:
    print(msg, flush=True)


def wshare_flagged(df: pd.DataFrame, spec: str, cut: float) -> float:
    """Survey-weighted percentage of children below the cut-point under one reference."""
    v = df[f"chaz_{spec}"]
    ok = v.notna()
    if not ok.any():
        return float("nan")
    return 100.0 * float(np.average((v[ok] < cut).astype(float),
                                    weights=df.loc[ok, "sample_weight"]))


def gradient(df: pd.DataFrame, cut: float, scope: str, label: str,
             extra: dict | None = None) -> list[dict]:
    """Flagged share by wealth quintile, and the Q1:Q5 ratio, under each reference."""
    rows = []
    q1 = df[df.wealth_quintile == 1]
    q5 = df[df.wealth_quintile == 5]
    for spec in SPECS:
        by_q = {int(q): wshare_flagged(df[df.wealth_quintile == q], spec, cut)
                for q in (1, 2, 3, 4, 5)}
        a, b = wshare_flagged(q1, spec, cut), wshare_flagged(q5, spec, cut)
        rows.append({
            "scope": scope, "subset": label, "specification": spec,
            "n": len(df), "n_q1": len(q1), "n_q5": len(q5),
            **{f"flagged_pct_q{k}": round(v, 4) for k, v in by_q.items()},
            "ratio_q1_q5": round(a / b, 4) if b and np.isfinite(b) and b > 0 else np.nan,
            "difference_q1_minus_q5_pp": round(a - b, 4),
            **(extra or {}),
        })
    return rows


def s7_bases(external: pd.DataFrame) -> dict[str, set[str]]:
    """The three defensible readings of 'surveys with at least 2,000 children'."""
    analysis_n = external.groupby("survey_code").size()

    assign = mics_assignment()
    assign = assign[assign.decision == "EXTERNAL_TEST"]

    # Survey codes in the cohort are the MICS file stems; the assignment table keys on the same.
    keep = assign.index.intersection(analysis_n.index)
    return {
        "pre-registered (reduced_complete_n)":
            set(keep[assign.loc[keep, "reduced_complete_n"] >= MIN_N]),
        "post-cascade analysis n": set(analysis_n[analysis_n >= MIN_N].index),
        "usable_haz_n": set(keep[assign.loc[keep, "usable_haz_n"] >= MIN_N]),
    }


def main() -> int:
    _utf8_stdout()
    cfg = yaml.safe_load((REPO_ROOT / "config.yaml").read_text(encoding="utf-8"))
    cut = float(cfg["thresholds"]["reclass_cutpoint"])

    external = pd.read_parquet(PROCESSED / "chaz_external.parquet")
    matched = external[external.chaz_COND.notna()]
    _log(f"external cohort {len(external):,}; common support {len(matched):,} "
         f"({100 * len(matched) / len(external):.1f}%), cut-point {cut}")
    _log("All gradients below are computed on the common-support sample, so the three references "
         "are compared on identical children.")

    rows: list[dict] = []

    # ---- (a) pooled -------------------------------------------------------------------------
    rows += gradient(matched, cut, "pooled", "all 39 external surveys")

    # ---- (b) S7, on each defensible basis ----------------------------------------------------
    bases = s7_bases(external)
    for basis, keep in bases.items():
        sub = matched[matched.survey_code.isin(keep)]
        rows += gradient(sub, cut, "S7", basis,
                         extra={"n_surveys_retained": len(keep),
                                "n_surveys_dropped": matched.survey_code.nunique() - len(keep),
                                "preregistered": basis.startswith("pre-registered")})

    # ---- (c) per country ---------------------------------------------------------------------
    for country, grp in matched.groupby("country_iso3"):
        rows += gradient(grp, cut, "country", country,
                         extra={"country_iso3": country,
                                "survey_code": grp.survey_code.iloc[0]})

    # ---- (d) leave-one-country-out on the ratio: does any single survey carry it? -------------
    for country in sorted(matched.country_iso3.unique()):
        rows += gradient(matched[matched.country_iso3 != country], cut,
                         "drop-one-country", f"excluding {country}",
                         extra={"country_iso3": country})

    out = pd.DataFrame(rows)
    out.to_csv(TABLES / "gradient_robustness.csv", index=False)

    # ---- Report -------------------------------------------------------------------------------
    def show(scope: str, subset: str | None = None) -> None:
        sel = out[(out.scope == scope) if subset is None
                  else ((out.scope == scope) & (out.subset == subset))]
        for _, r in sel.iterrows():
            _log(f"    {r.specification:7s} n={int(r.n):>7,}  "
                 f"Q1 {r.flagged_pct_q1:6.2f}%  Q5 {r.flagged_pct_q5:6.2f}%  "
                 f"ratio {r.ratio_q1_q5:5.2f}  diff {r.difference_q1_minus_q5_pp:+6.2f} pp")

    _log("\n" + "-" * 100)
    _log("(a) POOLED OVER ALL 39 EXTERNAL SURVEYS")
    _log("-" * 100)
    show("pooled")

    _log("\n" + "-" * 100)
    _log("(b) S7 — surveys with at least 2,000 children, on each defensible basis")
    _log("-" * 100)
    for basis in bases:
        sel = out[(out.scope == "S7") & (out.subset == basis)]
        _log(f"\n  {basis}: {int(sel.n_surveys_retained.iloc[0])} surveys retained, "
             f"{int(sel.n_surveys_dropped.iloc[0])} dropped"
             f"{'   <- PRE-REGISTERED' if sel.preregistered.iloc[0] else ''}")
        show("S7", basis)

    _log("\n" + "-" * 100)
    _log("(c) PER COUNTRY — the distribution behind the pooled COND ratio")
    _log("-" * 100)
    per_country = out[(out.scope == "country") & (out.specification == "COND")].copy()
    usable = per_country[per_country.ratio_q1_q5.notna()]
    inverted = usable[usable.ratio_q1_q5 < 1]
    _log(f"  countries with an estimable Q1:Q5 ratio under COND: {len(usable)} of "
         f"{len(per_country)}  (the rest flag no child in Q5)")
    _log(f"  of those, {len(inverted)} invert (ratio < 1) and {len(usable) - len(inverted)} do not")
    _log(f"  median country ratio {usable.ratio_q1_q5.median():.3f}, "
         f"IQR {usable.ratio_q1_q5.quantile(0.25):.3f}-{usable.ratio_q1_q5.quantile(0.75):.3f}")
    big = usable[usable.n >= MIN_N]
    _log(f"  restricted to countries with n >= {MIN_N:,}: {len(big)} countries, "
         f"{int((big.ratio_q1_q5 < 1).sum())} invert, median {big.ratio_q1_q5.median():.3f}")

    _log("\n" + "-" * 100)
    _log("(d) DROP-ONE-COUNTRY — is the pooled COND ratio carried by any single survey?")
    _log("-" * 100)
    drop = out[(out.scope == "drop-one-country") & (out.specification == "COND")]
    pooled_ratio = out[(out.scope == "pooled") & (out.specification == "COND")].ratio_q1_q5.iloc[0]
    _log(f"  pooled ratio {pooled_ratio:.3f}; leaving each country out gives "
         f"{drop.ratio_q1_q5.min():.3f} to {drop.ratio_q1_q5.max():.3f}")
    worst = drop.reindex(drop.ratio_q1_q5.sub(pooled_ratio).abs().sort_values().index).tail(3)
    for _, r in worst.iterrows():
        _log(f"    {r.subset}: ratio {r.ratio_q1_q5:.3f} "
             f"({r.ratio_q1_q5 - pooled_ratio:+.3f})")
    _log(f"  ratio stays below 1 in {int((drop.ratio_q1_q5 < 1).sum())} of {len(drop)} "
         f"leave-one-out samples")

    _log(f"\nWrote {TABLES / 'gradient_robustness.csv'}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
