#!/usr/bin/env python
"""Country-block bootstrap intervals for the accuracy quantities, and design-based intervals for
the flagging quantities. Each published pooled figure is checked to be exactly rebuildable from
its per-country rows before anything is resampled.
"""

from __future__ import annotations

import io
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import yaml

REPO_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO_ROOT / "src"))

from growthref import evaluate  # noqa: E402

TABLES = REPO_ROOT / "outputs" / "tables"
PROCESSED = REPO_ROOT / "data" / "processed"

#: The pre-registered reclassification cut-point, read from config in ``main``.
CUT = -2.0

SPECS = ("WHO", "POOLED", "COND")


def _utf8_stdout() -> None:
    if hasattr(sys.stdout, "buffer"):
        sys.stdout = io.TextIOWrapper(sys.stdout.buffer, encoding="utf-8", errors="replace")


def _log(msg: str = "") -> None:
    print(msg, flush=True)


# --------------------------------------------------------------------------------------------
# Sources
# --------------------------------------------------------------------------------------------

def config() -> dict:
    return yaml.safe_load((REPO_ROOT / "config.yaml").read_text(encoding="utf-8"))


def common_support(which: str) -> pd.DataFrame:
    """Rows scorable by every reference -- the sample every published comparison uses."""
    df = pd.read_parquet(PROCESSED / f"chaz_{which}.parquet")
    return df[df.chaz_COND.notna()].copy()


def wshare_below(values: pd.Series, weights: pd.Series, cut: float) -> float:
    """Survey-weighted percentage below *cut*, identical to the published estimator."""
    ok = values.notna()
    return 100.0 * float(np.average((values[ok] < cut).astype(float), weights=weights[ok]))


# --------------------------------------------------------------------------------------------
# The country-block bootstrap
# --------------------------------------------------------------------------------------------

def country_panel(cohort: str) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Per-country CRPS and pinball with the aggregation weight each cohort's estimator uses.

    Returns ``(value, weight)`` frames indexed by country, so one bootstrap row selection can be
    applied identically to both and the specifications stay paired within a draw.
    """
    if cohort == "LOCO":
        cr = pd.read_csv(TABLES / "country_results.csv")
        cr = cr[cr.split == "LOCO"]
        parts = {m: cr.pivot_table(index="country_iso3", columns="specification", values=m)
                 for m in ("crps", "pinball")}
        weight = cr.pivot_table(index="country_iso3", columns="specification", values="n")
    else:
        rm = pd.read_csv(TABLES / "external_crps_rowmatched.csv")
        rm = rm[rm.scope == "country"]
        parts = {m: rm.pivot_table(index="country_iso3", columns="specification", values=m)
                 for m in ("crps", "pinball")}
        # The external pooled figure is a weighted mean over children, so the country's
        # aggregation weight is its total sampling weight, not its row count.
        tot = common_support("external").groupby("country_iso3").sample_weight.sum()
        weight = pd.DataFrame({s: tot for s in SPECS})
    value = pd.concat(parts, axis=1)
    return value, weight.reindex(value.index)[list(SPECS)]


def aggregate(value: pd.DataFrame, weight: pd.DataFrame, metric: str,
              rows: np.ndarray | None = None) -> dict[str, float]:
    """Pool per-country values into the published estimator, over *rows* if resampled."""
    out = {}
    for spec in SPECS:
        v = value[(metric, spec)].to_numpy(dtype=float)
        w = weight[spec].to_numpy(dtype=float)
        if rows is not None:
            v, w = v[rows], w[rows]
        ok = np.isfinite(v) & np.isfinite(w) & (w > 0)
        out[spec] = float(np.average(v[ok], weights=w[ok]))
    return out


def reconstruction_gate(cohort: str, value: pd.DataFrame, weight: pd.DataFrame,
                        tol: float) -> None:
    """Refuse to bootstrap a pooled figure that cannot be rebuilt from its country rows."""
    if cohort == "LOCO":
        mr = pd.read_csv(TABLES / "main_results.csv")
        published = {s: mr[(mr.split == "LOCO-pooled") & (mr.specification == s)].iloc[0]
                     for s in SPECS}
    else:
        rm = pd.read_csv(TABLES / "external_crps_rowmatched.csv")
        published = {s: rm[(rm.scope == "pooled") & (rm.specification == s)].iloc[0]
                     for s in SPECS}
    failures = []
    for metric in ("crps", "pinball"):
        rebuilt = aggregate(value, weight, metric)
        for spec in SPECS:
            gap = abs(rebuilt[spec] - float(published[spec][metric]))
            _log(f"    {cohort:8s} {spec:6s} {metric:7s} published "
                 f"{float(published[spec][metric]):.10f}  rebuilt {rebuilt[spec]:.10f}  "
                 f"|gap| {gap:.2e}")
            if gap > tol:
                failures.append(f"{cohort}/{spec}/{metric}: gap {gap:.3e} exceeds {tol:.1e}")
    if failures:
        raise RuntimeError("reconstruction gate failed; refusing to report an interval around a "
                           "quantity that cannot be rebuilt:\n  " + "\n  ".join(failures))


def _derived(point: dict[str, float], metric: str) -> dict[str, float]:
    """Every accuracy quantity the paper states, as a function of the three pooled values."""
    who, pooled, cond = point["WHO"], point["POOLED"], point["COND"]
    out = {f"{metric}:{s}": point[s] for s in SPECS}
    out[f"{metric}:WHO-POOLED"] = who - pooled
    out[f"{metric}:POOLED-COND"] = pooled - cond
    out[f"{metric}:WHO-COND"] = who - cond
    out[f"{metric}:pct_reduction_WHO_to_POOLED"] = 100 * (who - pooled) / who
    out[f"{metric}:pct_reduction_POOLED_to_COND"] = 100 * (pooled - cond) / pooled
    out[f"{metric}:pct_reduction_WHO_to_COND"] = 100 * (who - cond) / who
    out[f"{metric}:share_of_gain_from_fitting"] = 100 * (who - pooled) / (who - cond)
    # A difference in significance is not a significant difference. Saying that one step's
    # interval excludes zero while the other's does not is a statement about evidence, not a
    # demonstration that the steps differ in size -- so the difference between the two steps is
    # estimated directly, paired inside the draw, and the paper quotes it.
    out[f"{metric}:fitting_minus_conditioning_step"] = (who - pooled) - (pooled - cond)
    return out


def sign_test(cohort: str, value: pd.DataFrame, metric: str) -> list[dict]:
    """Exact binomial sign test on the paired per-country differences.

    The bootstrap answers "how much", and for the external WHO comparison the answer is "we
    cannot say", because a handful of very high-burden countries carry the whole gap. The sign
    test answers a different and more stable question -- in how many countries does one
    reference beat the other -- and needs no distributional assumption beyond exchangeability of
    the countries. The two are reported side by side because they disagree, and the disagreement
    is itself the finding.
    """
    from scipy.stats import binomtest

    out = []
    for better, worse in (("POOLED", "WHO"), ("COND", "POOLED"), ("COND", "WHO")):
        a = value[(metric, better)]
        b = value[(metric, worse)]
        ok = a.notna() & b.notna()
        wins = int((a[ok] < b[ok]).sum())
        total = int(ok.sum())
        test = binomtest(wins, total, 0.5, alternative="two-sided")
        ci = test.proportion_ci(confidence_level=0.95, method="exact")
        out.append({
            "quantity": f"countries_where_{better}_beats_{worse}", "metric": metric,
            "cohort": cohort, "estimate": float(wins),
            "ci_low": float(ci.low * total), "ci_high": float(ci.high * total),
            "se": float("nan"),
            "method": "exact binomial sign test on paired per-country differences",
            "n_units": total, "n": total, "design_based": "",
            "note": f"{wins} of {total} countries; two-sided exact p = {test.pvalue:.3g}",
        })
    return out


def bootstrap_cohort(cohort: str, cfg: dict) -> list[dict]:
    """Percentile intervals for every accuracy quantity the paper reports for one cohort."""
    unc = cfg["uncertainty"]
    n_boot, level = int(unc["n_bootstrap"]), float(unc["ci_level"])
    lo_q, hi_q = 100 * (1 - level) / 2, 100 * (1 + level) / 2

    value, weight = country_panel(cohort)
    reconstruction_gate(cohort, value, weight, float(unc["reconstruction_tolerance"]))

    n_countries = len(value)
    n_children = (int(weight["WHO"].sum()) if cohort == "LOCO"
                  else int(len(common_support("external"))))
    rng = np.random.default_rng(int(cfg["seed"]))

    point: dict[str, float] = {}
    for metric in ("crps", "pinball"):
        point.update(_derived(aggregate(value, weight, metric), metric))

    draws: dict[str, list[float]] = {k: [] for k in point}
    for _ in range(n_boot):
        rows = rng.integers(0, n_countries, n_countries)
        for metric in ("crps", "pinball"):
            for key, val in _derived(aggregate(value, weight, metric, rows), metric).items():
                draws[key].append(val)

    # A share of a difference is only interpretable while the difference keeps its sign. The
    # external WHO-COND gap does not, so its share is reported with the interval suppressed
    # rather than printed as a number spanning several hundred per cent.
    unstable = {}
    for metric in ("crps", "pinball"):
        d = np.asarray(draws[f"{metric}:WHO-COND"], dtype=float)
        unstable[metric] = bool(np.percentile(d, lo_q) <= 0 <= np.percentile(d, hi_q))

    out = []
    for key, estimate in point.items():
        metric, quantity = key.split(":", 1)
        arr = np.asarray(draws[key], dtype=float)
        degenerate = quantity == "share_of_gain_from_fitting" and unstable[metric]
        out.append({
            "quantity": quantity, "metric": metric, "cohort": cohort,
            "estimate": estimate,
            "ci_low": np.nan if degenerate else float(np.percentile(arr, lo_q)),
            "ci_high": np.nan if degenerate else float(np.percentile(arr, hi_q)),
            "se": np.nan if degenerate else float(arr.std(ddof=1)),
            "method": ("point estimate only; interval undefined"
                       if degenerate
                       else f"country-block bootstrap ({n_boot} draws, percentile)"),
            "n_units": n_countries, "n": n_children, "design_based": "",
            "note": ("denominator (WHO minus COND) is not distinguishable from zero, so this "
                     "share has no stable interval and must not be quoted with one"
                     if degenerate
                     else "resampling unit is the country; specifications paired within a draw"),
        })
    for metric in ("crps", "pinball"):
        out += sign_test(cohort, value, metric)
    return out


# --------------------------------------------------------------------------------------------
# Design-based intervals for the prevalence and reclassification quantities
# --------------------------------------------------------------------------------------------

def _design_keys(df: pd.DataFrame) -> tuple[np.ndarray, np.ndarray]:
    """Namespace PSU and stratum by survey.

    Cluster codes restart at 1 in every survey. Pooling on the raw code would merge unrelated
    clusters from different countries into one PSU and shrink the variance for no reason.
    """
    psu = (df.survey_code.astype(str) + "|" + df.psu.astype(str)).to_numpy()
    strata = (df.survey_code.astype(str) + "|" + df.strata.astype(str)).to_numpy()
    return psu, strata


def design_rows(cohort: str, df: pd.DataFrame, design: bool, panel: str) -> list[dict]:
    """Weighted shares with an interval, for one cohort and one design panel."""
    psu, strata = _design_keys(df)
    w = df.sample_weight.to_numpy(dtype=float)
    flagged = {s: (df[f"chaz_{s}"] < CUT).to_numpy() for s in SPECS}
    out: list[dict] = []

    #: Below this many events a symmetric normal-approximation interval on a proportion is
    #: meaningless -- it runs below zero -- and the honest report is the count itself.
    min_events = 30

    def add(quantity: str, indicator: np.ndarray, subset: np.ndarray | None = None,
            note: str = "") -> None:
        sel = np.arange(len(df)) if subset is None else subset
        events = int(np.asarray(indicator, dtype=bool)[sel].sum())
        if events < min_events:
            note = (f"{events} events; fewer than {min_events}, so the interval is a "
                    f"normal-approximation artefact and must be reported as a count. "
                    + note).strip()
        est = evaluate.weighted_estimate(
            100.0 * np.asarray(indicator, dtype=float)[sel], w[sel],
            psu[sel], strata[sel], design_available=design)
        if events < min_events:
            est = dict(est, ci_low=np.nan, ci_high=np.nan, se=np.nan)
        out.append({
            "quantity": quantity, "metric": "weighted_pct", "cohort": cohort,
            "estimate": est["estimate"], "ci_low": est["ci_low"], "ci_high": est["ci_high"],
            "se": est["se"],
            "method": ("design-based (linearised, stratified, PSU-clustered)"
                       if est["design_based"]
                       else "weighted, clustering ignored -- INTERVAL TOO NARROW"),
            "n_units": int(pd.Series(psu[sel]).nunique()), "n": int(est["n"]),
            "design_based": bool(est["design_based"]),
            "note": f"{panel}. {note}".strip().rstrip("."),
        })

    for s in SPECS:
        add(f"flagged_pct:{s}", flagged[s])
    for s in ("POOLED", "COND"):
        add(f"down_shift_pct:{s}", flagged["WHO"] & ~flagged[s])
        add(f"up_shift_pct:{s}", ~flagged["WHO"] & flagged[s])

    quintile = df.wealth_quintile.to_numpy()
    for s in SPECS:
        for q in (1, 5):
            mask = np.where(quintile == q)[0]
            if len(mask) > 1:
                add(f"flagged_pct_Q{q}:{s}", flagged[s], mask, note=f"wealth quintile {q}")
    return out


def gradient_ratio_bootstrap(cohort: str, df: pd.DataFrame, cfg: dict) -> list[dict]:
    """Country-block interval for the Q1:Q5 flagging ratio.

    A ratio of two weighted shares has no closed-form design-based standard error, and the
    quantity is a statement about countries rather than about children, so it is bootstrapped on
    the same unit as the accuracy quantities.
    """
    unc = cfg["uncertainty"]
    n_boot, level = int(unc["n_bootstrap"]), float(unc["ci_level"])
    lo_q, hi_q = 100 * (1 - level) / 2, 100 * (1 + level) / 2
    countries = sorted(df.country_iso3.unique())
    by_country = {c: g for c, g in df.groupby("country_iso3")}
    rng = np.random.default_rng(int(cfg["seed"]))

    def ratio(frame: pd.DataFrame, spec: str) -> float:
        q1 = frame[frame.wealth_quintile == 1]
        q5 = frame[frame.wealth_quintile == 5]
        bottom = wshare_below(q5[f"chaz_{spec}"], q5.sample_weight, CUT)
        if bottom <= 0:
            return np.nan
        return wshare_below(q1[f"chaz_{spec}"], q1.sample_weight, CUT) / bottom

    keys = list(SPECS) + ["POOLED_over_COND", "POOLED_minus_COND"]
    point = {s: ratio(df, s) for s in SPECS}
    point["POOLED_over_COND"] = point["POOLED"] / point["COND"]
    point["POOLED_minus_COND"] = point["POOLED"] - point["COND"]

    draws: dict[str, list[float]] = {k: [] for k in keys}
    for _ in range(n_boot):
        pick = rng.integers(0, len(countries), len(countries))
        sample = pd.concat([by_country[countries[i]] for i in pick])
        drawn = {s: ratio(sample, s) for s in SPECS}
        for s in SPECS:
            draws[s].append(drawn[s])
        # The scientific claim is a contrast between two references on the same children, so it
        # is formed inside the draw. Comparing two separately-bootstrapped intervals would
        # discard the pairing and overstate the uncertainty.
        draws["POOLED_over_COND"].append(drawn["POOLED"] / drawn["COND"])
        draws["POOLED_minus_COND"].append(drawn["POOLED"] - drawn["COND"])

    out = []
    for key in keys:
        arr = np.asarray(draws[key], dtype=float)
        arr = arr[np.isfinite(arr)]
        dropped = n_boot - len(arr)
        note = (f"{dropped} of {n_boot} draws contained no flagged richest-quintile child and "
                f"are excluded" if dropped else "")
        if key == "COND":
            note = (f"{100 * float((arr < 1).mean()):.1f}% of draws put the ratio below 1. "
                    + note).strip()
        if key in ("POOLED_over_COND", "POOLED_minus_COND"):
            note = ("paired within draw: the contrast between conditioning sets, not two "
                    "independent intervals. " + note).strip()
        out.append({
            "quantity": f"gradient_ratio_Q1_Q5:{key}", "metric": "ratio", "cohort": cohort,
            "estimate": point[key],
            "ci_low": float(np.percentile(arr, lo_q)),
            "ci_high": float(np.percentile(arr, hi_q)),
            "se": float(arr.std(ddof=1)),
            "method": f"country-block bootstrap ({n_boot} draws, percentile)",
            "n_units": len(countries), "n": int(len(df)), "design_based": "",
            "note": note,
        })
    return out


# --------------------------------------------------------------------------------------------

def main() -> int:
    _utf8_stdout()
    global CUT
    cfg = config()
    CUT = float(cfg["thresholds"]["reclass_cutpoint"])

    _log("=" * 100)
    _log("PHASE 9 -- uncertainty for the quantities the manuscript leads with")
    _log("=" * 100)
    _log(f"  bootstrap unit : {cfg['uncertainty']['bootstrap_unit']}")
    _log(f"  draws          : {cfg['uncertainty']['n_bootstrap']}")
    _log(f"  seed           : {cfg['seed']}  (config.yaml, as every other RNG in this repo)")
    _log(f"  cut-point      : {CUT}")

    rows: list[dict] = []

    _log("\n1. RECONSTRUCTION GATES AND ACCURACY INTERVALS")
    for cohort in ("LOCO", "EXTERNAL"):
        rows += bootstrap_cohort(cohort, cfg)
    _log("   both cohorts rebuild their published pooled figures; the bootstrap is legitimate")

    _log("\n2. DESIGN-BASED INTERVALS")
    train = common_support("train")
    external = common_support("external")
    rows += design_rows("LOCO", train, True, "all 36 DHS surveys carry PSU and stratum")
    rows += design_rows("EXTERNAL", external, False,
                        "all 39 MICS surveys; 12 lack a usable PSU or stratum (D-E)")
    capable = external[external.design_based_ci_available.astype(bool)]
    rows += design_rows("EXTERNAL-design-capable", capable, True,
                        "27 of 39 MICS surveys, those carrying PSU and stratum")
    _log(f"   external design-capable subset: {len(capable):,} of {len(external):,} children")

    _log("\n3. GRADIENT RATIO INTERVALS")
    rows += gradient_ratio_bootstrap("LOCO", train, cfg)
    rows += gradient_ratio_bootstrap("EXTERNAL", external, cfg)

    df = pd.DataFrame(rows)
    TABLES.mkdir(parents=True, exist_ok=True)
    out = TABLES / "uncertainty_intervals.csv"
    df.to_csv(out, index=False)

    _log("\n" + "-" * 100)
    _log("HEADLINE INTERVALS")
    _log("-" * 100)
    show = df[(df.metric == "crps") & df.quantity.isin(
        ["WHO", "POOLED", "COND", "WHO-POOLED", "POOLED-COND",
         "share_of_gain_from_fitting"])]
    for _, r in show.iterrows():
        _log(f"  {r.cohort:9s} CRPS {r.quantity:26s} "
             f"{r.estimate:8.3f}  [{r.ci_low:8.3f}, {r.ci_high:8.3f}]")
    for _, r in df[df.quantity.str.startswith("gradient_ratio")].iterrows():
        _log(f"  {r.cohort:9s} {r.quantity:31s} "
             f"{r.estimate:8.3f}  [{r.ci_low:8.3f}, {r.ci_high:8.3f}]")
    _log(f"\nWrote {out}  ({len(df)} rows)")
    return 0


if __name__ == "__main__":
    sys.exit(main())
