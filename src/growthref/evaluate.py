"""Distributional evaluation metrics -- CRPS, pinball loss, centile coverage and PIT calibration --
with survey-weighted estimation that reports whether the interval it returns is design-based.
"""

from __future__ import annotations

import numpy as np
import pandas as pd
from scipy.stats import norm

#: Nominal centiles whose empirical coverage is reported (study protocol, Phase 5).
NOMINAL_CENTILES = (0.03, 0.10, 0.50, 0.90, 0.97)


def pinball(y: np.ndarray, quantiles: np.ndarray, taus: np.ndarray,
            weights: np.ndarray | None = None) -> float:
    """Mean pinball (quantile) loss over the tau grid."""
    e = y[:, None] - quantiles
    loss = np.maximum(taus[None, :] * e, (taus[None, :] - 1) * e).mean(axis=1)
    return _wmean(loss, weights)


def crps(y: np.ndarray, quantiles: np.ndarray, taus: np.ndarray,
         weights: np.ndarray | None = None) -> float:
    """CRPS via the quantile decomposition ``CRPS = 2 * integral_0^1 pinball_tau dtau``.

    The identity is exact; the tau grid makes it an approximation. The same grid is used for
    every model, so model comparisons are unaffected by the approximation.
    """
    e = y[:, None] - quantiles
    loss = np.maximum(taus[None, :] * e, (taus[None, :] - 1) * e)
    per_row = 2 * np.trapezoid(loss, x=taus, axis=1) / (taus[-1] - taus[0])
    return _wmean(per_row, weights)


def coverage(y: np.ndarray, quantiles: np.ndarray, taus: np.ndarray,
             weights: np.ndarray | None = None,
             nominal: tuple[float, ...] = NOMINAL_CENTILES) -> dict[str, float]:
    """Empirical share of observations below each nominal centile.

    Perfect calibration puts the empirical share equal to the nominal one.
    """
    out: dict[str, float] = {}
    for level in nominal:
        idx = int(np.argmin(np.abs(taus - level)))
        below = (y < quantiles[:, idx]).astype(float)
        out[f"coverage_{level:g}"] = _wmean(below, weights)
    return out


def pit_values(z: np.ndarray) -> np.ndarray:
    """Probability-integral transform of a conditional z-score.

    If the reference is correctly specified, ``cHAZ`` is standard normal and its PIT is uniform.
    """
    return norm.cdf(z)


def calibration_error(z: np.ndarray, weights: np.ndarray | None = None,
                      n_bins: int = 20) -> dict[str, float]:
    """Departure of the PIT from uniformity: mean absolute and maximum bin error."""
    pit = pit_values(z)
    ok = np.isfinite(pit)
    if ok.sum() < 2:
        return {"mean_calibration_error": np.nan, "max_calibration_error": np.nan}
    w = np.ones(ok.sum()) if weights is None else np.asarray(weights, float)[ok]
    edges = np.linspace(0, 1, n_bins + 1)
    observed, _ = np.histogram(pit[ok], bins=edges, weights=w)
    observed = observed / w.sum()
    expected = 1.0 / n_bins
    errors = np.abs(observed - expected)
    return {"mean_calibration_error": float(errors.mean()),
            "max_calibration_error": float(errors.max())}


def normality_gate(z: np.ndarray, weights: np.ndarray | None = None,
                   mean_tol: float = 0.1, sd_tol: float = 0.15) -> dict[str, float | bool]:
    """The pre-registered gate: cHAZ must be approximately standard normal on held-out data.

    The study protocol, Phase 4: mean within 0.1 of 0 and SD within 0.15 of 1. Reported, and its
    pass/fail recorded — a specification that fails it is miscalibrated and any reclassification
    computed from it is not interpretable.
    """
    ok = np.isfinite(z)
    if ok.sum() < 2:
        return {"chaz_mean": np.nan, "chaz_sd": np.nan, "passes_normality_gate": False}
    w = None if weights is None else np.asarray(weights, float)[ok]
    mean = _wmean(z[ok], w)
    sd = float(np.sqrt(_wmean((z[ok] - mean) ** 2, w)))
    return {"chaz_mean": mean, "chaz_sd": sd,
            "passes_normality_gate": bool(abs(mean) <= mean_tol and abs(sd - 1.0) <= sd_tol)}


def _wmean(values: np.ndarray, weights: np.ndarray | None) -> float:
    v = np.asarray(values, dtype=float)
    ok = np.isfinite(v)
    if not ok.any():
        return float("nan")
    if weights is None:
        return float(v[ok].mean())
    w = np.asarray(weights, dtype=float)[ok]
    w = np.where(np.isfinite(w), w, 0.0)
    return float(np.sum(v[ok] * w) / np.sum(w)) if w.sum() > 0 else float("nan")


def weighted_estimate(values: np.ndarray, weights: np.ndarray,
                      psu: np.ndarray | None = None, strata: np.ndarray | None = None,
                      design_available: bool = True) -> dict[str, float | bool]:
    """Survey-weighted mean with a design-based interval where the design exists.

    The variance uses the standard linearisation for a stratified multi-stage design: PSU-level
    totals within stratum, summed across strata. Where the design is unavailable the interval is
    computed from the weighted variance **without clustering**, and ``design_based`` is returned
    as ``False`` so no caller can mistake one for the other. Such an interval is **too narrow**,
    because ignoring clustering understates variance.
    """
    v = np.asarray(values, dtype=float)
    w = np.asarray(weights, dtype=float)
    ok = np.isfinite(v) & np.isfinite(w) & (w > 0)
    if ok.sum() < 2:
        return {"estimate": np.nan, "se": np.nan, "ci_low": np.nan, "ci_high": np.nan,
                "n": int(ok.sum()), "design_based": False}
    v, w = v[ok], w[ok]
    total = w.sum()
    estimate = float((v * w).sum() / total)

    usable_design = design_available and psu is not None
    if usable_design:
        p = pd.Series(np.asarray(psu, dtype=object)[ok]).astype(str)
        h = (pd.Series(np.asarray(strata, dtype=object)[ok]).astype(str)
             if strata is not None else pd.Series(["1"] * len(v)))
        resid = w * (v - estimate)
        frame = pd.DataFrame({"stratum": h.to_numpy(), "psu": p.to_numpy(), "r": resid})
        cluster_totals = frame.groupby(["stratum", "psu"], sort=False)["r"].sum().reset_index()
        variance = 0.0
        for _, grp in cluster_totals.groupby("stratum", sort=False):
            n_psu = len(grp)
            if n_psu < 2:
                continue  # a single-PSU stratum contributes no estimable within-stratum variance
            variance += n_psu / (n_psu - 1) * ((grp["r"] - grp["r"].mean()) ** 2).sum()
        se = float(np.sqrt(variance) / total) if variance > 0 else float("nan")
        if not np.isfinite(se):
            usable_design = False
    if not usable_design:
        # No clustering information: weighted variance of the mean. Narrower than the truth.
        var = float((w * (v - estimate) ** 2).sum() / total)
        effective_n = float(total ** 2 / (w ** 2).sum())
        se = float(np.sqrt(var / effective_n)) if effective_n > 0 else float("nan")

    return {"estimate": estimate, "se": se,
            "ci_low": estimate - 1.96 * se, "ci_high": estimate + 1.96 * se,
            "n": int(len(v)), "design_based": bool(usable_design)}


def evaluate_reference(y: np.ndarray, quantiles: np.ndarray, taus: np.ndarray,
                       z: np.ndarray, weights: np.ndarray | None = None) -> dict:
    """All distributional metrics for one reference on one evaluation set."""
    out: dict = {
        "n": int(np.isfinite(y).sum()),
        "crps": crps(y, quantiles, taus, weights),
        "pinball": pinball(y, quantiles, taus, weights),
        "pct_outside_quantile_grid": float(100 * np.nanmean(
            (y < quantiles[:, 0]) | (y > quantiles[:, -1]))),
    }
    out.update(coverage(y, quantiles, taus, weights))
    out.update(calibration_error(z, weights))
    out.update(normality_gate(z, weights))
    return out
