"""Pure helpers for the microdata audit: distribution summaries, age heaping, terminal-digit
preference, weighted means and grouped summaries. Decimal divisors and special-code conventions
are transcribed from the cited variable notes, never inferred.
"""

from __future__ import annotations

import numpy as np
import pandas as pd

# ---------------------------------------------------------------------------
# DHS decimal divisors — docs/variable_notes.md §1 (implied decimal places).
# ---------------------------------------------------------------------------
DHS_DIVISORS: dict[str, float] = {
    "hw2": 10.0,    # child weight kg  (1 dp)
    "hw3": 10.0,    # child height cm  (1 dp)
    "v437": 10.0,   # mother weight kg (1 dp)
    "v438": 10.0,   # mother height cm (1 dp)
    "hw70": 100.0,  # HAZ ×100 (2 dp)
    "hw71": 100.0,  # WAZ ×100
    "hw72": 100.0,  # WHZ ×100
    "v005": 1_000_000.0,  # woman's sample weight (6 dp)
}

# DHS anthropometry validity — docs/variable_notes.md §3: z-scores valid/non-flagged when < 9990;
# raw hw2/hw3 use the same >=9990 band for special codes. hw13 == 0 means "measured".
DHS_ZSCORE_VALID_MAX = 9990        # hw70/71/72 (and raw hw2/hw3) special codes are >= this
DHS_MEASURED_CODE = 0              # hw13 == 0 -> measured

# MICS anthropometry — docs/variable_notes.md §5.1: z-scores are ACTUAL values (not ×100) with
# out-of-range sentinels near 99.9x (WHO *2 variants). A |z| >= this is a sentinel, not a value.
MICS_ZSCORE_SENTINEL = 90.0
MICS_HEIGHT_SENTINEL = 900.0       # AN11 sentinels are 999.4/.5/.6/.9 (cm)
MICS_WEIGHT_SENTINEL = 90.0        # AN8 sentinels near 99.x (kg)

# WHO-2006 biologically-implausible flag bounds — docs/quality_criteria.md §1 (WHZ upper +5,
# source-typo-corrected). Passed in from config in the script; defaults kept here for tests.
WHO_FLAG_BOUNDS: dict[str, tuple[float, float]] = {
    "haz": (-6.0, 6.0),
    "waz": (-6.0, 5.0),
    "whz": (-5.0, 5.0),
}

# Maternal-height plausible bounds (cm) — study protocol, Phase 2 cascade step 6 / config.
MOTHER_HEIGHT_BOUNDS = (120.0, 200.0)

PERCENTILES = [1, 3, 5, 10, 25, 50, 75, 90, 95, 97, 99]


def describe_series(x: pd.Series | np.ndarray, name: str,
                    percentiles: list[int] = PERCENTILES) -> dict:
    """Summary stats for a numeric array (already cleaned of special codes by the caller)."""
    s = pd.Series(x).dropna()
    out: dict = {"variable": name, "n": int(s.size)}
    if s.empty:
        out.update({k: np.nan for k in
                    ["min", "max", "mean", "sd", "median"] + [f"p{p}" for p in percentiles]})
        return out
    out.update({
        "min": float(s.min()), "max": float(s.max()), "mean": float(s.mean()),
        "sd": float(s.std(ddof=1)) if s.size > 1 else 0.0, "median": float(s.median()),
    })
    for p, v in zip(percentiles, np.percentile(s, percentiles)):
        out[f"p{p}"] = float(v)
    return out


def age_heaping(age_months: pd.Series | np.ndarray, heap_points=(12, 24, 36, 48)) -> dict:
    """Counts at heap ages and a simple heaping ratio vs neighbouring months (0-59mo)."""
    s = pd.Series(age_months).dropna().astype(int)
    s = s[(s >= 0) & (s <= 59)]
    n = int(s.size)
    counts = s.value_counts().to_dict()
    out: dict = {"n_0_59": n}
    for h in heap_points:
        c_h = counts.get(h, 0)
        neigh = np.mean([counts.get(h - 1, 0), counts.get(h + 1, 0)])
        out[f"count_{h}m"] = int(c_h)
        out[f"heap_ratio_{h}m"] = round(c_h / neigh, 3) if neigh > 0 else np.nan
    return out


def myers_index(values: pd.Series | np.ndarray) -> float:
    """Myers' blended index of terminal-digit (0-9) preference. 0 = no preference; higher = more.

    Computed on the last digit of the integer part (e.g. height in cm, or height×10 -> mm digit).
    Returns the blended index in [0, 90]; ~<10 is 'low' preference (MR16 §3, docs/quality_criteria.md).
    """
    s = pd.Series(values).dropna().astype(float)
    digits = (np.floor(s).astype(np.int64) % 10)
    n = digits.size
    if n == 0:
        return float("nan")
    # Standard Myers: blend two starting points; here the common simplified terminal-digit form.
    counts = np.array([(digits == d).sum() for d in range(10)], dtype=float)
    prop = counts / counts.sum()
    return float(np.sum(np.abs(prop - 0.1)) * 100 / 2)  # deviation from uniform 10%, scaled


def weighted_mean(x: pd.Series, w: pd.Series) -> float:
    """Weighted mean of x with weights w, over rows where both are present."""
    df = pd.DataFrame({"x": x, "w": w}).dropna()
    if df.empty or df["w"].sum() == 0:
        return float("nan")
    return float(np.average(df["x"], weights=df["w"]))


def group_means(value: pd.Series, group: pd.Series, weight: pd.Series | None = None) -> pd.DataFrame:
    """Descriptive mean of `value` by `group` category (optionally weighted). NON-causal summary."""
    df = pd.DataFrame({"value": value, "group": group})
    df["weight"] = weight if weight is not None else 1.0
    df = df.dropna(subset=["value", "group"])
    rows = []
    for g, sub in df.groupby("group"):
        rows.append({
            "group": g, "n": int(len(sub)),
            "mean": weighted_mean(sub["value"], sub["weight"]),
            "unweighted_mean": float(sub["value"].mean()),
        })
    return pd.DataFrame(rows).sort_values("group").reset_index(drop=True)


def safe_corr(a: pd.Series, b: pd.Series, method: str = "pearson") -> tuple[float, int]:
    """(correlation, n) between two numeric series over complete pairs. Descriptive only."""
    df = pd.DataFrame({"a": a, "b": b}).dropna()
    if len(df) < 3 or df["a"].nunique() < 2 or df["b"].nunique() < 2:
        return float("nan"), int(len(df))
    return float(df["a"].corr(df["b"], method=method)), int(len(df))
