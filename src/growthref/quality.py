"""Per-survey anthropometric data-quality diagnostics and their interpretive severity bands. These
metrics never exclude anything; they produce a recommendation column for human decision.
"""

from __future__ import annotations

import numpy as np
import pandas as pd

#: Digits whose over-representation MR16 calls terminal-digit preference (quality_criteria §3).
PREFERRED_DIGITS = (0, 5)

#: Ages in months at which MR16 examines heaping (study protocol, Phase 2).
HEAPING_AGES = (12, 24, 36, 48)


def myers_index(values: pd.Series, lo: float, hi: float, scale: int = 1) -> float:
    """Myers' Blended Index — detects any terminal-digit preference, not only 0/5.

    *(quality_criteria.md §3, MR16 §2.2.2 p.8 and §3.3 p.26: "should ideally be zero if there
    were no heaping"; "< 10" was achieved for height by only 7 of 52 surveys.)*

    ``scale`` puts the measurement on the units of its **recorded precision**, which is what
    "terminal digit" means. Height and length are recorded to the nearest 0.1 cm and weight to the
    nearest 0.1 kg (MR16 §3.3 p.26), so both take ``scale=10``; age in completed months is already
    integral and takes ``scale=1``. Getting this wrong is not subtle: computing the index on the
    centimetre digit instead of the millimetre digit returned values below 10 for all 75 surveys,
    which contradicts MR16's own finding that most surveys sit in double digits for height.

    The blended weighting removes the distribution artefact a raw digit count would show. Result
    is on the conventional 0-90 scale: 0 = no preference.
    """
    v = pd.to_numeric(values, errors="coerce").dropna()
    v = v[(v >= lo) & (v <= hi)] * scale
    if len(v) < 100:
        return float("nan")
    integers = np.rint(v.to_numpy()).astype(int)
    digits = integers % 10

    blended = np.zeros(10, dtype=float)
    for digit in range(10):
        # Two sums starting one decade apart, weighted 1..10 and 9..0, as in Myers' method.
        start_a = int(lo * scale) + ((digit - int(lo * scale)) % 10)
        start_b = start_a + 10
        count_a = int(((integers >= start_a) & (digits == digit)).sum())
        count_b = int(((integers >= start_b) & (digits == digit)).sum())
        blended[digit] = count_a * (digit + 1) + count_b * (9 - digit)
    total = blended.sum()
    if total <= 0:
        return float("nan")
    percentages = 100 * blended / total
    return float(np.abs(percentages - 10).sum() / 2)


def terminal_digit_preference(values: pd.Series) -> dict[str, float]:
    """MR16's two simple digit-preference statistics for a measurement recorded to 0.1 units.

    *(quality_criteria.md §3: "the percentage of observations with final digit 0 or 5 minus the
    expected percentage" and "the ratio of observed cases with final digit 0 or 5 to the
    expected number". Height and weight are recorded to the nearest 0.1 cm / 0.1 kg — MR16 §3.3
    p.26 — so the terminal digit is the first decimal place.)*
    """
    v = pd.to_numeric(values, errors="coerce").dropna()
    if len(v) < 100:
        return {"pct_digit_0_5": float("nan"), "difference": float("nan"), "ratio": float("nan")}
    decimal = np.rint(v.to_numpy() * 10).astype(int) % 10
    observed = float(100 * np.isin(decimal, PREFERRED_DIGITS).mean())
    expected = 100 * len(PREFERRED_DIGITS) / 10
    return {"pct_digit_0_5": round(observed, 3),
            "difference": round(observed - expected, 3),
            "ratio": round(observed / expected, 4)}


def age_heaping(age_months: pd.Series, ages: tuple[int, ...] = HEAPING_AGES) -> dict[str, float]:
    """Excess of children reported at each round age, against the local neighbourhood.

    An index of 1.0 means the age is as common as its neighbours; above 1 means heaping. Compared
    against the mean of the two adjacent months rather than a uniform expectation, because the
    true age distribution is not flat.
    """
    a = pd.to_numeric(age_months, errors="coerce").dropna().astype(int)
    counts = a.value_counts()
    out: dict[str, float] = {}
    for age in ages:
        neighbours = [counts.get(age - 1, 0), counts.get(age + 1, 0)]
        expected = float(np.mean(neighbours))
        out[f"heap_{age}m"] = (round(counts.get(age, 0) / expected, 3)
                               if expected > 0 else float("nan"))
    return out


def haz_age_slope(haz: pd.Series, age_months: pd.Series) -> float:
    """Ordinary least-squares slope of HAZ on age in months, per 12 months.

    *(quality_criteria.md §2, MR16 p.4: "if the HAZ distribution is found to decrease with
    increasing age, one may reasonably assume that the measurements of infant length are of poor
    quality.")*

    A descriptive diagnostic only — this is not a growth reference and nothing is predicted from
    it. A genuinely declining HAZ profile is also a real epidemiological phenomenon, so a negative
    slope is reported, never treated on its own as proof of poor measurement.
    """
    frame = pd.DataFrame({"haz": pd.to_numeric(haz, errors="coerce"),
                          "age": pd.to_numeric(age_months, errors="coerce")}).dropna()
    if len(frame) < 100 or frame["age"].nunique() < 5:
        return float("nan")
    slope = np.polyfit(frame["age"].to_numpy(), frame["haz"].to_numpy(), 1)[0]
    return float(round(slope * 12, 4))


def _severity(haz_sd: float, myers_height: float, pct_flagged: float) -> tuple[str, list[str]]:
    """Severity band and the reasons for it, against the documented MR16 bands.

    Bands (quality_criteria.md §2-§4): HAZ SD ~1.0-1.5 good, >= 2.0 likely a data-quality
    problem; Myers' index < 10 low heaping, double digits notable; higher % flagged = poorer.
    The S2 sensitivity thresholds in config are the same numbers, used there as an alternative
    analysis rather than as a filter here.
    """
    concerns: list[str] = []
    if pd.notna(haz_sd) and haz_sd >= 2.0:
        concerns.append(f"HAZ SD {haz_sd:.2f} >= 2.0")
    if pd.notna(myers_height) and myers_height >= 20:
        concerns.append(f"Myers height {myers_height:.1f} >= 20")
    if pd.notna(pct_flagged) and pct_flagged >= 10:
        concerns.append(f"{pct_flagged:.1f}% flagged >= 10%")
    if not concerns:
        return "none", []
    return ("high" if len(concerns) >= 2 else "moderate"), concerns


def scorecard(df: pd.DataFrame, *, n_before_flags: int, n_flagged: int) -> dict:
    """One survey's quality row. Descriptive only — see the module docstring."""
    haz_sd = float(df["haz"].std()) if df["haz"].notna().sum() > 1 else float("nan")
    pct_flagged = round(100 * n_flagged / n_before_flags, 3) if n_before_flags else float("nan")
    # Height and weight on their recorded 0.1-unit precision; age in months is already integral.
    myers_h = myers_index(df["child_height_cm"], 40, 140, scale=10)
    myers_w = myers_index(df["child_weight_kg"], 2, 40, scale=10)
    myers_age = myers_index(df["child_age_months"], 0, 59, scale=1)
    digits_h = terminal_digit_preference(df["child_height_cm"])
    digits_w = terminal_digit_preference(df["child_weight_kg"])

    severity, concerns = _severity(haz_sd, myers_h, pct_flagged)
    row = {
        "programme": df["program"].iloc[0], "survey": df["survey_code"].iloc[0],
        "country_iso3": df["country_iso3"].iloc[0], "survey_year": df["survey_year"].iloc[0],
        "n_analysed": len(df),
        "haz_mean": round(float(df["haz"].mean()), 4),
        "haz_sd": round(haz_sd, 4),
        "waz_sd": round(float(df["waz"].std()), 4),
        "whz_sd": round(float(df["whz"].std()), 4),
        "pct_flagged": pct_flagged,
        "myers_height": round(myers_h, 3), "myers_weight": round(myers_w, 3),
        "myers_age_months": round(myers_age, 3),
        "height_digit_difference": digits_h["difference"], "height_digit_ratio": digits_h["ratio"],
        "weight_digit_difference": digits_w["difference"], "weight_digit_ratio": digits_w["ratio"],
        "haz_slope_per_year": haz_age_slope(df["haz"], df["child_age_months"]),
        "pct_missing_maternal_height": round(100 * float(df["mother_height_cm"].isna().mean()), 2),
        "severity": severity,
        "concerns": "; ".join(concerns),
        # Recommendation ONLY. The study protocol, Phase 2: "DO NOT auto-exclude". Nothing in the pipeline
        # reads this column; it exists for a human decision and for the S2 sensitivity.
        "recommendation": ("review" if severity != "none" else "include"),
        "would_drop_under_S2": bool(concerns),
    }
    row.update(age_heaping(df["child_age_months"]))
    return row
