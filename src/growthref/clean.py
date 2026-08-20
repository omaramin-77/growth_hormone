"""The exclusion cascade, z-score recomputation and plausibility rules. Every step returns its
input and output counts, criterion, threshold and reason, and individual-level quality never
triggers a survey-level exclusion.
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import yaml

from growthref import who_lms

REPO_ROOT = Path(__file__).resolve().parents[2]
CONFIG_PATH = REPO_ROOT / "config.yaml"

#: WHO-2006 age domain: the LMS tables run to 1826 days and z-scores are defined for children
#: under 60 completed months (who_lms; R/z-score-helper.R L172).
MAX_AGE_DAYS = 1826


@dataclass
class Step:
    """One cascade step's audit row."""

    order: int
    step: str
    criterion: str
    threshold: str
    reason: str
    evidence: str
    n_in: int
    n_out: int

    @property
    def n_dropped(self) -> int:
        return self.n_in - self.n_out

    def as_row(self, survey: str, programme: str, n_start: int) -> dict[str, Any]:
        return {
            "programme": programme, "survey": survey, "order": self.order, "step": self.step,
            "criterion": self.criterion, "threshold": self.threshold, "reason": self.reason,
            "evidence": self.evidence,
            "n_in": self.n_in, "n_out": self.n_out, "n_dropped": self.n_dropped,
            "pct_dropped_of_step_input": (round(100 * self.n_dropped / self.n_in, 4)
                                          if self.n_in else 0.0),
            "pct_dropped_of_survey_start": (round(100 * self.n_dropped / n_start, 4)
                                            if n_start else 0.0),
            "pct_remaining_of_survey_start": (round(100 * self.n_out / n_start, 4)
                                              if n_start else 0.0),
        }


def load_config() -> dict[str, Any]:
    return yaml.safe_load(CONFIG_PATH.read_text(encoding="utf-8"))


def recompute_zscores(df: pd.DataFrame) -> pd.DataFrame:
    """WHO-2006 HAZ/WAZ/WHZ recomputed from the raw measurements (config zscore_source).

    Uses :mod:`growthref.who_lms`, ported from the vendored WHO ``anthro`` source. Validated in
    Phase 1b (DHS: 31/36 at r > 0.999, 9 exact) and Phase 1c (MICS: 37/39 at r >= 0.999, 34
    exact). This function does not re-run that gate; it is the same engine those gates verified.
    """
    z = who_lms.zscores(
        sex=df["child_sex"], age_days=df["child_age_days"], age_months=df["child_age_months"],
        height_cm=df["child_height_cm"], weight_kg=df["child_weight_kg"],
        measured_lying=df["measured_lying"],
    )
    out = df.copy()
    out["haz"] = z["zlen"].to_numpy()
    out["waz"] = z["zwei"].to_numpy()
    out["whz"] = z["zwfl"].to_numpy()
    out["lenhei_adjusted"] = z["lenhei_adjusted"].to_numpy()
    return out


def run_cascade(df: pd.DataFrame, cfg: dict[str, Any]) -> tuple[pd.DataFrame, list[dict]]:
    """Apply the Phase-2 exclusion cascade to one survey.

    Returns ``(cleaned, cascade_rows)``. The cleaned frame carries the recomputed z-scores and
    the plausibility flags; it has **not** been filtered on any covariate.
    """
    programme = df["program"].iloc[0] if len(df) else "?"
    survey = df["survey_code"].iloc[0] if len(df) else "?"
    thresholds = cfg["thresholds"]
    haz_lo, haz_hi = thresholds["flag_haz"]
    waz_lo, waz_hi = thresholds["flag_waz"]
    whz_lo, whz_hi = thresholds["flag_whz"]
    mh_lo, mh_hi = thresholds["mother_height_cm_bounds"]

    n_start = len(df)
    steps: list[Step] = []
    work = df

    def record(order: int, step: str, keep: pd.Series, *, criterion: str, threshold: str,
               reason: str, evidence: str) -> None:
        nonlocal work
        n_in = len(work)
        work = work.loc[keep.reindex(work.index).fillna(False)]
        steps.append(Step(order, step, criterion, threshold, reason, evidence, n_in, len(work)))

    # --- 1. measurement outcome -------------------------------------------
    # DHS records the outcome explicitly in hw13 (0 = measured). MICS has no equivalent
    # variable; an unsuccessful measurement is recorded there by the sentinel codes already
    # stripped at ingest, so for MICS this step is a no-op and is logged as such rather than
    # silently skipped.
    if programme == "DHS":
        keep = work["measure_status"] == 0
        record(1, "measurement successful", keep,
               criterion="measure_status (hw13) == 0",
               threshold="hw13 == 0 (measured)",
               reason="every other hw13 code is an unsuccessful measurement",
               evidence="variable_notes.md §2 (all 44 surveys)")
    else:
        steps.append(Step(1, "measurement successful",
                          "no MICS equivalent of hw13",
                          "n/a",
                          "MICS marks an unsuccessful measurement by sentinel codes, stripped "
                          "at ingest and counted in the sentinel table",
                          "DEVIATIONS D12; mics_ingest_summary.csv",
                          len(work), len(work)))

    # --- 2. age eligibility ------------------------------------------------
    age_days = pd.to_numeric(work["child_age_days"], errors="coerce")
    age_months = pd.to_numeric(work["child_age_months"], errors="coerce")
    record(2, "age eligible", age_days.between(0, MAX_AGE_DAYS) & (age_months < 60),
           criterion="0 <= child_age_days <= 1826 and child_age_months < 60",
           threshold=f"[0, {MAX_AGE_DAYS}] days; < 60 months",
           reason="the WHO-2006 LMS tables are defined only on this domain",
           evidence="who_lms (R/z-score-helper.R L172; lenanthro max age 1826)")

    # --- 3. sex validity ---------------------------------------------------
    record(3, "sex valid", work["child_sex"].isin([1, 2]),
           criterion="child_sex in {1, 2}",
           threshold="1 = male, 2 = female",
           reason="the growth standard is sex-specific; no other code can be scored",
           evidence="who_lms.zscores; DHS b4 / MICS HL4")

    # --- 4. height validity ------------------------------------------------
    height = pd.to_numeric(work["child_height_cm"], errors="coerce")
    record(4, "height present and positive", height.notna() & (height > 0),
           criterion="child_height_cm present and > 0",
           threshold="> 0 cm",
           reason="a missing or non-positive measurement cannot be scored; sentinels were "
                  "already removed at ingest",
           evidence="who_lms (measure <= 0 -> NA); DEVIATIONS D12")

    # --- 5. weight validity ------------------------------------------------
    weight = pd.to_numeric(work["child_weight_kg"], errors="coerce")
    record(5, "weight present and positive", weight.notna() & (weight > 0),
           criterion="child_weight_kg present and > 0",
           threshold="> 0 kg",
           reason="as for height; needed for WAZ and WHZ",
           evidence="who_lms (measure <= 0 -> NA); DEVIATIONS D12")

    # --- 6. recompute z-scores --------------------------------------------
    work = recompute_zscores(work)
    steps.append(Step(6, "recompute WHO-2006 z-scores",
                      "Z = ((y/M)^L - 1)/(L*S) from the vendored WHO anthro LMS tables",
                      "n/a (no row dropped)",
                      "config zscore_source: recompute_from_raw — never the programme-supplied "
                      "value. HAZ uses the unadjusted formula (DEVIATIONS D2)",
                      "variable_notes.md §8c; who_lms.py",
                      len(work), len(work)))

    # --- 7-9. each index computable ---------------------------------------
    for order, index in ((7, "haz"), (8, "waz"), (9, "whz")):
        record(order, f"{index.upper()} computable", work[index].notna(),
               criterion=f"{index} is not NA after recomputation",
               threshold="n/a",
               reason=("WHZ additionally requires the measurement to fall inside the "
                       "weight-for-length/height table range (45-110 / 65-120 cm)"
                       if index == "whz" else
                       "NA here means the (sex, age) lookup or the measurement was invalid"),
               evidence="who_lms.zscores validity conditions")

    # --- 10. biological plausibility (the pre-registered WHO-2006 flags) ---
    plausible = (work["haz"].between(haz_lo, haz_hi)
                 & work["waz"].between(waz_lo, waz_hi)
                 & work["whz"].between(whz_lo, whz_hi))
    record(10, "anthropometric plausibility", plausible,
           criterion="HAZ in [-6, 6] and WAZ in [-6, 5] and WHZ in [-5, 5]",
           threshold=f"HAZ [{haz_lo}, {haz_hi}]; WAZ [{waz_lo}, {waz_hi}] (asymmetric); "
                     f"WHZ [{whz_lo}, {whz_hi}]",
           reason="pre-registered WHO-2006 flags; extreme values are overwhelmingly measurement "
                  "or data-entry error",
           evidence="quality_criteria.md §1 (MR16 p.3, PDF p.19); config thresholds.flag_*")

    # --- 11. maternal height plausibility ---------------------------------
    # The study protocol, Phase 2 step 6, says "Drop mother height outside 120-200 cm", which is ambiguous
    # between dropping the CHILD and blanking the VALUE. We blank the value: an implausible
    # maternal height is a bad covariate, not an invalid child, and dropping the child would
    # remove them from REDUCED too, which does not use maternal height. The alternative reading
    # is counted and reported so the choice is visible (DEVIATIONS D14).
    mh = pd.to_numeric(work["mother_height_cm"], errors="coerce")
    implausible_mh = mh.notna() & ~mh.between(mh_lo, mh_hi)
    n_implausible = int(implausible_mh.sum())
    work = work.copy()
    work.loc[implausible_mh, "mother_height_cm"] = np.nan
    steps.append(Step(11, "maternal height plausibility",
                      f"mother_height_cm in [{mh_lo}, {mh_hi}] cm",
                      f"[{mh_lo}, {mh_hi}] cm",
                      f"value blanked, child retained ({n_implausible} value(s) blanked). "
                      "Dropping the child instead would also remove them from REDUCED, which "
                      "does not use maternal height",
                      "study protocol, Phase 2 step 6; config thresholds.mother_height_cm_bounds; "
                      "DEVIATIONS D14",
                      len(work), len(work)))

    rows = [s.as_row(survey, programme, n_start) for s in steps]
    rows.insert(0, {
        "programme": programme, "survey": survey, "order": 0, "step": "starting N",
        "criterion": "all ingested rows", "threshold": "n/a",
        "reason": "one row per DHS KR child / MICS ch.sav record; ingest drops nothing",
        "evidence": "dhs_ingest_coverage.csv / mics_ingest_coverage.csv",
        "n_in": n_start, "n_out": n_start, "n_dropped": 0,
        "pct_dropped_of_step_input": 0.0, "pct_dropped_of_survey_start": 0.0,
        "pct_remaining_of_survey_start": 100.0,
    })
    for row in rows:
        row["n_maternal_height_blanked"] = n_implausible if row["order"] == 11 else ""
    return work, rows


#: Covariate -> the column that carries it, for completeness accounting. ``region`` and
#: ``urban_rural`` are survey-coded categoricals; ``country_iso3`` is always present.
_COVARIATE_COLUMNS = {
    "child_age_months": "child_age_months",
    "child_sex": "child_sex",
    "country_iso3": "country_iso3",
    "mother_height_cm": "mother_height_cm",
    "wealth_score": "wealth_score",
    "wealth_quintile": "wealth_quintile",
    "mother_edu_level3": "mother_edu_level3",
    "mother_edu_level4": "mother_edu_level4",
    "mother_edu_level2": "mother_edu_level2",
    "urban_rural": "urban_rural",
    "region": "region",
    "birth_order": "birth_order",
}


def specification_completeness(df: pd.DataFrame, variants: dict[str, list[str]]) -> pd.DataFrame:
    """Per-specification complete-case counts, and the per-covariate cause of incompleteness.

    Computed, never applied: the cleaned frame is not filtered by this. It answers "how many
    children could a given specification use", and *which covariate* is responsible when the
    answer is small.
    """
    rows: list[dict] = []
    for name, covariates in variants.items():
        columns = [_COVARIATE_COLUMNS.get(c, c) for c in covariates]
        missing_columns = [c for c in columns if c not in df.columns]
        present = [c for c in columns if c in df.columns]
        complete = df[present].notna().all(axis=1) if present else pd.Series(False, df.index)
        if missing_columns:
            complete = pd.Series(False, index=df.index)
        row = {
            "specification": name, "n_total": len(df),
            "n_complete": int(complete.sum()),
            "pct_complete": round(100 * float(complete.mean()), 3) if len(df) else 0.0,
            "columns_absent_from_data": ",".join(missing_columns),
        }
        for covariate in present:
            row[f"pct_missing_{covariate}"] = round(
                100 * float(df[covariate].isna().mean()), 3)
        rows.append(row)
    return pd.DataFrame(rows)
