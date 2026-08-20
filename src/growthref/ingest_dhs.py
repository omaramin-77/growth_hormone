"""Reads one DHS survey's KR (children) and IR (women) recodes and harmonises them into the fixed
target schema, one row per child under five. Decimal divisors live in a single cited dict, and
categoricals are carried through as their raw stored codes.
"""

from __future__ import annotations

import math
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import pyreadstat
import yaml

from growthref import education, who_lms
from growthref.metadata import find_recode_file, read_full_metadata, read_var_metadata
from growthref.naming import DHS_COUNTRY, UNKNOWN

REPO_ROOT = Path(__file__).resolve().parents[2]
CONFIG_PATH = REPO_ROOT / "config.yaml"

# ---------------------------------------------------------------------------
# Decimal divisors — the ONLY place divisors are written (HARD RULE 1).
# Every entry cites docs/variable_notes.md §1 (the "Decimal divisors" table);
# the line reference is the row for that variable in that table.
# ---------------------------------------------------------------------------
DIVISORS: dict[str, float] = {
    "hw2":  10.0,        # child weight (kg), 1 implied decimal   — variable_notes.md §1 (hw2)
    "hw3":  10.0,        # child height (cm), 1 implied decimal   — variable_notes.md §1 (hw3)
    "v437": 10.0,        # mother weight (kg), 1 implied decimal  — variable_notes.md §1 (v437)
    "v438": 10.0,        # mother height (cm), 1 implied decimal  — variable_notes.md §1 (v438)
    "hw70": 100.0,       # HAZ ×100                                — variable_notes.md §1 (hw70)
    "hw71": 100.0,       # WAZ ×100                                — variable_notes.md §1 (hw71)
    "hw72": 100.0,       # WHZ ×100                                — variable_notes.md §1 (hw72)
    "m19":  1000.0,      # birth weight (kg), 3 implied decimals   — variable_notes.md §1 (m19)
    "v191": 100000.0,    # wealth index factor score, 5 decimals   — variable_notes.md §1 (v191)
    "v005": 1_000_000.0,  # woman's sample weight, 6 decimals      — variable_notes.md §1 (v005)
}

# ---------------------------------------------------------------------------
# Target schema (fixed column order). Source mapping documented in
# docs/variable_notes.md §8 (Phase-1 DHS target-schema source map).
# ---------------------------------------------------------------------------
SCHEMA: list[str] = [
    "survey_code", "program", "country_iso3", "survey_year",
    "cluster", "household", "mother_line",
    "child_age_months", "child_age_days", "age_days_source", "age_hw1_gap_months",
    "child_sex", "child_height_cm", "child_weight_kg", "measured_lying",
    "haz_dhs_supplied", "waz_dhs_supplied", "whz_dhs_supplied", "measure_status",
    "mother_height_cm", "mother_weight_kg", "mother_age_at_birth",
    "mother_edu_years", "mother_edu_level2", "mother_edu_level3", "mother_edu_level4",
    "wealth_quintile", "wealth_score", "region", "urban_rural",
    "birth_order", "size_at_birth", "birth_weight_kg", "months_breastfed",
    "water_source", "sanitation_type", "sample_weight", "psu", "strata",
]

# DHS source variables read from each recode. A wanted variable that a survey does not carry
# becomes an all-NA column (recorded in the coverage report), never a hard read failure.
KR_KEYS = ["v001", "v002", "v003"]
KR_WANTED = [
    "v001", "v002", "v003",           # linkage / cluster / household / mother line
    "hw1", "b19",                     # age (hw1) + agreement check (b19)
    "b4", "hw2", "hw3", "hw13", "hw15",
    "hw70", "hw71", "hw72",
    "bord", "m18", "m19", "m5",
    "b3", "v011",                     # CMC dates -> mother_age_at_birth
    "hw16", "hw17", "hw18", "hw19",   # day-precision dates -> child_age_days (§8b)
    "v008", "v016",                   # interview date (CMC + day), age-in-days fallback
    "v005", "v021", "v022", "v023", "v024", "v025",  # design (KR side)
]
IR_KEYS = ["v001", "v002", "v003"]
IR_WANTED = [
    "v001", "v002", "v003",
    "v437", "v438", "v106", "v133",
    "v190", "v191", "v024", "v025",
    "v113", "v116",
]

_MIN_MERGE_RATE = 0.95
_B19_TOL_MONTHS = 1

#: Day assigned when a child's day of birth is missing/unknown (`hw16` in {97, 98}).
#: *(Guide §11.5, PDF p.464, verbatim: "Children whose day of birth is missing or unknown are
#: randomly assigned a day of birth. In DHS-VI and earlier rounds, children were assigned day
#: 15.")* We use the deterministic day-15 convention rather than a fresh random draw so the
#: pipeline is reproducible; the affected rows are labelled in ``age_days_source``.
_IMPUTED_DOB_DAY = 15


def _log(msg: str) -> None:
    print(f"[ingest-dhs] {msg}")


def _load_config() -> dict[str, Any]:
    return yaml.safe_load(CONFIG_PATH.read_text(encoding="utf-8"))


def _survey_year_map() -> dict[str, int | None]:
    """survey_code -> resolved Gregorian year, from the Phase-0.5 dhs_survey_years.csv.

    Uses the already-resolved, cited year (calendar_resolve.py / dhs_survey_years.csv) rather than
    recomputing a calendar here. Missing/unresolved -> None (recorded, never guessed).
    """
    path = REPO_ROOT / "outputs" / "manifests" / "dhs_survey_years.csv"
    if not path.exists():
        return {}
    df = pd.read_csv(path)
    # Prefer an explicit resolved Gregorian year column if present; fall back to the
    # cmc-derived Gregorian year that this manifest carries.
    year_col = "gregorian_year" if "gregorian_year" in df.columns else "cmc_year_gregorian"
    out: dict[str, int | None] = {}
    for _, r in df.iterrows():
        y = r.get(year_col)
        out[str(r["survey"])] = None if pd.isna(y) else int(y)
    return out


def _read_recode(path: Path, wanted: list[str]) -> tuple[pd.DataFrame, list[str]]:
    """Read only the wanted vars a survey actually carries; return (df, missing_vars).

    Missing vars are NOT read (pyreadstat would raise); they are reported so the caller can add
    all-NA columns and record them in the coverage report.
    """
    available, _ = read_var_metadata(path)
    present = [v for v in wanted if v in available]
    missing = [v for v in wanted if v not in available]
    df, _meta = pyreadstat.read_dta(str(path), usecols=present)
    return df, missing


def _apply_divisors(df: pd.DataFrame) -> None:
    """Divide each raw variable present in df by its documented divisor, in place."""
    for var, div in DIVISORS.items():
        if var in df.columns:
            df[var] = pd.to_numeric(df[var], errors="coerce") / div


def _b19_disagreement_rate(kr: pd.DataFrame) -> tuple[float | None, int]:
    """Fraction of children where |hw1 - b19| > 1 month, among rows with both present.

    Returns (rate, n_compared). rate is None when b19 is absent/empty for the survey.
    """
    if "b19" not in kr.columns or "hw1" not in kr.columns:
        return None, 0
    both = kr[["hw1", "b19"]].dropna()
    if both.empty:
        return None, 0
    disagree = (both["hw1"] - both["b19"]).abs() > _B19_TOL_MONTHS
    return float(disagree.mean()), int(len(both))


def read_value_labels(path: Path, var: str) -> dict:
    """A variable's value labels from the survey's own file (HARD RULE 1 decoding authority)."""
    return read_full_metadata(path).variable_value_labels.get(var, {})


def _calendar_system(survey_code: str) -> str:
    """The survey's date calendar, from the Phase-0.5 resolution (never assumed Gregorian)."""
    path = REPO_ROOT / "outputs" / "manifests" / "dhs_survey_years.csv"
    if not path.exists():
        return UNKNOWN
    df = pd.read_csv(path)
    row = df[df["survey"] == survey_code]
    if row.empty or "calendar_system" not in df.columns:
        return UNKNOWN
    return str(row.iloc[0]["calendar_system"])


def _cmc_to_year_month(cmc: pd.Series) -> tuple[pd.Series, pd.Series]:
    """Century-month code -> (year, month). CMC = (year-1900)*12 + month (Guide §1)."""
    c = pd.to_numeric(cmc, errors="coerce")
    year = np.floor((c - 1) / 12) + 1900
    month = c - 12 * (year - 1900)
    return year, month


def _child_age_days(merged: pd.DataFrame, calendar_system: str) -> tuple[pd.Series, pd.Series]:
    """Reconstruct age in days, the basis DHS itself uses for ``hw70``.

    *(Guide §11.4, PDF p.463, verbatim: the z-score interpolation "takes into account sex, age
    (measured by difference in date of birth and date of interview, both precise to day of
    month)...".)* ``hw1`` is completed months only, so recomputing z-scores from ``hw1`` alone
    cannot reproduce DHS's own scores; the day-precision date parts are therefore carried here.

    Sources, in the order tried, recorded per row in ``age_days_source``:

    ``dates_exact``
        Date of birth = year/month from ``b3`` (CMC) with day ``hw16``; date of measurement =
        ``hw19``/``hw18``/``hw17`` (year/month/day). *(File codebook: "day of birth of child",
        "date measured (day|month|year)".)*
    ``dates_dob_day_imputed``
        As above but ``hw16`` is 97 ("inconsistent") or 98 ("don't know") *(File codebook)* and
        the day is set to :data:`_IMPUTED_DOB_DAY` per Guide §11.5.
    ``interview_date``
        Measurement date unusable; date of interview (``v008`` CMC + ``v016`` day) substituted.
    ``months_x_30.4375``
        No usable date pair — falls back to the WHO ``anthro`` month→day conversion
        (``age_to_days``, utils.R L19-L27). Also used wholesale for surveys whose dates are in a
        non-Gregorian calendar (``NP82``, Bikram Sambat), where Gregorian day arithmetic on the
        stored parts would be wrong.
    ``unresolved``
        Neither dates nor ``hw1`` available -> NA (never guessed).
    """
    n = len(merged)
    hw1 = pd.to_numeric(merged.get("hw1"), errors="coerce")

    # WHO anthro's own month->day conversion, used as the labelled fallback.
    fallback = pd.Series(who_lms.age_months_to_days(hw1), index=merged.index)

    if calendar_system != "Gregorian":
        source = pd.Series("months_x_30.4375", index=merged.index, dtype="object")
        source[hw1.isna()] = "unresolved"
        return fallback, source

    b_year, b_month = _cmc_to_year_month(merged.get("b3"))
    b_day_raw = pd.to_numeric(merged.get("hw16"), errors="coerce")
    b_day_valid = b_day_raw.between(1, 31)
    b_day = b_day_raw.where(b_day_valid, _IMPUTED_DOB_DAY)

    m_year = pd.to_numeric(merged.get("hw19"), errors="coerce")
    m_month = pd.to_numeric(merged.get("hw18"), errors="coerce")
    m_day = pd.to_numeric(merged.get("hw17"), errors="coerce")

    i_year, i_month = _cmc_to_year_month(merged.get("v008"))
    i_day = pd.to_numeric(merged.get("v016"), errors="coerce")

    def _to_date(y: pd.Series, mo: pd.Series, d: pd.Series) -> pd.Series:
        frame = pd.DataFrame({"year": y, "month": mo, "day": d})
        ok = (
            frame["year"].between(1900, 2100)
            & frame["month"].between(1, 12)
            & frame["day"].between(1, 31)
        )
        # errors="coerce" turns impossible calendar dates (e.g. 31 February) into NaT rather
        # than silently shifting them; the affected rows fall through to the next source.
        return pd.to_datetime(frame.where(ok), errors="coerce")

    dob = _to_date(b_year, b_month, b_day)
    measured = _to_date(m_year, m_month, m_day)
    interviewed = _to_date(i_year, i_month, i_day)

    age_days = pd.Series(np.nan, index=merged.index, dtype=float)
    source = pd.Series("unresolved", index=merged.index, dtype="object")

    use_measured = dob.notna() & measured.notna()
    age_days[use_measured] = (measured - dob).dt.days[use_measured]
    source[use_measured & b_day_valid] = "dates_exact"
    source[use_measured & ~b_day_valid] = "dates_dob_day_imputed"

    use_interview = ~use_measured & dob.notna() & interviewed.notna()
    age_days[use_interview] = (interviewed - dob).dt.days[use_interview]
    source[use_interview] = "interview_date"

    # A negative or implausible reconstructed age means the date parts disagree; do not keep it.
    bad = age_days.notna() & ((age_days < 0) | (age_days > 2000))
    age_days[bad] = np.nan
    source[bad] = "unresolved"

    use_fallback = age_days.isna() & hw1.notna()
    age_days[use_fallback] = fallback[use_fallback]
    source[use_fallback] = "months_x_30.4375"

    assert len(age_days) == n
    return age_days, source


def load_dhs_survey(survey_code: str) -> pd.DataFrame:
    """Load and harmonise one DHS survey into the Phase-1 target schema.

    Parameters
    ----------
    survey_code : str
        DHS survey folder / stem, e.g. ``"EG61"``. Its KR and IR recodes must exist under
        ``<data_extracted>/dhs/<survey_code>/``.

    Returns
    -------
    pandas.DataFrame
        One row per KR child, columns exactly :data:`SCHEMA`. The per-survey ingest report is
        attached as ``df.attrs['report']`` (merge rate, fallbacks used, hw1-vs-b19 disagreement,
        per-column source presence and non-missing counts).

    Raises
    ------
    FileNotFoundError
        If the survey folder or its KR/IR recode is missing.
    RuntimeError
        If the KR→IR merge match rate is below 95% (HARD RULE 2 tripwire).
    """
    cfg = _load_config()
    extracted = REPO_ROOT / cfg["paths"]["data_extracted"] / "dhs" / survey_code
    if not extracted.is_dir():
        raise FileNotFoundError(f"{survey_code}: extracted folder not found: {extracted}")

    age_var = cfg.get("age_variable", "hw1")
    if age_var != "hw1":  # locked decision (config); guard against silent drift
        raise RuntimeError(f"config age_variable={age_var!r}; Phase-1 ingest requires hw1")

    kr_path = find_recode_file(extracted, "KR")
    ir_path = find_recode_file(extracted, "IR")
    if kr_path is None:
        raise FileNotFoundError(f"{survey_code}: KR recode not found in {extracted}")
    if ir_path is None:
        raise FileNotFoundError(f"{survey_code}: IR recode not found in {extracted}")

    # Country ISO3 from the survey_code's two-letter DHS country prefix (naming.DHS_COUNTRY),
    # not the filename stem (recode filenames end in .DTA, which the stem parser does not strip).
    country_iso3 = DHS_COUNTRY.get(survey_code[:2].upper(), (UNKNOWN, UNKNOWN))[1]
    if country_iso3 == UNKNOWN:
        _log(f"{survey_code}: WARNING country code {survey_code[:2]!r} not in DHS_COUNTRY table")
    survey_year = _survey_year_map().get(survey_code)
    if survey_year is None:
        _log(f"{survey_code}: WARNING survey_year unresolved (dhs_survey_years.csv) -> NA")

    kr, kr_missing = _read_recode(kr_path, KR_WANTED)
    ir, ir_missing = _read_recode(ir_path, IR_WANTED)
    n_kr, n_ir = len(kr), len(ir)
    _log(f"{survey_code}: read KR {kr_path.name} rows={n_kr}; IR {ir_path.name} rows={n_ir}")
    if kr_missing:
        _log(f"{survey_code}: KR missing optional vars -> NA: {kr_missing}")
    if ir_missing:
        _log(f"{survey_code}: IR missing optional vars -> NA: {ir_missing}")

    # hw1-vs-b19 agreement (before any transform), logged per survey.
    b19_rate, b19_n = _b19_disagreement_rate(kr)
    if b19_rate is None:
        _log(f"{survey_code}: hw1-vs-b19 check: b19 absent -> not compared")
    else:
        _log(f"{survey_code}: hw1-vs-b19 disagreement (>1 mo) = {b19_rate:.4%} of {b19_n} children")
        if b19_rate > 0:
            _log(f"{survey_code}: WARNING hw1 and b19 disagree for {b19_rate:.4%} of children")

    # --- IR key uniqueness: the merge key must identify one woman.
    if any(k not in ir.columns for k in IR_KEYS):
        raise RuntimeError(f"{survey_code}: IR recode lacks merge keys {IR_KEYS}")
    dup = int(ir.duplicated(subset=IR_KEYS).sum())
    if dup:
        _log(f"{survey_code}: WARNING IR has {dup} duplicate (v001,v002,v003) rows -> keeping first")
        ir = ir.drop_duplicates(subset=IR_KEYS, keep="first")

    # --- KR->IR merge (HARD RULE 2: log input/output counts + match rate). ---
    if any(k not in kr.columns for k in KR_KEYS):
        raise RuntimeError(f"{survey_code}: KR recode lacks merge keys {KR_KEYS}")
    # Rename IR's region/urban-rural so the schema's region/urban_rural come unambiguously from
    # the IR side, while KR's own v024/v025 stay available for the strata fallback (§4).
    ir_ren = ir.rename(columns={"v024": "ir_v024", "v025": "ir_v025"})
    merged = kr.merge(ir_ren, on=IR_KEYS, how="left", indicator=True, suffixes=("", "_ir"))
    n_matched = int((merged["_merge"] == "both").sum())
    match_rate = n_matched / n_kr if n_kr else 0.0
    _log(f"{survey_code}: KR->IR merge: input KR={n_kr} IR={len(ir)} "
         f"-> matched={n_matched} ({match_rate:.4%}), output rows={len(merged)}")
    if match_rate < _MIN_MERGE_RATE:
        raise RuntimeError(
            f"{survey_code}: KR->IR merge rate {match_rate:.4%} < {_MIN_MERGE_RATE:.0%} "
            "(HARD RULE 2 tripwire) — join key half-failing; refusing to proceed"
        )

    # --- Ensure every wanted source var exists as a column (missing -> all-NA). ---
    for var in set(KR_WANTED) | set(IR_WANTED):
        if var not in merged.columns:
            merged[var] = np.nan

    # --- Apply the documented decimal divisors (the ONLY place divisors are applied). ---
    _apply_divisors(merged)

    # --- Design-variable fallbacks (variable_notes.md §4), logged per survey. ---
    psu, psu_fallback = _resolve_psu(merged)
    strata, strata_fallback = _resolve_strata(merged)
    _log(f"{survey_code}: psu source = {psu_fallback}; strata source = {strata_fallback}")

    # --- child_age_days: day-precision age, DHS's own basis for hw70 (variable_notes.md §8b). ---
    calendar_system = _calendar_system(survey_code)
    age_days, age_days_source = _child_age_days(merged, calendar_system)
    age_src_counts = age_days_source.value_counts().to_dict()
    _log(f"{survey_code}: calendar={calendar_system}; age_days source counts = {age_src_counts}")

    # Internal-consistency diagnostic: does the reconstructed age agree with the survey's own
    # hw1? A few records per survey carry date parts that contradict hw1 (in PE6I ~0.7%), and
    # for those DHS's own hw70 does not follow the stored dates. Carried, never corrected here —
    # Phase 2 decides what to do with it, and Phase 1b reports its size per survey.
    age_hw1_gap = age_days / who_lms.DAYS_OF_MONTH - pd.to_numeric(merged["hw1"], errors="coerce")
    n_inconsistent = int((age_hw1_gap.abs() > 1).sum())
    if n_inconsistent:
        _log(f"{survey_code}: {n_inconsistent} rows ({n_inconsistent / n_kr:.3%}) where the "
             "reconstructed age disagrees with hw1 by >1 month (flagged, not altered)")

    # --- Harmonised maternal education from v106 decoded via the survey's OWN value labels ---
    # The pre-registered mother_edu_years (v133) is kept but is DHS-only; the cross-programme
    # covariate is the harmonised level (variable_notes.md §8d, DEVIATIONS D9).
    v106_labels = read_value_labels(ir_path, "v106")
    edu_level2, edu_level3, edu_level4 = education.encode_all(merged.get("v106"), v106_labels)
    _log(f"{survey_code}: mother_edu_level3 non-missing "
         f"{edu_level3.notna().mean():.2%}; level4 {edu_level4.notna().mean():.2%}")

    # --- mother_age_at_birth from CMC dates: (b3 - v011)/12 years (variable_notes.md §8). ---
    b3 = pd.to_numeric(merged.get("b3"), errors="coerce")
    v011 = pd.to_numeric(merged.get("v011"), errors="coerce")
    mother_age_at_birth = (b3 - v011) / 12.0

    # --- measured_lying: hw15 1->lying(True), 2->standing(False), else NA (variable_notes.md §3b).
    hw15 = pd.to_numeric(merged.get("hw15"), errors="coerce")
    measured_lying = pd.Series(pd.NA, index=merged.index, dtype="boolean")
    measured_lying[hw15 == 1] = True
    measured_lying[hw15 == 2] = False

    out = pd.DataFrame(index=merged.index)
    out["survey_code"] = survey_code
    out["program"] = "DHS"
    out["country_iso3"] = country_iso3
    out["survey_year"] = survey_year
    out["cluster"] = merged["v001"]
    out["household"] = merged["v002"]
    out["mother_line"] = merged["v003"]
    out["child_age_months"] = merged["hw1"]
    out["child_age_days"] = age_days
    out["age_days_source"] = age_days_source
    out["age_hw1_gap_months"] = age_hw1_gap
    out["child_sex"] = merged["b4"]
    out["child_height_cm"] = merged["hw3"]
    out["child_weight_kg"] = merged["hw2"]
    out["measured_lying"] = measured_lying
    out["haz_dhs_supplied"] = merged["hw70"]
    out["waz_dhs_supplied"] = merged["hw71"]
    out["whz_dhs_supplied"] = merged["hw72"]
    out["measure_status"] = merged["hw13"]
    out["mother_height_cm"] = merged["v438"]
    out["mother_weight_kg"] = merged["v437"]        # EXCLUDED covariate; carried for sensitivity
    out["mother_age_at_birth"] = mother_age_at_birth
    out["mother_edu_years"] = merged["v133"]          # DHS-only; not a cross-programme covariate
    out["mother_edu_level2"] = edu_level2              # 2-level option evaluated in Phase 2
    out["mother_edu_level3"] = edu_level3              # harmonised primary scale (DEVIATIONS D9)
    out["mother_edu_level4"] = edu_level4              # harmonised sensitivity scale (S10)
    out["wealth_quintile"] = merged["v190"]
    out["wealth_score"] = merged["v191"]
    out["region"] = merged.get("ir_v024", np.nan)   # from IR merge
    out["urban_rural"] = merged.get("ir_v025", np.nan)  # from IR merge
    out["birth_order"] = merged["bord"]
    out["size_at_birth"] = merged["m18"]
    out["birth_weight_kg"] = merged["m19"]
    out["months_breastfed"] = merged["m5"]          # EXCLUDED covariate; carried for sensitivity
    out["water_source"] = merged["v113"]
    out["sanitation_type"] = merged["v116"]
    out["sample_weight"] = merged["v005"]
    out["psu"] = psu
    out["strata"] = strata

    out = out[SCHEMA]

    out.attrs["report"] = _build_report(
        survey_code=survey_code, country_iso3=country_iso3, survey_year=survey_year,
        n_kr=n_kr, n_ir=len(ir), n_matched=n_matched, match_rate=match_rate,
        psu_fallback=psu_fallback, strata_fallback=strata_fallback,
        b19_rate=b19_rate, b19_n=b19_n,
        kr_missing=kr_missing, ir_missing=ir_missing, out=out,
        calendar_system=calendar_system, age_days_sources=age_src_counts,
        n_age_hw1_inconsistent=n_inconsistent,
    )
    return out


def _resolve_psu(merged: pd.DataFrame) -> tuple[pd.Series, str]:
    """psu <- v021, falling back to v001 when v021 is entirely missing (variable_notes.md §4)."""
    v021 = merged.get("v021")
    if v021 is not None and pd.to_numeric(v021, errors="coerce").notna().any():
        return v021, "v021"
    return merged["v001"], "v001 (v021 empty/absent)"


def _resolve_strata(merged: pd.DataFrame) -> tuple[pd.Series, str]:
    """strata <- v023, else group(v024, v025) region×urban/rural (variable_notes.md §4)."""
    v023 = merged.get("v023")
    if v023 is not None and pd.to_numeric(v023, errors="coerce").notna().any():
        return v023, "v023"
    v024, v025 = merged.get("v024"), merged.get("v025")
    if v024 is not None and v025 is not None and \
            pd.to_numeric(v024, errors="coerce").notna().any():
        grp = (v024.astype("string").fillna("NA") + "_" + v025.astype("string").fillna("NA"))
        codes = grp.astype("category").cat.codes.replace(-1, np.nan)
        return codes, "group(v024,v025) [v023 absent]"
    return pd.Series(np.nan, index=merged.index), "UNRESOLVED (v023 and v024/v025 absent)"


def _build_report(*, survey_code: str, country_iso3: str, survey_year: int | None,
                  n_kr: int, n_ir: int, n_matched: int, match_rate: float,
                  psu_fallback: str, strata_fallback: str,
                  b19_rate: float | None, b19_n: int,
                  kr_missing: list[str], ir_missing: list[str],
                  out: pd.DataFrame,
                  calendar_system: str, age_days_sources: dict[str, int],
                  n_age_hw1_inconsistent: int) -> dict[str, Any]:
    """Assemble the per-survey ingest/coverage report attached to df.attrs['report']."""
    n = len(out)
    coverage = {}
    for col in SCHEMA:
        non_missing = int(out[col].notna().sum())
        coverage[col] = {
            "n_non_missing": non_missing,
            "pct_non_missing": round(100 * non_missing / n, 1) if n else 0.0,
        }
    return {
        "survey_code": survey_code,
        "country_iso3": country_iso3,
        "survey_year": survey_year,
        "n_rows": n,
        "n_kr": n_kr,
        "n_ir": n_ir,
        "n_matched": n_matched,
        "merge_rate": round(match_rate, 6),
        "psu_source": psu_fallback,
        "strata_source": strata_fallback,
        "b19_disagreement_rate": (None if b19_rate is None else round(b19_rate, 6)),
        "b19_n_compared": b19_n,
        "calendar_system": calendar_system,
        "age_days_sources": age_days_sources,
        "n_age_hw1_inconsistent": n_age_hw1_inconsistent,
        "kr_missing_vars": kr_missing,
        "ir_missing_vars": ir_missing,
        "coverage": coverage,
    }
