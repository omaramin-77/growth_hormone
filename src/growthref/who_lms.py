"""WHO 2006 Child Growth Standards z-score engine, ported from the WHO anthro R package. The LMS
tables are read at run time from the vendored source tree rather than re-keyed here.
"""

from __future__ import annotations

from dataclasses import dataclass
from functools import lru_cache
from pathlib import Path

import numpy as np
import pandas as pd

REPO_ROOT = Path(__file__).resolve().parents[2]

#: Vendored WHO ``anthro`` R package (read-only; ``data/raw`` is never written to).
ANTHRO_ROOT = REPO_ROOT / "data" / "raw" / "anthro-master" / "anthro-master"
GROWTHSTANDARDS_DIR = ANTHRO_ROOT / "data-raw" / "growthstandards"

#: ``ANTHRO_DAYS_OF_MONTH`` — anthro-package.R L17.
DAYS_OF_MONTH = 30.4375

#: ``allowed_age_range`` — z-score-length-for-age.R L26, z-score-weight-for-age.R L31.
MAX_AGE_DAYS = 1856

#: Length/height standardisation boundary — z-score-helper.R L96-L124.
LENHEI_SWITCH_DAYS = 731
LENHEI_ADJUSTMENT_CM = 0.7

#: Flag thresholds — z-score.R L101/L104/L107 and the three indicator files' defaults.
FLAG_HAZ = (-6.0, 6.0)
FLAG_WAZ = (-6.0, 5.0)
FLAG_WHZ = (-5.0, 5.0)

#: Validity ranges for weight-for-length / weight-for-height — z-score-weight-for-lenhei.R L131-L136.
WFL_RANGE_CM = (45.0, 110.0)
WFH_RANGE_CM = (65.0, 120.0)


# ---------------------------------------------------------------------------
# LMS tables (read from the vendored WHO source; never re-keyed here)
# ---------------------------------------------------------------------------
@dataclass(frozen=True)
class _AgeTable:
    """(sex, age_in_days) -> L, M, S, laid out as dense arrays for vectorised lookup."""

    l: np.ndarray  # shape (2, max_age+1)
    m: np.ndarray
    s: np.ndarray
    max_age: int


def _read_table(name: str) -> pd.DataFrame:
    path = GROWTHSTANDARDS_DIR / f"{name}.txt"
    if not path.exists():  # fail loudly: a silent fallback would be a fabricated standard
        raise FileNotFoundError(
            f"WHO growth standard table not found: {path}. The vendored WHO anthro source "
            "(data/raw/anthro-master) is required; z-scores are never approximated."
        )
    return pd.read_csv(path, sep="\t")


def _build_age_table(name: str) -> _AgeTable:
    df = _read_table(name)
    max_age = int(df["age"].max())
    shape = (2, max_age + 1)
    l = np.full(shape, np.nan)
    m = np.full(shape, np.nan)
    s = np.full(shape, np.nan)
    sex_idx = df["sex"].to_numpy(dtype=int) - 1
    age_idx = df["age"].to_numpy(dtype=int)
    l[sex_idx, age_idx] = df["l"].to_numpy()
    m[sex_idx, age_idx] = df["m"].to_numpy()
    s[sex_idx, age_idx] = df["s"].to_numpy()
    return _AgeTable(l=l, m=m, s=s, max_age=max_age)


@lru_cache(maxsize=None)
def _lenanthro() -> _AgeTable:
    return _build_age_table("lenanthro")


@lru_cache(maxsize=None)
def _weianthro() -> _AgeTable:
    return _build_age_table("weianthro")


@lru_cache(maxsize=None)
def _wfl_wfh() -> dict[str, dict[int, pd.Series]]:
    """weight-for-length and weight-for-height LMS, keyed 'l'/'h' then by sex.

    Stored as Series indexed by length/height in tenths of a cm (integer) so the
    lower/upper bracket lookup in :func:`_lms_for_lenhei` is an exact integer join,
    matching the R merge on the truncated 0.1 cm grid (z-score-weight-for-lenhei.R L44-L46).
    """
    out: dict[str, dict[int, pd.Series]] = {}
    for key, name, col in (("l", "wflanthro", "length"), ("h", "wfhanthro", "height")):
        df = _read_table(name)
        per_sex: dict[int, pd.Series] = {}
        for sex in (1, 2):
            sub = df[df["sex"] == sex]
            idx = np.rint(sub[col].to_numpy() * 10).astype(int)
            per_sex[sex] = pd.DataFrame(
                {"l": sub["l"].to_numpy(), "m": sub["m"].to_numpy(), "s": sub["s"].to_numpy()},
                index=idx,
            )
        out[key] = per_sex
    return out


# ---------------------------------------------------------------------------
# Primitives (direct transcriptions)
# ---------------------------------------------------------------------------
def round_up(x: np.ndarray | pd.Series) -> np.ndarray:
    """``round_up`` — utils.R L32-L43. floor, then +1 where the remainder is >= 0.5.

    Despite the R comment calling it "banker's rounding" the implementation is half-up.
    NaN propagates (the R version's ``rounded_up[is.na(...)] <- FALSE`` leaves the NA in place).
    """
    arr = np.asarray(x, dtype=float)
    out = np.floor(arr)
    rest = arr - out
    out = np.where(rest >= 0.5, out + 1.0, out)
    return out


def age_months_to_days(age_months: np.ndarray | pd.Series) -> np.ndarray:
    """``age_to_days`` — utils.R L19-L27: ``round_up(age_months * 30.4375)``.

    Only used when a day-precision age is unavailable. DHS computes ``hw70`` from a
    day-precision age (Guide sec 11.4), so prefer a reconstructed exact age in days.
    """
    return round_up(np.asarray(age_months, dtype=float) * DAYS_OF_MONTH)


def compute_zscore(y: np.ndarray, m: np.ndarray, l: np.ndarray, s: np.ndarray) -> np.ndarray:
    """``compute_zscore`` — z-score-helper.R L11-L14: ``((y/m)^l - 1) / (s*l)``."""
    with np.errstate(invalid="ignore", divide="ignore"):
        return ((y / m) ** l - 1.0) / (s * l)


def compute_zscore_adjusted(
    y: np.ndarray, m: np.ndarray, l: np.ndarray, s: np.ndarray
) -> np.ndarray:
    """``compute_zscore_adjusted`` — z-score-helper.R L27-L46.

    Beyond |z| > 3 the z-score is re-expressed in units of the 2-to-3 SD interval width, which
    keeps extreme values finite and comparable. **Not applied to height-for-age** (see module
    docstring, point 1).
    """
    with np.errstate(invalid="ignore", divide="ignore", over="ignore"):
        def calc_sd(sd: float) -> np.ndarray:
            return m * (1.0 + l * s * sd) ** (1.0 / l)

        z = compute_zscore(y, m, l, s)
        sd3pos = calc_sd(3.0)
        sd3neg = calc_sd(-3.0)
        sd23pos = sd3pos - calc_sd(2.0)
        sd23neg = calc_sd(-2.0) - sd3neg

        not_na = ~np.isnan(z)
        gt3 = not_na & (z > 3)
        lt3 = not_na & (z < -3)
        z = np.where(gt3, 3.0 + (y - sd3pos) / sd23pos, z)
        z = np.where(lt3, -3.0 + (y - sd3neg) / sd23neg, z)
    return z


def adjust_lenhei(
    age_days: np.ndarray, measured_lying: np.ndarray, lenhei: np.ndarray
) -> np.ndarray:
    """``adjust_lenhei`` — z-score-helper.R L96-L124.

    Parameters
    ----------
    age_days
        Age in days (rounded half-up inside, as in R).
    measured_lying
        Boolean-like: True = measured lying (recumbent length), False = standing height,
        NaN/None = unknown (no adjustment, exactly as in R where ``measure`` is NA).
    lenhei
        Measured length or height in cm.

    Returns the measurement standardised to the basis the WHO table expects at that age.
    """
    age = round_up(age_days)
    # ``measured_lying`` arrives as pandas' nullable BooleanDtype (pd.NA for "not recorded"), which
    # cannot be cast to a numpy bool array directly. Resolve to two explicit masks so an unknown
    # position is treated as unknown — matching R, where a NA ``measure`` gets no adjustment.
    lying = pd.Series(measured_lying).reset_index(drop=True)
    numeric = pd.to_numeric(lying, errors="coerce")
    is_lying = (numeric == 1).fillna(False).to_numpy(dtype=bool)
    is_standing = (numeric == 0).fillna(False).to_numpy(dtype=bool)
    known = is_lying | is_standing

    out = np.asarray(lenhei, dtype=float).copy()
    add = (~np.isnan(age)) & (age < LENHEI_SWITCH_DAYS) & known & is_standing
    sub = (~np.isnan(age)) & (age >= LENHEI_SWITCH_DAYS) & known & is_lying
    out = np.where(add, out + LENHEI_ADJUSTMENT_CM, out)
    out = np.where(sub, out - LENHEI_ADJUSTMENT_CM, out)
    return out


# ---------------------------------------------------------------------------
# Indicator computation
# ---------------------------------------------------------------------------
def _lookup_age_table(table: _AgeTable, sex: np.ndarray, age_days: np.ndarray):
    """Exact-integer (sex, age_days) lookup; out-of-table ages give NaN L/M/S -> NaN z."""
    n = len(sex)
    l = np.full(n, np.nan)
    m = np.full(n, np.nan)
    s = np.full(n, np.nan)
    ok = (
        np.isin(sex, (1, 2))
        & ~np.isnan(age_days)
        & (age_days >= 0)
        & (age_days <= table.max_age)
    )
    if ok.any():
        si = sex[ok].astype(int) - 1
        ai = age_days[ok].astype(int)
        l[ok] = table.l[si, ai]
        m[ok] = table.m[si, ai]
        s[ok] = table.s[si, ai]
    return l, m, s


def _lms_for_lenhei(sex: np.ndarray, lenhei: np.ndarray, join_col: np.ndarray):
    """Interpolated LMS on the 0.1 cm weight-for-length/height grid.

    Transcribes z-score-weight-for-lenhei.R L44-L46 and L100-L124: truncate to the 0.1 cm grid,
    look up the bracketing rows, and linearly interpolate L, M and S by the fractional position.
    """
    tables = _wfl_wfh()
    n = len(sex)
    l = np.full(n, np.nan)
    m = np.full(n, np.nan)
    s = np.full(n, np.nan)

    scaled = np.asarray(lenhei, dtype=float) * 10.0
    low = np.trunc(scaled)
    diff = (scaled - low) / 1.0  # (lenhei - low_lenhei)/0.1, algebraically identical
    upp = low + 1.0

    for key in ("l", "h"):
        for sx in (1, 2):
            sel = (join_col == key) & (sex == sx) & ~np.isnan(scaled)
            if not sel.any():
                continue
            tab = tables[key][sx]
            lo = low[sel].astype(int)
            up = upp[sel].astype(int)
            lo_l = tab["l"].reindex(lo).to_numpy()
            lo_m = tab["m"].reindex(lo).to_numpy()
            lo_s = tab["s"].reindex(lo).to_numpy()
            up_l = tab["l"].reindex(up).to_numpy()
            up_m = tab["m"].reindex(up).to_numpy()
            up_s = tab["s"].reindex(up).to_numpy()
            d = diff[sel]
            interp = d > 0
            l[sel] = np.where(interp, lo_l + d * (up_l - lo_l), lo_l)
            m[sel] = np.where(interp, lo_m + d * (up_m - lo_m), lo_m)
            s[sel] = np.where(interp, lo_s + d * (up_s - lo_s), lo_s)
    return l, m, s


def _flag(z: np.ndarray, valid: np.ndarray, bounds: tuple[float, float]) -> tuple[np.ndarray, np.ndarray]:
    """``flag_zscore`` — z-score-helper.R L76-L92: invalidate, then flag outside ``bounds``."""
    z = np.where(valid, z, np.nan)
    lo, hi = bounds
    f = np.where(np.isnan(z), np.nan, ((z < lo) | (z > hi)).astype(float))
    return z, f


def zscores(
    *,
    sex: pd.Series | np.ndarray,
    age_days: pd.Series | np.ndarray,
    age_months: pd.Series | np.ndarray,
    height_cm: pd.Series | np.ndarray,
    weight_kg: pd.Series | np.ndarray,
    measured_lying: pd.Series | np.ndarray | None = None,
    oedema: pd.Series | np.ndarray | None = None,
) -> pd.DataFrame:
    """Compute WHO-2006 HAZ / WAZ / WHZ and their flags, as the WHO ``anthro`` package does.

    Parameters
    ----------
    sex
        1 = male, 2 = female (the WHO package's own coding; DHS ``b4`` and MICS ``HL4`` already
        use it). Any other value yields NaN z-scores rather than a guess.
    age_days
        Age in days. Prefer a date-reconstructed exact age (this is the basis DHS uses for
        ``hw70``); :func:`age_months_to_days` is the documented fallback.
    age_months
        Unrounded age in completed months. Used only for the ``< 60`` validity condition
        (``z-score-helper.R`` L172: "we only compute zscores for children age < 60 months").
    height_cm
        Measured length or height in cm, **unadjusted** — the length/height standardisation is
        applied here via :func:`adjust_lenhei`.
    weight_kg
        Weight in kg.
    measured_lying
        True = lying, False = standing, NA = unknown. Drives :func:`adjust_lenhei`.
    oedema
        True where oedema was recorded. WAZ and WHZ are invalidated for oedematous children
        (``z-score-weight-for-age.R`` L32; ``z-score-weight-for-lenhei.R`` L134). DHS/MICS do not
        carry an oedema variable for this sample, so the default is "no oedema" — which is what
        the WHO package does with ``oedema = "n"``.

    Returns
    -------
    DataFrame with columns ``zlen, flen, zwei, fwei, zwfl, fwfl`` and, for provenance,
    ``lenhei_adjusted`` and ``age_days_used``.
    """
    sex_a = pd.to_numeric(pd.Series(sex), errors="coerce").to_numpy(dtype=float)
    age_d = round_up(pd.to_numeric(pd.Series(age_days), errors="coerce").to_numpy(dtype=float))
    age_m = pd.to_numeric(pd.Series(age_months), errors="coerce").to_numpy(dtype=float)
    hgt = pd.to_numeric(pd.Series(height_cm), errors="coerce").to_numpy(dtype=float)
    wgt = pd.to_numeric(pd.Series(weight_kg), errors="coerce").to_numpy(dtype=float)
    n = len(sex_a)

    if measured_lying is None:
        lying = pd.Series([None] * n)
    else:
        lying = pd.Series(measured_lying).reset_index(drop=True)
    oed = (
        np.zeros(n, dtype=bool)
        if oedema is None
        else pd.Series(oedema).fillna(False).to_numpy(dtype=bool)
    )

    # "for all indicators a measure <= 0 should result in zscores being NA" (z-score-helper.R L157)
    hgt = np.where(hgt <= 0, np.nan, hgt)
    wgt = np.where(wgt <= 0, np.nan, wgt)

    clenhei = adjust_lenhei(age_d, lying, hgt)

    age_ok = (~np.isnan(age_d)) & (age_d >= 0) & (age_d <= MAX_AGE_DAYS) & (age_m < 60)

    # --- HAZ: unadjusted z-score (see module docstring point 1) ---
    l, m, s = _lookup_age_table(_lenanthro(), sex_a, age_d)
    zlen = np.round(compute_zscore(clenhei, m, l, s), 2)
    zlen, flen = _flag(zlen, age_ok, FLAG_HAZ)

    # --- WAZ: adjusted z-score, invalidated on oedema ---
    l, m, s = _lookup_age_table(_weianthro(), sex_a, age_d)
    zwei = np.round(compute_zscore_adjusted(wgt, m, l, s), 2)
    zwei, fwei = _flag(zwei, age_ok & ~oed, FLAG_WAZ)

    # --- WHZ: weight-for-length below 731 days, weight-for-height at/above ---
    join_col = np.where(
        (~np.isnan(age_d)) & (age_d < LENHEI_SWITCH_DAYS),
        "l",
        np.where((~np.isnan(age_d)) & (age_d >= LENHEI_SWITCH_DAYS), "h", ""),
    )
    l, m, s = _lms_for_lenhei(sex_a, clenhei, join_col)
    zwfl = np.round(compute_zscore_adjusted(wgt, m, l, s), 2)
    in_range = np.where(
        join_col == "l",
        (clenhei >= WFL_RANGE_CM[0]) & (clenhei <= WFL_RANGE_CM[1]),
        np.where(
            join_col == "h",
            (clenhei >= WFH_RANGE_CM[0]) & (clenhei <= WFH_RANGE_CM[1]),
            False,
        ),
    )
    zwfl, fwfl = _flag(zwfl, age_ok & ~oed & in_range & ~np.isnan(clenhei), FLAG_WHZ)

    return pd.DataFrame(
        {
            "zlen": zlen,
            "flen": flen,
            "zwei": zwei,
            "fwei": fwei,
            "zwfl": zwfl,
            "fwfl": fwfl,
            "lenhei_adjusted": clenhei,
            "age_days_used": age_d,
        }
    )
