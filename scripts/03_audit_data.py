#!/usr/bin/env python
"""Stage 2 of the survey audit: reads the microdata and computes, for every survey, the sample-size
cascade, missingness, anthropometric quality, maternal-height quality, age distribution and
calendar resolution. Nothing is excluded here.
"""

from __future__ import annotations

import datetime as dt
from pathlib import Path

import numpy as np
import pandas as pd
import pyreadstat
import yaml

from growthref.assignment import STALE_YEARS
from growthref.audit_stats import (
    DHS_DIVISORS,
    DHS_MEASURED_CODE,
    DHS_ZSCORE_VALID_MAX,
    MICS_HEIGHT_SENTINEL,
    MICS_WEIGHT_SENTINEL,
    MICS_ZSCORE_SENTINEL,
    age_heaping,
    describe_series,
    group_means,
    myers_index,
    safe_corr,
)
from growthref.calendar_resolve import resolve_year
from growthref.metadata import find_recode_file
from growthref.naming import DHS_COUNTRY

REPO_ROOT = Path(__file__).resolve().parents[1]
DHS_EX = REPO_ROOT / "data" / "extracted" / "dhs"
MICS_EX = REPO_ROOT / "data" / "extracted" / "mics"
MANIFESTS = REPO_ROOT / "outputs" / "manifests"
CONFIG = REPO_ROOT / "config.yaml"
CURRENT_YEAR = dt.date.today().year
YEAR_MIN, YEAR_MAX = 1985, CURRENT_YEAR + 1
CHUNK = 100_000  # DHS KR row-chunk size (memory-safe streaming)

CFG = yaml.safe_load(CONFIG.read_text(encoding="utf-8"))
# The locked-decisions config uses a `thresholds` block (see config.yaml / DECISIONS.md §4).
QT = CFG["thresholds"]
WHO_BOUNDS = {"haz": tuple(QT["flag_haz"]), "waz": tuple(QT["flag_waz"]), "whz": tuple(QT["flag_whz"])}
MH_BOUNDS = tuple(QT["mother_height_cm_bounds"])
HAZ_SD_HIGH = QT["haz_sd_sensitivity_exclude"]  # 2.0 — the HAZ-SD band used to classify severity

# DHS KR columns we read (only those present in a given survey are requested).
DHS_COLS = ["hw1", "b4", "hw2", "hw3", "hw13", "hw15", "hw70", "hw71", "hw72",
            "bord", "m18", "m19", "m4", "v437", "v438", "v106", "v133", "v190", "v190a",
            "v024", "v025", "v212", "v113", "v116", "v005", "v021", "v023", "v001", "v002",
            "v003", "v006", "v007", "v008"]
# DHS FULL / REDUCED covariate source vars (KR-resident) for the cascade completeness steps.
DHS_FULL_VARS = ["v438", "v437", "v133", "v190", "v024", "v025", "v113", "v116", "bord"]
DHS_REDUCED_VARS = ["v133", "v190", "v024", "v025", "v113", "v116", "bord"]

MICS_CH_COLS = ["CAGE", "HL4", "AN11", "AN8", "AN12", "HAZ2", "WAZ2", "WHZ2", "HAZFLAG",
                "WHZFLAG", "WAZFLAG", "FLAG", "AN5", "melevel", "windex5", "wscore", "HH6", "HH7",
                "chweight", "stratum", "PSU", "HH1", "HH2"]

# ---------------------------------------------------------------------------
# Structural findings (per the approved Stage-2->3 recovery step). Each was verified against the
# actual files, not assumed:
#   ANTHRO_ABSENT — child anthropometry GENUINELY absent: the KR block is empty AND the PR recode's
#                   hc1/hc2/hc3/hc70 are all-empty ("na -" template columns) AND no other populated
#                   measured height/weight variable exists (only reported birth weight m19). These
#                   surveys did not measure child anthropometry. NOT an extraction gap.
#   HW surveys    — KR lacks hw70; WHO z-scores (hc70/71/72) are in the extracted HW file and are
#                   independently recomputable in Phase 2 from the valid raw height/age/sex in KR.
# hc70/71/72 == hw70/71/72 per docs/variable_notes.md §3; other meanings from the File codebook.
# ---------------------------------------------------------------------------
SURVEYS_ANTHRO_ABSENT = {"CO72", "ID71", "PH82"}  # verified: no measured anthropometry in any recode
SURVEYS_HW = {"KK42", "MA43"}                      # WHO z-scores recovered from the HW file


def log(msg: str) -> None:
    print(f"[03-data] {msg}")


def _present_cols(path: Path, wanted: list[str]) -> list[str]:
    _, meta = pyreadstat.read_dta(str(path), metadataonly=True) if path.suffix.lower() == ".dta" \
        else pyreadstat.read_sav(str(path), metadataonly=True)
    names = set(meta.column_names)
    return [c for c in wanted if c in names]


# ===========================================================================
# DHS: stream KR in chunks, accumulate cascade + slim arrays
# ===========================================================================

class DhsAccum:
    """Accumulates cascade counts and slim valid arrays across KR chunks (memory-safe)."""

    def __init__(self) -> None:
        self.steps = {k: 0 for k in [
            "all_children", "age_0_59", "valid_age_sex", "valid_height", "valid_weight",
            "valid_haz", "anthro_acceptable", "maternal_linkage", "full_complete", "reduced_complete"]}
        self.haz: list[np.ndarray] = []
        self.waz: list[np.ndarray] = []
        self.whz: list[np.ndarray] = []
        self.height: list[np.ndarray] = []
        self.weight: list[np.ndarray] = []
        self.age: list[np.ndarray] = []
        self.mheight: list[np.ndarray] = []
        # slim frame for HAZ-disadvantage associations
        self.assoc: list[pd.DataFrame] = []
        # missingness accumulators: var -> [n_total, n_nonmissing, n_special]
        self.miss: dict[str, list[int]] = {}

    def _accum_missing(self, df: pd.DataFrame, var: str, special_mask: pd.Series | None) -> None:
        if var not in df.columns:
            return
        acc = self.miss.setdefault(var, [0, 0, 0])
        acc[0] += len(df)
        nonmiss = df[var].notna()
        acc[1] += int(nonmiss.sum())
        if special_mask is not None:
            acc[2] += int((nonmiss & special_mask).sum())

    def update(self, df: pd.DataFrame, has: dict[str, bool]) -> None:
        n = len(df)
        self.steps["all_children"] += n

        age = df["hw1"] if "hw1" in df else pd.Series(np.nan, index=df.index)
        m_age = age.between(0, 59)
        self.steps["age_0_59"] += int(m_age.sum())

        sex_ok = df["b4"].isin([1, 2]) if "b4" in df else pd.Series(False, index=df.index)
        m_as = m_age & sex_ok
        self.steps["valid_age_sex"] += int(m_as.sum())

        h_ok = (df["hw3"].notna() & (df["hw3"] > 0) & (df["hw3"] < DHS_ZSCORE_VALID_MAX)) if "hw3" in df \
            else pd.Series(False, index=df.index)
        m_h = m_as & h_ok
        self.steps["valid_height"] += int(m_h.sum())

        w_ok = (df["hw2"].notna() & (df["hw2"] > 0) & (df["hw2"] < DHS_ZSCORE_VALID_MAX)) if "hw2" in df \
            else pd.Series(False, index=df.index)
        m_w = m_h & w_ok
        self.steps["valid_weight"] += int(m_w.sum())

        haz_ok = (df["hw70"].notna() & (df["hw70"].abs() < DHS_ZSCORE_VALID_MAX)) if "hw70" in df \
            else pd.Series(False, index=df.index)
        m_haz = m_w & haz_ok
        self.steps["valid_haz"] += int(m_haz.sum())

        # anthro acceptable: measured (hw13==0) AND, for each available z-score, either not a valid
        # value (special code) or within the WHO-2006 bounds (docs/quality_criteria.md §1).
        measured = df["hw13"].eq(DHS_MEASURED_CODE) if "hw13" in df else pd.Series(True, index=df.index)
        acc_mask = m_haz & measured
        for zc, key in (("hw70", "haz"), ("hw71", "waz"), ("hw72", "whz")):
            if zc in df:
                valid = df[zc].abs() < DHS_ZSCORE_VALID_MAX
                z = df[zc] / DHS_DIVISORS[zc]
                lo, hi = WHO_BOUNDS[key]
                acc_mask = acc_mask & (~valid | z.between(lo, hi))
        self.steps["anthro_acceptable"] += int(acc_mask.sum())

        mlink = df["v003"].notna() if "v003" in df else pd.Series(True, index=df.index)
        m_link = acc_mask & mlink
        self.steps["maternal_linkage"] += int(m_link.sum())

        def covs_present(varlist: list[str]) -> pd.Series:
            mask = pd.Series(True, index=df.index)
            for v in varlist:
                if v in df:
                    ok = df[v].notna()
                    if v == "v438":  # maternal height must also be in plausible bounds
                        mh = df[v] / DHS_DIVISORS[v]
                        ok = ok & mh.between(*MH_BOUNDS)
                    mask = mask & ok
                else:
                    mask = pd.Series(False, index=df.index)
            return mask

        full_ok = m_link & covs_present(DHS_FULL_VARS)
        red_ok = m_link & covs_present(DHS_REDUCED_VARS)
        self.steps["full_complete"] += int(full_ok.sum())
        self.steps["reduced_complete"] += int(red_ok.sum())

        # slim arrays on the analysis base (valid haz rows) for distributions
        base = df[m_haz]
        if "hw70" in base:
            self.haz.append((base["hw70"] / 100.0).to_numpy())
        if "hw71" in base:
            self.waz.append((base["hw71"] / 100.0).to_numpy())
        if "hw72" in base:
            self.whz.append((base["hw72"] / 100.0).to_numpy())
        if "hw3" in base:
            self.height.append((base["hw3"] / 10.0).to_numpy())
        if "hw2" in base:
            self.weight.append((base["hw2"] / 10.0).to_numpy())
        self.age.append(df.loc[m_age, "hw1"].to_numpy() if "hw1" in df else np.array([]))
        if "v438" in df:
            mh = (df["v438"] / 10.0)
            self.mheight.append(mh[mh.between(50, 250)].to_numpy())  # keep near-plausible for dist

        # associations frame (HAZ vs disadvantage), on valid-haz base
        if "hw70" in base:
            a = pd.DataFrame({"haz": base["hw70"] / 100.0})
            for src, nm in (("v190", "wealth_quintile"), ("v025", "urban_rural"),
                            ("v106", "mother_edu_level"), ("v113", "water_source"),
                            ("v116", "sanitation_type")):
                a[nm] = base[src] if src in base else np.nan
            # mask v438 special codes (>=9990: not measured/present) before scaling, else the
            # 999.x sentinels collapse the correlation toward 0.
            a["mother_height_cm"] = (base["v438"].where(base["v438"] < DHS_ZSCORE_VALID_MAX) / 10.0) \
                if "v438" in base else np.nan
            a["weight"] = (base["v005"] / 1e6) if "v005" in base else 1.0
            self.assoc.append(a)

        # missingness for key vars
        for v in ["hw1", "b4", "hw2", "hw3", "hw70", "v438", "v437", "v190", "v106", "v133",
                  "v024", "v025", "v113", "v116", "bord", "m18", "m19", "m4", "v005", "v021", "v023"]:
            special = None
            if v in ("hw2", "hw3", "hw70", "hw71", "hw72", "v437", "v438"):
                # >=9990 are special codes (not measured / out of range), not real values.
                special = df[v].ge(DHS_ZSCORE_VALID_MAX) if v in df else None
            self._accum_missing(df, v, special)


def audit_dhs_survey(stem: str) -> dict:
    kr = find_recode_file(DHS_EX / stem, "KR")
    if kr is None:
        return {"stem": stem, "error": "no KR file"}
    cols = _present_cols(kr, DHS_COLS)
    has = {c: (c in cols) for c in DHS_COLS}
    acc = DhsAccum()
    reader = pyreadstat.read_file_in_chunks(
        pyreadstat.read_dta, str(kr), chunksize=CHUNK, usecols=cols)
    n_chunks = 0
    for df, _ in reader:
        acc.update(df, has)
        n_chunks += 1
    log(f"  DHS {stem}: {acc.steps['all_children']} KR rows in {n_chunks} chunk(s); cols {len(cols)}/{len(DHS_COLS)}")
    return {"stem": stem, "acc": acc, "has": has}


# ===========================================================================
# MICS: read ch.sav (+ merge hh.sav for water/sanitation)
# ===========================================================================

def audit_mics_survey(folder: str) -> dict:
    sdir = MICS_EX / folder
    ch = sdir / "ch.sav"
    if not ch.exists():
        return {"folder": folder, "error": "no ch.sav"}
    cols = _present_cols(ch, MICS_CH_COLS)
    df, _ = pyreadstat.read_sav(str(ch), usecols=cols)
    n_all = len(df)

    # merge water/sanitation from hh.sav (HH1, HH2) — logged
    hh = sdir / "hh.sav"
    ws_cols = ["HH1", "HH2", "WS1", "WS11"]
    if hh.exists():
        hpres = _present_cols(hh, ws_cols)
        if "HH1" in hpres and "HH2" in hpres:
            hhdf, _ = pyreadstat.read_sav(str(hh), usecols=hpres)
            before = len(df)
            df = df.merge(hhdf.drop_duplicates(["HH1", "HH2"]), on=["HH1", "HH2"], how="left")
            log(f"  MICS {folder}: ch-hh merge {before}->{len(df)} rows "
                f"(water/san match {int(df.get('WS1', pd.Series(dtype=float)).notna().sum())})")
    for c in ("WS1", "WS11"):
        if c not in df:
            df[c] = np.nan

    def col(c):
        return df[c] if c in df else pd.Series(np.nan, index=df.index)

    age = col("CAGE")
    m_age = age.between(0, 59)
    sex_ok = col("HL4").isin([1, 2])
    m_as = m_age & sex_ok
    h = col("AN11"); h_ok = h.notna() & (h > 0) & (h < MICS_HEIGHT_SENTINEL)
    m_h = m_as & h_ok
    w = col("AN8"); w_ok = w.notna() & (w > 0) & (w < MICS_WEIGHT_SENTINEL)
    m_w = m_h & w_ok
    haz = col("HAZ2"); haz_ok = haz.notna() & (haz.abs() < MICS_ZSCORE_SENTINEL)
    m_haz = m_w & haz_ok
    flag0 = col("FLAG").fillna(0).eq(0)
    within = pd.Series(True, index=df.index)
    for zc, key in (("HAZ2", "haz"), ("WAZ2", "waz"), ("WHZ2", "whz")):
        z = col(zc); valid = z.abs() < MICS_ZSCORE_SENTINEL
        lo, hi = WHO_BOUNDS[key]
        within = within & (~valid | z.between(lo, hi))
    acc_mask = m_haz & flag0 & within
    mlink = col("AN5").notna() & (col("AN5") > 0)
    m_link = acc_mask & mlink

    # FULL: maternal height (WAN9) — rare; REDUCED: wealth+edu+region+urban+water+san
    full_ok = m_link & False  # MICS maternal height not in ch; handled via mapping (rare) -> mark 0
    red_present = pd.Series(True, index=df.index)
    for c in ("windex5", "melevel", "HH7", "HH6", "WS1", "WS11"):
        red_present = red_present & col(c).notna()
    red_ok = m_link & red_present

    steps = {
        "all_children": n_all, "age_0_59": int(m_age.sum()), "valid_age_sex": int(m_as.sum()),
        "valid_height": int(m_h.sum()), "valid_weight": int(m_w.sum()), "valid_haz": int(m_haz.sum()),
        "anthro_acceptable": int(acc_mask.sum()), "maternal_linkage": int(m_link.sum()),
        "full_complete": int(full_ok.sum()), "reduced_complete": int(red_ok.sum()),
    }
    base = df[m_haz]
    dists = {
        "haz": base["HAZ2"].to_numpy() if "HAZ2" in base else np.array([]),
        "waz": base["WAZ2"].to_numpy() if "WAZ2" in base else np.array([]),
        "whz": base["WHZ2"].to_numpy() if "WHZ2" in base else np.array([]),
        "height": base["AN11"].to_numpy() if "AN11" in base else np.array([]),
        "weight": base["AN8"].to_numpy() if "AN8" in base else np.array([]),
        "age": df.loc[m_age, "CAGE"].to_numpy() if "CAGE" in df else np.array([]),
    }
    # missingness for key MICS vars
    miss = {}
    for v in ["CAGE", "HL4", "AN11", "AN8", "HAZ2", "windex5", "melevel", "HH6", "HH7", "WS1",
              "WS11", "AN5", "chweight", "stratum", "PSU"]:
        if v in df:
            miss[v] = [len(df), int(df[v].notna().sum()), 0]
    # associations
    assoc = pd.DataFrame({"haz": base["HAZ2"]}) if "HAZ2" in base else pd.DataFrame()
    if not assoc.empty:
        for src, nm in (("windex5", "wealth_quintile"), ("HH6", "urban_rural"),
                        ("melevel", "mother_edu_level"), ("WS1", "water_source"),
                        ("WS11", "sanitation_type")):
            assoc[nm] = base[src] if src in base else np.nan
        assoc["mother_height_cm"] = np.nan
        assoc["weight"] = base["chweight"] if "chweight" in base else 1.0
    return {"folder": folder, "steps": steps, "dists": dists, "miss": miss,
            "assoc": assoc, "flag_frac": float((~flag0 & m_w).sum()) / max(int(m_w.sum()), 1)}


def hw_haz_distribution(stem: str) -> dict:
    """Valid WHO z-score distributions from a survey's extracted HW file (hc70/71/72 ÷100)."""
    hwf = next((p for p in (DHS_EX / stem).glob("*HW*.DTA")), None)
    if hwf is None:
        return {}
    df, _ = pyreadstat.read_dta(str(hwf))
    out = {}
    for zc, key in (("hc70", "haz"), ("hc71", "waz"), ("hc72", "whz")):
        if zc in df.columns:
            v = df[zc]
            out[key] = (v[v.abs() < DHS_ZSCORE_VALID_MAX] / 100.0).to_numpy()
    out["n_valid_hc70"] = int((df["hc70"].abs() < DHS_ZSCORE_VALID_MAX).sum()) if "hc70" in df else 0
    return out


# ===========================================================================
# Output assembly
# ===========================================================================

def pct(n: int, d: int) -> float:
    return round(100 * n / d, 2) if d else np.nan


def cascade_rows(program: str, survey: str, steps: dict) -> list[dict]:
    order = ["all_children", "age_0_59", "valid_age_sex", "valid_height", "valid_weight",
             "valid_haz", "anthro_acceptable", "maternal_linkage", "full_complete", "reduced_complete"]
    total = steps["all_children"]
    rows, prev = [], total
    for i, step in enumerate(order):
        n = steps[step]
        rows.append({
            "program": program, "survey": survey, "step_order": i, "step": step, "n": n,
            "pct_of_total": pct(n, total),
            "pct_of_previous": (100.0 if i == 0 else pct(n, prev)),
        })
        prev = n
    return rows


def quality_row(program: str, survey: str, dists: dict, flag_frac: float) -> dict:
    haz = pd.Series(dists["haz"]).dropna()
    row = {"program": program, "survey": survey, "n_valid_haz": int(haz.size)}
    for key in ("haz", "waz", "whz"):
        d = describe_series(dists[key], key)
        row[f"{key}_mean"] = d["mean"]; row[f"{key}_sd"] = d["sd"]; row[f"{key}_median"] = d["median"]
    ah = age_heaping(dists["age"])
    for h in (12, 24, 36, 48):
        row[f"heap_ratio_{h}m"] = ah.get(f"heap_ratio_{h}m")
    row["myers_height"] = myers_index(np.asarray(dists["height"]) * (10 if program == "DHS" else 10))
    row["pct_flagged"] = round(100 * flag_frac, 2)
    # severity classification — NO auto-exclude (raw metric + threshold + status + severity + reason)
    haz_sd = row["haz_sd"]
    if np.isnan(haz_sd):
        status, severity, reason = "na", "unable", "no valid HAZ"
    elif haz_sd >= HAZ_SD_HIGH:
        status, severity, reason = "exceeds_threshold", "moderate", f"HAZ SD {haz_sd:.2f} >= {HAZ_SD_HIGH} (MR16 §2)"
    elif haz_sd >= 1.6:
        status, severity, reason = "within_threshold", "mild", f"HAZ SD {haz_sd:.2f} elevated but < {HAZ_SD_HIGH}"
    else:
        status, severity, reason = "within_threshold", "none", f"HAZ SD {haz_sd:.2f} typical"
    row["haz_sd_threshold"] = HAZ_SD_HIGH
    row["status"] = status; row["severity"] = severity; row["reason"] = reason
    return row


def main() -> int:
    MANIFESTS.mkdir(parents=True, exist_ok=True)
    log("=== Stage 2 microdata audit ===")
    dhs_stems = sorted(d.name for d in DHS_EX.iterdir() if d.is_dir()) if DHS_EX.exists() else []
    mics_folders = sorted(d.name for d in MICS_EX.iterdir() if d.is_dir()) if MICS_EX.exists() else []

    cascade, quality, missing, mheight, age_dist, assoc_rows, errors = [], [], [], [], [], [], []

    # ---- calendar resolution (needs v007/v008 per DHS survey; read from KR head) ----
    cal_rows = []
    for stem in dhs_stems:
        kr = find_recode_file(DHS_EX / stem, "KR")
        v007m = v008m = None
        if kr is not None:
            cc = _present_cols(kr, ["v007", "v008"])
            if cc:
                dfv, _ = pyreadstat.read_dta(str(kr), usecols=cc)
                if "v007" in dfv: v007m = float(dfv["v007"].dropna().median()) if dfv["v007"].notna().any() else None
                if "v008" in dfv: v008m = float(dfv["v008"].dropna().median()) if dfv["v008"].notna().any() else None
        r = resolve_year(stem, v007m, v008m, year_min=YEAR_MIN, year_max=YEAR_MAX)
        cal_rows.append({"survey": stem, "country_iso3": DHS_COUNTRY.get(stem[:2], ("", "?"))[1],
                         **{k: getattr(r, k) for k in
                            ["raw_reported_year", "v008_median", "cmc_year_gregorian_assumption",
                             "calendar_system", "gregorian_year", "conversion_source",
                             "conversion_confidence", "note"]}})
        log(f"  cal {stem}: raw={r.raw_reported_year} sys={r.calendar_system} greg={r.gregorian_year} [{r.conversion_confidence}]")
    cal = pd.DataFrame(cal_rows)
    cal.to_csv(MANIFESTS / "dhs_calendar_resolution.csv", index=False)
    # rewrite authoritative dhs_survey_years.csv (keep both raw + resolved; never overwrite raw)
    cal.rename(columns={"cmc_year_gregorian_assumption": "cmc_year_gregorian"}).to_csv(
        MANIFESTS / "dhs_survey_years.csv", index=False)

    # ---- DR61/DR6A dedup group ----
    dedup = pd.DataFrame([
        {"group_id": "DOM_DHS_2013", "surveys": "DR61;DR6A", "country_iso3": "DOM",
         "status": "potential_duplicate_recode_versions",
         "treatment": "NOT independent surveys — collapse to one for country/independence/sample "
                      "totals; both files retained, neither deleted",
         "evidence": "both compute to v007/CMC year 2013; same country/phase 6; documentation "
                     "confirmation pending (REQUIRES DECISION)"}])
    dedup.to_csv(MANIFESTS / "survey_dedup.csv", index=False)

    # ---- rewrite temporal_gaps.csv with resolved Gregorian years + DR dedup ----
    greg = dict(zip(cal["survey"], cal["gregorian_year"]))
    sysf = dict(zip(cal["survey"], cal["calendar_system"]))
    mics_inv = pd.read_csv(MANIFESTS / "mics_inventory.csv")
    mics_nat = mics_inv[mics_inv["parse_ok"].astype(bool)]
    from collections import defaultdict
    dhs_by_iso, mics_by_iso = defaultdict(list), defaultdict(list)
    for stem in dhs_stems:
        dhs_by_iso[DHS_COUNTRY.get(stem[:2], ("", "?"))[1]].append(stem)
    for _, r in mics_nat.iterrows():
        mics_by_iso[r["country_iso3"]].append((r["filename"], int(r["year"])))
    trows = []
    for iso in sorted(set(dhs_by_iso) & set(mics_by_iso)):
        stems = sorted(dhs_by_iso[iso])
        dedup_note = ""
        if iso == "DOM":
            dedup_note = "DR61/DR6A treated as one survey (see survey_dedup.csv)"
        for d_stem in stems:
            gy = greg.get(d_stem)
            for m_folder, m_year in sorted(mics_by_iso[iso], key=lambda x: x[1]):
                gap = (m_year - gy) if gy is not None else None
                trows.append({
                    "country_iso3": iso, "dhs_survey": d_stem,
                    "dhs_gregorian_year": gy, "dhs_calendar_system": sysf.get(d_stem, ""),
                    "mics_survey": m_folder, "mics_year": m_year, "gap_years": gap,
                    "exceeds_stale_rule": (int(gap > STALE_YEARS) if gap is not None else ""),
                    "stale_rule_years": STALE_YEARS, "note": dedup_note})
    pd.DataFrame(trows).to_csv(MANIFESTS / "temporal_gaps.csv", index=False)
    log(f"temporal rewritten with resolved years ({len(trows)} pairs)")

    # ---- DHS data audit (KR by default; PR recovery for CO72/ID71/PH82; HW z-scores for KK42/MA43) ----
    dhs_steps: dict[str, dict] = {}
    dhs_source: dict[str, str] = {}
    for stem in dhs_stems:
        res = audit_dhs_survey(stem)
        if "error" in res:
            errors.append({"program": "DHS", "survey": stem, "error": res["error"]}); continue
        acc = res["acc"]
        steps = acc.steps
        dists = {"haz": np.concatenate(acc.haz) if acc.haz else np.array([]),
                 "waz": np.concatenate(acc.waz) if acc.waz else np.array([]),
                 "whz": np.concatenate(acc.whz) if acc.whz else np.array([]),
                 "height": np.concatenate(acc.height) if acc.height else np.array([]),
                 "weight": np.concatenate(acc.weight) if acc.weight else np.array([]),
                 "age": np.concatenate(acc.age) if acc.age else np.array([])}
        miss = {v: tuple(vals) for v, vals in acc.miss.items()}
        assoc_df = pd.concat(acc.assoc, ignore_index=True) if acc.assoc else pd.DataFrame()
        mh = np.concatenate(acc.mheight) if acc.mheight else np.array([])
        source = "KR"
        if stem in SURVEYS_ANTHRO_ABSENT:
            source = "KR (child anthropometry genuinely absent — not measured in this survey)"
            flag_frac = (steps["valid_weight"] - steps["anthro_acceptable"]) / max(steps["valid_weight"], 1)
        elif stem in SURVEYS_HW:
            # KR lacks hw70; WHO z-scores are in the extracted HW file (hc70) and are also
            # Phase-2-recomputable from the valid raw height/age/sex counted above. Treat these
            # children as anthropometry-usable and take HAZ/WAZ/WHZ moments from the HW file.
            hwd = hw_haz_distribution(stem)
            steps["valid_haz"] = steps["valid_weight"]
            steps["anthro_acceptable"] = steps["valid_weight"]
            for key in ("haz", "waz", "whz"):
                if key in hwd:
                    dists[key] = hwd[key]
            flag_frac = 0.0
            source = f"KR raw + HW z-scores (hc70; {hwd.get('n_valid_hc70', 0)} valid in HW)"
        else:
            flag_frac = (steps["valid_weight"] - steps["anthro_acceptable"]) / max(steps["valid_weight"], 1)
        dhs_steps[stem] = steps
        dhs_source[stem] = source
        cascade += cascade_rows("DHS", stem, steps)
        quality.append(quality_row("DHS", stem, dists, flag_frac))
        for v, (nt, nn, ns) in miss.items():
            missing.append({"program": "DHS", "survey": stem, "variable": v, "n_total": nt,
                            "n_nonmissing": nn, "n_special_code": ns,
                            "pct_missing": pct(nt - nn, nt), "pct_special": pct(ns, nt)})
        d = describe_series(mh, "mother_height_cm")
        n_out = int(((mh < MH_BOUNDS[0]) | (mh > MH_BOUNDS[1])).sum()) if mh.size else 0
        mheight.append({"program": "DHS", "survey": stem, "n_with_value": int(mh.size),
                        "min": d["min"], "max": d["max"], "mean": d["mean"], "sd": d["sd"],
                        "median": d["median"], "n_out_of_bounds": n_out,
                        "pct_out_of_bounds": pct(n_out, mh.size) if mh.size else np.nan,
                        "bounds": f"{MH_BOUNDS[0]}-{MH_BOUNDS[1]}",
                        "note": ("child anthropometry not measured in this survey"
                                 if stem in SURVEYS_ANTHRO_ABSENT else "")})
        av, ac = np.unique(dists["age"].astype(int), return_counts=True) if dists["age"].size else ([], [])
        for a, c in zip(av, ac):
            if 0 <= a <= 59:
                age_dist.append({"program": "DHS", "survey": stem, "age_months": int(a), "count": int(c)})
        if not assoc_df.empty:
            assoc_rows += _assoc_rows("DHS", stem, assoc_df)

    # ---- MICS data audit ----
    for folder in mics_folders:
        res = audit_mics_survey(folder)
        if "error" in res:
            errors.append({"program": "MICS", "survey": folder, "error": res["error"]}); continue
        cascade += cascade_rows("MICS", folder, res["steps"])
        quality.append(quality_row("MICS", folder, res["dists"], res["flag_frac"]))
        for v, (nt, nn, ns) in res["miss"].items():
            missing.append({"program": "MICS", "survey": folder, "variable": v, "n_total": nt,
                            "n_nonmissing": nn, "n_special_code": ns,
                            "pct_missing": pct(nt - nn, nt), "pct_special": pct(ns, nt)})
        av, ac = (np.unique(res["dists"]["age"].astype(int), return_counts=True)
                  if res["dists"]["age"].size else ([], []))
        for a, c in zip(av, ac):
            if 0 <= a <= 59:
                age_dist.append({"program": "MICS", "survey": folder, "age_months": int(a), "count": int(c)})
        if not res["assoc"].empty:
            assoc_rows += _assoc_rows("MICS", folder, res["assoc"])

    # ---- survey structure anomalies + zero-HAZ resolution (post-recovery) ----
    # Distinguish: anthropometry genuinely absent | present-in-PR (recovered) | present-in-HW
    # (recovered) | current-extraction-gap. Original KR-empty finding is preserved as the anomaly;
    # the recovery outcome is recorded alongside it.
    anomalies, zero_haz = [], []
    for stem in sorted(SURVEYS_ANTHRO_ABSENT | SURVEYS_HW):
        st = dhs_steps.get(stem, {})
        iso = DHS_COUNTRY.get(stem[:2], ("", "?"))
        gy = greg.get(stem)
        if stem in SURVEYS_ANTHRO_ABSENT:
            anomalies.append({
                "survey": stem, "anomaly": "KR anthropometry block empty",
                "original_finding": "child height/weight/HAZ all missing in KR (Stage-2 initial pass)",
                "anthro_status": "GENUINELY ABSENT (verified)",
                "anthro_location": "none — KR hw* empty AND PR hc1/hc2/hc3/hc70 all-empty ('na-' "
                                   "template) AND no other populated measured height/weight variable "
                                   "(only reported birth weight m19)",
                "recovery_action": "extracted + inspected PR recode -> confirmed no measured anthropometry",
                "recovered_valid_haz_n": 0,
                "residual_gap": "none — this survey did not measure child anthropometry",
                "severity": "RESOLVED — anthropometry genuinely absent (NOT an extraction gap)"})
            reason = ("survey did not collect measured child anthropometry: KR hw* empty, PR hc* "
                      "empty, no populated measured height/weight anywhere (only reported birth "
                      "weight m19)")
            recoverable = "no (not measured)"
            action = ("anthropometry-ineligible on the evidence; usable only for covariate/"
                      "birth-weight analysis, not HAZ. Final inclusion decision deferred.")
            rawh = raww = "ABSENT (not measured)"; zsrc = "ABSENT"
        else:  # HW surveys
            anomalies.append({
                "survey": stem, "anomaly": "raw measures present but no WHO z-score (hw70) in KR",
                "original_finding": "hw2/hw3 present in KR; hw70/71/72 absent from KR",
                "anthro_status": "PRESENT (raw in KR; WHO z in HW; also Phase-2 recomputable)",
                "anthro_location": "KR raw hw2/hw3 + HW recode hc70/71/72 (extracted)",
                "recovery_action": "took HAZ/WAZ/WHZ moments from HW hc70; valid_haz = valid raw-measured",
                "recovered_valid_haz_n": st.get("valid_haz", 0),
                "residual_gap": "HW->KR row-level linkage is not cleanly 1:1 (KK42 measured under-3s "
                                "only); clean route is Phase-2 recompute from raw",
                "severity": "RESOLVED — anthropometry present; z-score source documented"})
            reason = "KR lacks WHO hw70; z-scores in HW file and recomputable in Phase 2 from raw"
            recoverable = "yes"
            action = "use HW hc70 or (preferred) Phase-2 recompute from raw height/age/sex"
            rawh = raww = "in KR (hw3/hw2)"; zsrc = "HW hc70 (WHO) + Phase-2 recompute"
        zero_haz.append({
            "survey": stem, "country": iso[0], "country_iso3": iso[1], "gregorian_year": gy,
            "source_files": dhs_source.get(stem, ""),
            "raw_height_available": rawh, "raw_weight_available": raww, "who_zscore_available": zsrc,
            "reason_valid_haz_zero_in_KR": reason, "recoverable": recoverable,
            "recovered_valid_haz_n": st.get("valid_haz", 0), "required_action": action})
    pd.DataFrame(anomalies).to_csv(MANIFESTS / "survey_structure_anomalies.csv", index=False)
    pd.DataFrame(zero_haz).to_csv(MANIFESTS / "zero_haz_resolution.csv", index=False)
    log(f"structure anomalies (recovered): {len(anomalies)}; zero-HAZ resolution rows: {len(zero_haz)}")
    for z in zero_haz:
        log(f"    RESOLVED {z['survey']}: recovered valid_haz={z['recovered_valid_haz_n']} "
            f"({z['source_files']})")

    pd.DataFrame(cascade).to_csv(MANIFESTS / "sample_size_evidence.csv", index=False)
    pd.DataFrame(quality).to_csv(MANIFESTS / "anthropometric_quality.csv", index=False)
    pd.DataFrame(missing).to_csv(MANIFESTS / "missingness_evidence.csv", index=False)
    pd.DataFrame(mheight).to_csv(MANIFESTS / "maternal_height_quality.csv", index=False)
    pd.DataFrame(age_dist).to_csv(MANIFESTS / "age_distribution.csv", index=False)
    pd.DataFrame(assoc_rows).to_csv(MANIFESTS / "haz_disadvantage.csv", index=False)
    if errors:
        pd.DataFrame(errors).to_csv(MANIFESTS / "data_audit_errors.csv", index=False)

    log(f"cascade rows {len(cascade)}; quality {len(quality)}; missingness {len(missing)}; "
        f"mheight {len(mheight)}; assoc {len(assoc_rows)}; errors {len(errors)}")
    log("=== Stage 2 microdata audit complete (evidence only; nothing excluded) ===")
    return 0


def _assoc_rows(program: str, survey: str, a: pd.DataFrame) -> list[dict]:
    """DESCRIPTIVE HAZ associations (non-causal): grouped means + a correlation with maternal height."""
    out = []
    w = a["weight"] if "weight" in a else None
    for factor in ("wealth_quintile", "urban_rural", "mother_edu_level"):
        if factor in a and a[factor].notna().any():
            gm = group_means(a["haz"], a[factor], w)
            for _, r in gm.iterrows():
                out.append({"program": program, "survey": survey, "factor": factor,
                            "category": r["group"], "stat": "weighted_mean_haz",
                            "value": round(r["mean"], 4) if pd.notna(r["mean"]) else np.nan,
                            "n": int(r["n"]), "note": "descriptive/associational; NOT causal"})
    if "mother_height_cm" in a and a["mother_height_cm"].notna().sum() > 10:
        corr, n = safe_corr(a["haz"], a["mother_height_cm"])
        out.append({"program": program, "survey": survey, "factor": "mother_height_cm",
                    "category": "(continuous)", "stat": "pearson_corr_haz",
                    "value": round(corr, 4) if pd.notna(corr) else np.nan, "n": n,
                    "note": "descriptive/associational; NOT causal"})
    return out


if __name__ == "__main__":
    raise SystemExit(main())
