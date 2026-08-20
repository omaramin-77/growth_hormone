#!/usr/bin/env python
"""Reshapes the Stage 1 and Stage 2 manifests into the per-survey evidence package the study-design
decisions were made from. Makes no decision and produces no aggregate quality score.
"""

from __future__ import annotations

import shutil
from pathlib import Path

import numpy as np
import pandas as pd
import yaml

from growthref.assignment import STALE_YEARS
from growthref.evidence import CASCADE_ORDER, cascade_wide, check_traceability, per_survey_n, usable_pct
from growthref.naming import DHS_COUNTRY

REPO_ROOT = Path(__file__).resolve().parents[1]
MAN = REPO_ROOT / "outputs" / "manifests"
PKG = REPO_ROOT / "outputs" / "decision_package"
CFG = yaml.safe_load((REPO_ROOT / "config.yaml").read_text(encoding="utf-8"))


def log(m: str) -> None:
    print(f"[04-pkg] {m}")


def L(df: str) -> pd.DataFrame:
    return pd.read_csv(MAN / df)


# ===========================================================================
# Load manifests
# ===========================================================================

def load_all() -> dict[str, pd.DataFrame]:
    names = ["dhs_inventory", "mics_inventory", "file_completeness", "dhs_variable_availability",
             "dhs_variable_coverage", "mics_name_mapping", "mics_variable_availability_v2",
             "mics_coverage_v2", "survey_metadata", "nationality_population_status",
             "dhs_calendar_resolution", "temporal_gaps", "multiround", "survey_dedup",
             "sample_size_evidence", "missingness_evidence", "anthropometric_quality",
             "maternal_height_quality", "haz_disadvantage", "mics_zscore_compatibility",
             "survey_structure_anomalies", "zero_haz_resolution", "survey_assignment_prior"]
    return {n: L(f"{n}.csv") for n in names}


# ===========================================================================
# Item #5 — maternal-height feasibility (per DHS survey)
# ===========================================================================

def maternal_height_feasibility(m: dict) -> pd.DataFrame:
    avail = m["dhs_variable_availability"].set_index("survey")
    miss = m["missingness_evidence"]
    v438 = miss[(miss.program == "DHS") & (miss.variable == "v438")].set_index("survey")
    casc = cascade_wide(m["sample_size_evidence"])
    dhs = casc[casc.program == "DHS"].set_index("survey")
    absent = set(m["zero_haz_resolution"].loc[
        m["zero_haz_resolution"].recoverable.str.startswith("no"), "survey"])
    rows = []
    for stem in dhs.index:
        v438_exists = int(avail.loc[stem, "IR:v438"]) if stem in avail.index and "IR:v438" in avail.columns else ""
        if stem in v438.index:
            nt, nn, ns = v438.loc[stem, ["n_total", "n_nonmissing", "n_special_code"]]
            usable_n = int(nn - ns)
            u_pct = usable_pct(nn, ns, nt)
        else:
            usable_n, u_pct = 0, float("nan")
        full_n = int(dhs.loc[stem, "full_complete"])
        valid_haz = int(dhs.loc[stem, "valid_haz"])
        full_pct = round(100 * full_n / valid_haz, 2) if valid_haz else float("nan")
        infeasible = (usable_n == 0) or (stem in absent)
        rows.append({
            "survey": stem, "country_iso3": DHS_COUNTRY.get(stem[:2], ("", "?"))[1],
            "v438_column_exists": v438_exists, "usable_maternal_height_n": usable_n,
            "usable_maternal_height_pct": u_pct, "valid_haz_n": valid_haz,
            "full_complete_n": full_n, "full_complete_pct_of_validhaz": full_pct,
            "full_infeasible_current_data": int(infeasible),
            "note": ("child anthropometry not measured" if stem in absent else
                     ("no usable maternal height" if usable_n == 0 else "")),
            "evidence_refs": "missingness_evidence.csv#v438;sample_size_evidence.csv;"
                             "dhs_variable_availability.csv"})
    df = pd.DataFrame(rows)
    log(f"maternal-height feasibility: {len(df)} DHS; FULL-infeasible flagged: "
        f"{int(df.full_infeasible_current_data.sum())}")
    return df


# ===========================================================================
# Item #4 — MICS reduced-complete == 0 decomposition (per survey)
# ===========================================================================

def mics_reduced_reasons(m: dict) -> pd.DataFrame:
    casc = cascade_wide(m["sample_size_evidence"])
    mics = casc[casc.program == "MICS"].set_index("survey")
    zero = [s for s in mics.index if mics.loc[s, "reduced_complete"] == 0]
    mp = m["mics_name_mapping"]
    exact = {(r.survey, r.concept) for r in mp.itertuples() if r.match_type == "exact"}
    nat = m["nationality_population_status"].set_index("survey")
    rows = []
    for s in zero:
        reasons = []
        no_anthro = mics.loc[s, "valid_haz"] == 0
        if no_anthro:
            reasons.append("no anthropometry")
        for concept, label in [("wealth_quintile", "missing wealth"),
                               ("mother_edu_level", "missing education"),
                               ("urban_rural", "missing urban/rural"),
                               ("region", "missing region"),
                               ("water_source", "missing water"),
                               ("sanitation_type", "missing sanitation")]:
            if (s, concept) not in exact:
                reasons.append(label)
        special = s in nat.index and nat.loc[s, "status"] != "national"
        if special:
            reasons.append("special population / subnational")
        if not reasons:
            reasons.append("other (covariate value-missing despite variable present)")
        rows.append({"survey": s, "country_iso3": nat.loc[s, "country_iso3"] if s in nat.index else "",
                     "valid_haz_n": int(mics.loc[s, "valid_haz"]),
                     "reasons": "; ".join(reasons),
                     "no_anthropometry": int(no_anthro),
                     "missing_urban_rural": int(("urban_rural" not in [c for (sv, c) in exact if sv == s])),
                     "missing_education": int((s, "mother_edu_level") not in exact),
                     "missing_wealth": int((s, "wealth_quintile") not in exact),
                     "special_population": int(special),
                     "evidence_refs": "sample_size_evidence.csv;mics_name_mapping.csv;"
                                      "nationality_population_status.csv"})
    df = pd.DataFrame(rows)
    log(f"MICS reduced-complete==0 decomposed: {len(df)} surveys")
    return df


# ===========================================================================
# SURVEY_DECISION_MASTER — one row per survey (evidence only)
# ===========================================================================

def survey_master(m: dict) -> pd.DataFrame:
    n = per_survey_n(m["sample_size_evidence"]).set_index(["program", "survey"])
    q = m["anthropometric_quality"].set_index(["program", "survey"])
    nat = m["nationality_population_status"].set_index("survey")
    cal = m["dhs_calendar_resolution"].set_index("survey")
    minv = m["mics_inventory"].set_index("filename")
    anomalies = set(m["survey_structure_anomalies"].survey)
    absent = set(m["zero_haz_resolution"].loc[
        m["zero_haz_resolution"].recoverable.str.startswith("no"), "survey"])
    dedup = {}
    for r in m["survey_dedup"].itertuples():
        for s in str(r.surveys).split(";"):
            dedup[s] = r.group_id
    rows = []
    for (prog, sv), r in n.iterrows():
        qr = q.loc[(prog, sv)] if (prog, sv) in q.index else None
        year = ""
        if prog == "DHS":
            year = cal.loc[sv, "gregorian_year"] if sv in cal.index else ""
            status = "national"
            iso = DHS_COUNTRY.get(sv[:2], ("", "?"))[1]
        else:
            year = minv.loc[sv, "year"] if sv in minv.index else ""
            status = nat.loc[sv, "status"] if sv in nat.index else ""
            iso = minv.loc[sv, "country_iso3"] if sv in minv.index else ""
        blocking, rd = [], []
        if sv in absent:
            blocking.append("anthropometry genuinely absent (not measured)")
        if sv in anomalies and sv not in absent:
            rd.append("z-score source in HW file (see survey_structure_anomalies.csv)")
        if sv in dedup:
            rd.append(f"duplicate-recode group {dedup[sv]} (see survey_dedup.csv)")
        if prog == "MICS" and status != "national":
            rd.append("special-population/subnational — not national external validation")
        rows.append({
            "program": prog, "survey": sv, "country_iso3": iso, "year": year,
            "national_status": status, "all_children_n": int(r["all_children"]),
            "usable_haz_n": int(r["usable_haz_n"]), "anthro_acceptable_n": int(r["anthro_acceptable_n"]),
            "reduced_complete_n": int(r["reduced_complete_n"]), "full_complete_n": int(r["full_complete_n"]),
            "haz_sd": (round(qr["haz_sd"], 3) if qr is not None and pd.notna(qr["haz_sd"]) else ""),
            "quality_severity": (qr["severity"] if qr is not None else ""),
            "blocking_issues": "; ".join(blocking), "requires_decision": "; ".join(rd),
            "evidence_refs": "SAMPLE_SIZE_EVIDENCE.csv;ANTHROPOMETRIC_QUALITY.csv;"
                             "NATIONALITY_POPULATION_STATUS.csv;dhs_calendar_resolution.csv"})
    df = pd.DataFrame(rows).sort_values(["program", "country_iso3", "survey"]).reset_index(drop=True)
    log(f"SURVEY_DECISION_MASTER: {len(df)} rows")
    return df


# ===========================================================================
# COUNTRY_DECISION_MASTER — one row per country (evidence only)
# ===========================================================================

def country_master(m: dict, smaster: pd.DataFrame, mh_feas: pd.DataFrame) -> pd.DataFrame:
    temporal = m["temporal_gaps"]
    mh = mh_feas.set_index("survey")
    dedup_surveys = set()
    for r in m["survey_dedup"].itertuples():
        dedup_surveys.update(str(r.surveys).split(";"))
    dhs = smaster[smaster.program == "DHS"]
    mics = smaster[smaster.program == "MICS"]
    isos = sorted(set(smaster.country_iso3) - {"", "?"})
    rows = []
    for iso in isos:
        d = dhs[dhs.country_iso3 == iso]
        mall = mics[mics.country_iso3 == iso]
        mnat = mall[mall.national_status == "national"]
        mspec = mall[mall.national_status != "national"]
        in_prog = ("both" if len(d) and len(mnat) else ("DHS" if len(d) else "MICS"))
        # DHS rounds (stem:year:usableN)
        dhs_list = ";".join(f"{r.survey}:{r.year}:{r.usable_haz_n}" for r in d.itertuples())
        mics_list = ";".join(f"{r.survey}:{r.year}:{r.usable_haz_n}" for r in mnat.itertuples())
        # temporal gaps for this country
        tg = temporal[temporal.country_iso3 == iso]
        gaps = sorted(set(int(g) for g in tg.gap_years.dropna())) if not tg.empty else []
        # maternal-height usable pct across this country's DHS
        mh_pcts = [mh.loc[s, "usable_maternal_height_pct"] for s in d.survey if s in mh.index]
        mh_pcts = [p for p in mh_pcts if pd.notna(p)]
        full_infeasible = [s for s in d.survey if s in mh.index and mh.loc[s, "full_infeasible_current_data"] == 1]
        # independence
        indep = []
        if in_prog == "both":
            indep.append("country in BOTH programs — must be assigned to exactly one (no country in both sets)")
        if iso == "DOM":
            indep.append("DR61/DR6A duplicate-recode group — treat as one survey (survey_dedup.csv)")
        if len(mspec):
            indep.append(f"{len(mspec)} special-population MICS present (excluded from national external test)")
        # blocking / requires-decision
        blocking, rd = [], []
        anthro_absent = [r.survey for r in d.itertuples() if "genuinely absent" in str(r.blocking_issues)]
        if anthro_absent:
            blocking.append(f"DHS anthropometry absent: {','.join(anthro_absent)}")
        if full_infeasible:
            rd.append(f"FULL-model infeasible (maternal height): {','.join(full_infeasible)}")
        if in_prog == "both":
            rd.append("assignment (train vs external) required")
        rows.append({
            "country_iso3": iso, "country": (d.iloc[0].survey[:2] and DHS_COUNTRY.get(
                d.iloc[0].survey[:2], (iso, iso))[0]) if len(d) else iso,
            "in_programs": in_prog,
            "n_dhs_rounds": len(d), "dhs_surveys_year_usableN": dhs_list,
            "n_mics_national_rounds": len(mnat), "mics_national_year_usableN": mics_list,
            "n_mics_special_pop": len(mspec),
            "dhs_max_usable_haz_n": int(d.usable_haz_n.max()) if len(d) else 0,
            "mics_max_usable_haz_n": int(mnat.usable_haz_n.max()) if len(mnat) else 0,
            "dhs_max_reduced_n": int(d.reduced_complete_n.max()) if len(d) else 0,
            "mics_max_reduced_n": int(mnat.reduced_complete_n.max()) if len(mnat) else 0,
            "dhs_full_feasible_any": int(any(
                s in mh.index and mh.loc[s, "full_infeasible_current_data"] == 0 for s in d.survey)),
            "maternal_height_usable_pct_range": (f"{min(mh_pcts):.0f}-{max(mh_pcts):.0f}"
                                                 if mh_pcts else "n/a"),
            "temporal_gaps_years": ";".join(str(g) for g in gaps) if gaps else "",
            "exceeds_stale_rule_any": int(any(g > STALE_YEARS for g in gaps)) if gaps else "",
            "dhs_quality_severity": ";".join(sorted(set(d.quality_severity.dropna().astype(str)))),
            "mics_quality_severity": ";".join(sorted(set(mnat.quality_severity.dropna().astype(str)))),
            "national_status": ("national DHS + national MICS" if in_prog == "both" else in_prog),
            "independence_status": "; ".join(indep) if indep else "single-program; independent",
            "comparability_status": "DHS/MICS z-scores comparable after scaling (mics_zscore_"
                                    "compatibility.csv); de jure/de facto difference noted",
            "blocking_issues": "; ".join(blocking), "requires_decision": "; ".join(rd),
            "evidence_refs": "SURVEY_DECISION_MASTER.csv;TEMPORAL_GAPS.csv;"
                             "maternal_height_feasibility.csv;survey_dedup.csv;"
                             "NATIONALITY_POPULATION_STATUS.csv;DHS_MICS_COMPARABILITY.csv"})
    df = pd.DataFrame(rows).sort_values("country_iso3").reset_index(drop=True)
    log(f"COUNTRY_DECISION_MASTER: {len(df)} countries "
        f"(both={int((df.in_programs=='both').sum())})")
    return df


# ===========================================================================
# COUNTRY_SCENARIOS — enumerate assignment options (NO winner chosen)
# ===========================================================================

def country_scenarios(m: dict, cmaster: pd.DataFrame) -> pd.DataFrame:
    temporal = m["temporal_gaps"]
    rows = []
    for r in cmaster[cmaster.in_programs == "both"].itertuples():
        iso = r.country_iso3
        tg = temporal[temporal.country_iso3 == iso]
        # scenario A: DHS->train, MICS->external (default) per DHS×MICS pair
        for t in tg.itertuples():
            gap = t.gap_years
            rows.append({
                "country_iso3": iso, "scenario": "DHS->train, MICS->external (default)",
                "dhs_survey": t.dhs_survey, "dhs_year": t.dhs_gregorian_year,
                "mics_survey": t.mics_survey, "mics_year": t.mics_year, "gap_years": gap,
                "consequence": (f"temporal gap {gap}y" + (" — EXCEEDS >8y rule (rule would drop DHS, "
                                "keep MICS)" if (pd.notna(gap) and gap > STALE_YEARS) else "")),
                "note": "no winner chosen; evidence for the decision stage"})
        # scenario B: the >8y / maternal-height exception route
        rows.append({
            "country_iso3": iso, "scenario": "exception route (drop DHS, keep MICS)",
            "dhs_survey": r.dhs_surveys_year_usableN, "dhs_year": "", "mics_survey": r.mics_national_year_usableN,
            "mics_year": "", "gap_years": "",
            "consequence": "applies if DHS lacks maternal height OR is >8y older than MICS "
                           "(study protocol §0.5d); country -> external test",
            "note": "no winner chosen"})
    df = pd.DataFrame(rows)
    log(f"COUNTRY_SCENARIOS: {len(df)} rows across {df.country_iso3.nunique() if not df.empty else 0} overlap countries")
    return df


# ===========================================================================
# INDEPENDENCE_AUDIT
# ===========================================================================

def independence_audit(m: dict, cmaster: pd.DataFrame) -> pd.DataFrame:
    rows = []
    for r in cmaster.itertuples():
        issues = []
        if r.in_programs == "both":
            issues.append("same country in both programs — assign to exactly one set")
        if r.n_mics_special_pop and r.n_mics_special_pop > 0:
            issues.append("special-population MICS present (national vs subset overlap)")
        if r.country_iso3 == "DOM":
            issues.append("DR61/DR6A duplicate recode versions (one underlying survey)")
        if issues:
            rows.append({"country_iso3": r.country_iso3, "in_programs": r.in_programs,
                         "independence_issues": "; ".join(issues),
                         "resolution_required": "assign one program per country; keep special "
                                                "populations out of national external test; collapse "
                                                "duplicate recodes",
                         "evidence_refs": "COUNTRY_DECISION_MASTER.csv;survey_dedup.csv;"
                                          "nationality_population_status.csv"})
    df = pd.DataFrame(rows)
    log(f"INDEPENDENCE_AUDIT: {len(df)} countries with independence considerations")
    return df


# ===========================================================================
# Reports
# ===========================================================================

STUDY_CONTEXT = """\
## Study context (embedded, self-contained)

Standard WHO growth charts flag a child as stunted from age and sex alone. This project fits
environment-conditioned growth references on DHS (training) and evaluates them on MICS (external
test), producing a conditional height-for-age z-score (cHAZ): how unusual is a child's stature
relative to the conditional distribution defined by observed characteristics. cHAZ is NOT a
diagnostic tool and establishes no clinical/endocrine/genetic cause.

Two model variants: FULL (includes maternal anthropometry) and REDUCED (drops it so it can score
MICS, where maternal height is present in only ~4/74 surveys). Three references compared: WHO
fixed, pooled population, conditional.

## Approved hard rules
1. DHS is the training/derivation programme; MICS is the independent external-test programme.
2. No country appears in both final sets.
3. One national MICS round per country for primary external testing; most-recent national MICS is
   the default; subnational/special-population MICS is not national external validation.
4. Pakistan provincial MICS and Roma-settlement subsets (MKD/MNE/SRB/XKX) are excluded from
   national external-test assignment.
5. The >8-year temporal rule (study protocol §0.5d): if a country's DHS survey lacks maternal height OR
   is more than 8 years older than its MICS survey, drop the DHS one and keep MICS.
6. No guessing of DHS/MICS variable semantics; no silent dropping; no unapproved imputation; raw
   data never modified.
"""


def write_reports(m: dict, cmaster, smaster, mh_feas, mics_reasons, scenarios, indep) -> None:
    both = int((cmaster.in_programs == "both").sum())
    dhs_only = int((cmaster.in_programs == "DHS").sum())
    mics_only = int((cmaster.in_programs == "MICS").sum())
    absent = m["zero_haz_resolution"]
    absent_surv = ", ".join(absent.loc[absent.recoverable.str.startswith("no"), "survey"])
    recov = ", ".join(absent.loc[absent.recoverable == "yes", "survey"])
    mh_infeas = ", ".join(mh_feas.loc[mh_feas.full_infeasible_current_data == 1, "survey"])

    # DECISION_EVIDENCE_REPORT.md
    rep = f"""# Decision Evidence Report — Phase 0.5 (growthref)

This report and the accompanying CSVs are **evidence only**. No country, survey, round, covariate,
or threshold has been selected here. All selection is deferred to the separate decision stage.
Labels: OBSERVED FACT / COMPUTED STATISTIC / DOCUMENTED RULE / POSSIBLE INTERPRETATION /
DECISION REQUIRED.

{STUDY_CONTEXT}

## Executive summary (what the data actually contains)
- Surveys audited: **44 DHS + 74 MICS = 118** (OBSERVED FACT). Countries: {len(cmaster)} distinct;
  in both programs = {both}, DHS-only = {dhs_only}, MICS-only = {mics_only}.
- DHS with usable HAZ: **41/44** (COMPUTED). The 3 without are **anthropometry genuinely absent**
  (not measured): {absent_surv} — verified in KR + PR + all recodes; NOT an extraction gap.
- DHS z-scores recovered from the HW file (KR lacked hw70): {recov} (also Phase-2 recomputable).
- MICS with usable HAZ: **67/74** (7 carry no anthropometry).
- Maternal height (FULL model): usable value % ~52% median across DHS despite 100% column presence;
  FULL-infeasible on current data: {mh_infeas}.

## DHS inventory / MICS inventory
See `SURVEY_DECISION_MASTER.csv`, `dhs_inventory.csv`, `mics_inventory.csv`, `survey_metadata.csv`.

## Country overlap, multiple rounds, temporal analysis
See `COUNTRY_DECISION_MASTER.csv`, `multiround.csv`, `TEMPORAL_GAPS.csv`, `COUNTRY_SCENARIOS.csv`.
Nepal `NP82` year is Bikram Sambat 2078 -> Gregorian **2022** (documented; high confidence).
Ethiopia `ET8A` is Gregorian 2024 (file's own v007). Kazakhstan `KK42` is 1999 (2-digit v007).

## National / special-population analysis
See `NATIONALITY_POPULATION_STATUS.csv`. 8 MICS folders are special/subnational (4 Pakistan
provincial; 4 Roma/minority subsets) — excluded from national external test by approved rule.

## Variable availability / actual missingness / sample sizes / anthropometric quality
See `mics_name_mapping.csv` (target-list, replaces the keyword filter), `MISSINGNESS_EVIDENCE.csv`,
`SAMPLE_SIZE_EVIDENCE.csv` (full cascade), `ANTHROPOMETRIC_QUALITY.csv`.

## Maternal-height feasibility (FULL model)
See `maternal_height_feasibility.csv` — per DHS: v438 exists, usable N, usable %, FULL-complete N/%.
`SN8S` and `PG71` are FULL-infeasible (no usable maternal height in current data).

## DHS/MICS comparability + MICS z-score conventions
See `mics_zscore_compatibility.csv`. MICS `HAZ2/WAZ2/WHZ2` are WHO-2006 actual z-scores (not ×100);
`HAZ/WAZ/WHZ` are NCHS; DHS `hw70/100 ≈ MICS HAZ2`; MICS z carry 99.9x sentinels.

## Independence concerns
See `INDEPENDENCE_AUDIT.csv`. Same-country-both-programs, special-population overlap, and the
DR61/DR6A duplicate-recode group are recorded.

## Normalising-disadvantage issue (descriptive, non-causal)
See `haz_disadvantage.csv`. corr(HAZ, maternal height) median ~0.23; HAZ rises with wealth and
maternal education. Conditioning on disadvantage makes shortness in disadvantaged settings appear
'expected' — a valid descriptive conditional reference, but not automatically a healthier one. The
choice of which variables to condition on is a DECISION for the next stage.

## What the evidence supports / does not support
- Supports: identifying which surveys carry usable anthropometry, covariates, maternal height; the
  temporal gaps; the comparability scaling; the independence constraints.
- Does NOT support (left to the decision stage): final country/survey/round selection, final FULL/
  REDUCED covariate sets, final quality thresholds, and any exclusion based on judgment.

## Discrepancies from the earlier (first-pass) manifests
- MICS keyword filter replaced by the target-list mapping (`mics_name_mapping.csv`).
- Nepal non-Gregorian year no longer stored as a string in a numeric field (typed + provenance).
- DR61/DR6A no longer merged into one cell; recorded as a duplicate group, not two surveys.
- 3 surveys previously implied anthro-less by empty KR are now explained (genuinely absent) and 2
  (KK42/MA43) recovered from the HW file.

See `OPEN_DECISIONS.md` and `BLOCKING_ISSUES.md` for every deferred / blocking item.
"""
    (PKG / "DECISION_EVIDENCE_REPORT.md").write_text(rep, encoding="utf-8")

    # OPEN_DECISIONS.md
    od = f"""# Open decisions (deferred to the separate decision stage)

Every item here is a DECISION REQUIRED. Evidence pointers included; no option is chosen.

1. **Train/external assignment for the {both} overlap countries** — apply approved rules (DHS->train
   default; >8y-or-no-maternal-height exception -> MICS). Evidence: `COUNTRY_SCENARIOS.csv`,
   `TEMPORAL_GAPS.csv`, `COUNTRY_DECISION_MASTER.csv`.
2. **Config vs deferred model** — `config.yaml` still holds the first-pass auto-assignment
   (`survey_assignment_prior.csv`), kept PROVISIONAL. Decide whether to adopt, revise, or replace.
3. **Rule scope conflict** — the richer §2 rules (one national MICS round/country; Pakistan
   provincial + Roma exclusions) extend study protocol §0.5d. Confirm they govern.
4. **FULL vs REDUCED covariate sets** — `required_covariates` in config is PROVISIONAL. Maternal
   height usable ~52% median; `maternal_height_feasibility.csv` shows per-survey FULL feasibility.
5. **Anthropometry-absent DHS (CO72/ID71/PH82)** — genuinely not measured. Decide exclusion from
   anthropometry analysis (covariate-only use is possible). Evidence: `zero_haz_resolution.csv`.
6. **KK42/MA43 z-score source** — HW `hc70` vs Phase-2 recompute. Evidence:
   `survey_structure_anomalies.csv`.
7. **Which variables to condition on** — the normalising-disadvantage question. Evidence:
   `haz_disadvantage.csv`.
8. **Quality thresholds** — HAZ SD / Myers cutoffs classify severity only; final thresholds are a
   decision. Evidence: `ANTHROPOMETRIC_QUALITY.csv`, `config.yaml quality_thresholds`.
"""
    (PKG / "OPEN_DECISIONS.md").write_text(od, encoding="utf-8")

    # BLOCKING_ISSUES.md
    bi = f"""# Blocking issues

Items that must be resolved (or explicitly accepted) before Phase 1, classified per §8. None has
been resolved by judgment here.

- **REQUIRES DECISION — anthropometry genuinely absent (CO72, ID71, PH82).** These DHS surveys did
  not measure child height/weight; no HAZ derivable. Evidence: `zero_haz_resolution.csv`,
  `survey_structure_anomalies.csv`. Consequence: anthropometry-ineligible on the evidence.
- **REQUIRES DECISION — FULL-model maternal-height feasibility.** Usable maternal height ~52% median;
  `SN8S`, `PG71` have zero usable. Evidence: `maternal_height_feasibility.csv`.
- **REQUIRES DECISION — {both} overlap countries need one-program assignment.** Evidence:
  `COUNTRY_SCENARIOS.csv`, `INDEPENDENCE_AUDIT.csv`.
- **REQUIRES DECISION — DR61/DR6A duplicate recode.** Documentation confirmation pending; treated as
  one survey, not deleted. Evidence: `survey_dedup.csv`.
- **NON-BLOCKING (documented) — Nepal Bikram Sambat conversion** resolved with citation; Ethiopia/
  KK42 resolved from the file. Evidence: `dhs_calendar_resolution.csv`.
- **NON-BLOCKING — MICS survey-design naming** (`PSU` exact-absent in 20/74, `stratum` 11/74):
  verify whether cluster serves as PSU. Evidence: `mics_coverage_v2.csv`.
"""
    (PKG / "BLOCKING_ISSUES.md").write_text(bi, encoding="utf-8")

    # README.md
    rd = """# Decision package

Evidence-only package for the separate decision stage. **No recommendation, no black-box quality
score, no judgment-based exclusion is present here.**

- `DECISION_EVIDENCE_REPORT.md` — human-readable synthesis.
- `COUNTRY_DECISION_MASTER.csv` / `SURVEY_DECISION_MASTER.csv` — the two primary evidence tables.
- Supporting CSVs — every consequential field traces back to these by a stable identifier.
- `OPEN_DECISIONS.md`, `BLOCKING_ISSUES.md` — deferred and blocking items.
"""
    (PKG / "README.md").write_text(rd, encoding="utf-8")
    log("reports written (report, open-decisions, blocking-issues, readme)")


def main() -> int:
    PKG.mkdir(parents=True, exist_ok=True)
    m = load_all()

    mh_feas = maternal_height_feasibility(m)
    mh_feas.to_csv(PKG / "maternal_height_feasibility.csv", index=False)
    mics_reasons = mics_reduced_reasons(m)
    mics_reasons.to_csv(PKG / "mics_reduced_incomplete_reasons.csv", index=False)
    smaster = survey_master(m)
    smaster.to_csv(PKG / "SURVEY_DECISION_MASTER.csv", index=False)
    cmaster = country_master(m, smaster, mh_feas)
    cmaster.to_csv(PKG / "COUNTRY_DECISION_MASTER.csv", index=False)
    scenarios = country_scenarios(m, cmaster)
    scenarios.to_csv(PKG / "COUNTRY_SCENARIOS.csv", index=False)
    indep = independence_audit(m, cmaster)
    indep.to_csv(PKG / "INDEPENDENCE_AUDIT.csv", index=False)

    # copy supporting manifests into the package under the spec's names
    copy_map = {
        "temporal_gaps": "TEMPORAL_GAPS", "sample_size_evidence": "SAMPLE_SIZE_EVIDENCE",
        "missingness_evidence": "MISSINGNESS_EVIDENCE", "anthropometric_quality": "ANTHROPOMETRIC_QUALITY",
        "nationality_population_status": "NATIONALITY_POPULATION_STATUS",
        "mics_zscore_compatibility": "DHS_MICS_COMPARABILITY", "mics_name_mapping": "mics_name_mapping",
        "mics_coverage_v2": "COVARIATE_AVAILABILITY", "haz_disadvantage": "haz_disadvantage",
        "zero_haz_resolution": "zero_haz_resolution", "survey_structure_anomalies": "survey_structure_anomalies",
        "survey_dedup": "survey_dedup", "multiround": "multiround", "dhs_calendar_resolution": "dhs_calendar_resolution",
        "maternal_height_quality": "maternal_height_quality", "survey_assignment_prior": "survey_assignment_prior",
        "dhs_inventory": "dhs_inventory", "mics_inventory": "mics_inventory", "survey_metadata": "survey_metadata",
    }
    for src, dst in copy_map.items():
        shutil.copyfile(MAN / f"{src}.csv", PKG / f"{dst}.csv")

    write_reports(m, cmaster, smaster, mh_feas, mics_reasons, scenarios, indep)

    # ---- §7 traceability assertions
    evidence_files = {p.name for p in PKG.glob("*.csv")}
    problems = []
    problems += check_traceability(cmaster, ["country_iso3", "in_programs", "evidence_refs"], evidence_files)
    problems += check_traceability(smaster, ["program", "survey", "evidence_refs"], evidence_files)
    # no country in both final sets is a DECISION, not asserted here; assert no recommendation column
    for banned in ("recommended", "quality_score", "recommendation", "final_assignment"):
        for df, nm in ((cmaster, "COUNTRY"), (smaster, "SURVEY")):
            hits = [c for c in df.columns if banned in c.lower()]
            if hits:
                problems.append(f"{nm} master contains banned decision/score column(s): {hits}")
    # every survey present exactly once in survey master
    if smaster.duplicated(["program", "survey"]).any():
        problems.append("SURVEY_DECISION_MASTER has duplicate (program, survey) rows")
    if problems:
        for p in problems:
            log(f"  [ASSERT-FAIL] {p}")
        raise SystemExit(f"traceability assertions failed: {len(problems)} problem(s)")
    log(f"traceability assertions passed; package files: {len(evidence_files)} CSV + reports")
    log("=== Stage 3 decision package complete (EVIDENCE ONLY; no decisions made) ===")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
