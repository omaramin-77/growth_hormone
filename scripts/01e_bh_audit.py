#!/usr/bin/env python
"""Audits the MICS birth-history files for birth-order usability: file presence, linkage coverage,
key uniqueness, what brthord actually encodes, and the special codes on each variable.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd
import pyreadstat
import yaml

from growthref.birth_history import (
    BandParseError,
    band_containment,
    child_birth_order,
    derive_birth_order,
    parse_bands,
)
from growthref.metadata import read_full_metadata

REPO_ROOT = Path(__file__).resolve().parents[1]
MANIFESTS = REPO_ROOT / "outputs" / "manifests"
MICS_DIR = REPO_ROOT / "data" / "extracted" / "mics"

#: Birth-history variables this audit needs, with the concept each carries. Names are the MICS
#: standard block; every one is checked for presence per survey rather than assumed.
BH_VARS = {
    "HH1": "cluster",
    "HH2": "household",
    "LN": "woman's line number (birth-history owner)",
    "WM3": "woman's line number (alternate)",
    "BH8": "line number of child in the household roster — the link to ch.sav",
    "BHLN": "birth-history line number (tie-break for twins)",
    "BH4C": "date of birth of child (CMC)",
    "BH5": "still alive",
    "BH7": "living with respondent",
    "BH2": "twins",
    "brthord": "birth order",
    "magebrt": "mother's age at birth",
}

#: Child-file variables needed to attempt the link.
CH_VARS = ["HH1", "HH2", "AN3", "UF3", "LN", "CAGE", "CAGE_AN"]

#: The derived rank must fall inside the survey's own ``brthord`` band at least this often for the
#: reconstruction to count as verified. Set at the same 0.999 standard as the DHS z-score
#: reproduction gate, since both are "does our derivation reproduce the programme's own?".
MIN_BAND_CONTAINMENT = 0.999

#: Link coverage below this is *reported*, not treated as a survey failure — see
#: :func:`audit_survey`. MICS ``ch.sav`` covers every under-five child in the household, whereas
#: ``bh.sav`` covers only births to interviewed women aged 15-49, so a child whose mother is
#: absent, deceased or outside that age range has no birth history by construction. That is
#: coverage, not error, and it becomes recorded missingness in ``birth_order``.
LINK_COVERAGE_NOTE = 0.95


def _read(path: Path, wanted: list[str]) -> tuple[pd.DataFrame, list[str]]:
    """Read only the wanted columns a file actually carries; report the rest as absent."""
    meta = read_full_metadata(path)
    available = set(meta.column_names)
    present = [v for v in wanted if v in available]
    absent = [v for v in wanted if v not in available]
    df, _ = pyreadstat.read_sav(str(path), usecols=present)
    return df, absent


def audit_survey(survey: str, extraction: pd.DataFrame) -> tuple[dict, list[dict]]:
    """Audit one survey's birth history. Returns (summary row, variable-label rows)."""
    row: dict = {"survey": survey}
    labels: list[dict] = []

    bh_state = extraction[(extraction.survey == survey) & (extraction.file == "bh.sav")]
    row["bh_extraction_status"] = (bh_state.iloc[0]["status"] if len(bh_state) else "UNKNOWN")

    bh_path = MICS_DIR / survey / "bh.sav"
    ch_path = MICS_DIR / survey / "ch.sav"
    if not bh_path.exists():
        row["status"] = ("BH_ABSENT_FROM_ARCHIVE"
                         if row["bh_extraction_status"] == "ABSENT_FROM_ARCHIVE"
                         else "BH_MISSING_UNEXPECTED")
        row["birth_order_usable"] = False
        row["reason"] = ("the raw archive contains no birth history for this survey"
                         if row["status"] == "BH_ABSENT_FROM_ARCHIVE"
                         else "bh.sav absent from data/extracted but present in the archive — "
                              "extraction bug, not a data limitation")
        return row, labels

    meta = read_full_metadata(bh_path)
    available = set(meta.column_names)
    for var in meta.column_names:
        labels.append({"survey": survey, "variable": var,
                       "label": meta.column_names_to_labels.get(var)})

    row["n_bh_vars"] = len(available)
    for var in BH_VARS:
        row[f"has_{var}"] = var in available
    woman_key = "LN" if "LN" in available else ("WM3" if "WM3" in available else None)
    row["woman_key"] = woman_key or ""

    missing_core = [v for v in ("HH1", "HH2", "BH8", "brthord") if v not in available]
    if missing_core or woman_key is None:
        row["status"] = "MISSING_CORE_VARIABLES"
        row["birth_order_usable"] = False
        row["reason"] = ("birth history lacks " + ", ".join(missing_core + ([] if woman_key
                         else ["a woman line number (LN/WM3)"])))
        return row, labels

    bh, _ = _read(bh_path, list(BH_VARS))
    row["n_bh_rows"] = len(bh)

    # --- linkage key quality -------------------------------------------------
    bh8 = pd.to_numeric(bh["BH8"], errors="coerce")
    row["bh8_labels"] = str(meta.variable_value_labels.get("BH8", {}))
    row["bh8_max"] = float(np.nanmax(bh8)) if bh8.notna().any() else np.nan
    # BH8 is a household roster line number; it is only filled for a child alive and living with
    # the respondent. Zero/blank means "not in this household", not "line 0".
    linkable = bh8.notna() & (bh8 > 0)
    row["n_bh_linkable"] = int(linkable.sum())
    row["pct_bh_linkable"] = round(100 * float(linkable.mean()), 2) if len(bh) else 0.0

    key = ["HH1", "HH2", "BH8"]
    dup_mask = bh.loc[linkable].duplicated(subset=key, keep=False)
    dup = int(dup_mask.sum())
    row["n_ambiguous_link_keys"] = dup
    row["pct_ambiguous_link_keys"] = (round(100 * dup / max(int(linkable.sum()), 1), 3))

    # --- brthord: a BAND, not a rank ----------------------------------------
    bo = pd.to_numeric(bh["brthord"], errors="coerce")
    row["brthord_label"] = meta.column_names_to_labels.get("brthord")
    row["brthord_value_labels"] = str(meta.variable_value_labels.get("brthord", {}))
    row["brthord_min"] = float(np.nanmin(bo)) if bo.notna().any() else np.nan
    row["brthord_max"] = float(np.nanmax(bo)) if bo.notna().any() else np.nan
    row["pct_brthord_missing"] = round(100 * float(bo.isna().mean()), 2)
    try:
        bands = parse_bands(meta.variable_value_labels.get("brthord", {}))
        row["brthord_bands"] = str({k: (lo, "inf" if hi == float("inf") else int(hi))
                                    for k, (lo, hi) in sorted(bands.items())})
    except BandParseError as exc:
        row["status"] = "BRTHORD_BANDS_UNPARSEABLE"
        row["birth_order_usable"] = False
        row["reason"] = str(exc)
        return row, labels

    # --- derive the continuous rank and validate it against those bands ------
    derived = derive_birth_order(bh, woman_key)
    row["n_births_ranked"] = int(derived.notna().sum())
    row["derived_max_rank"] = float(np.nanmax(derived)) if derived.notna().any() else np.nan
    contain, n_cmp = band_containment(bh['brthord'], derived, bands)
    row["band_containment"] = None if np.isnan(contain) else round(contain, 5)
    row["band_containment_n"] = n_cmp

    # --- link to the under-five children in ch.sav ---------------------------
    if not ch_path.exists():
        row["status"] = "CH_MISSING"
        row["birth_order_usable"] = False
        row["reason"] = "ch.sav absent; cannot evaluate linkage"
        return row, labels

    ch, _ = _read(ch_path, CH_VARS)
    child_line = "AN3" if "AN3" in ch.columns else ("UF3" if "UF3" in ch.columns else
                                                    ("LN" if "LN" in ch.columns else None))
    row["ch_child_line_var"] = child_line or ""
    if child_line is None or not {"HH1", "HH2"} <= set(ch.columns):
        row["status"] = "CH_KEYS_MISSING"
        row["birth_order_usable"] = False
        row["reason"] = "ch.sav lacks HH1/HH2 or a child line number; cannot link"
        return row, labels

    row["n_children"] = len(ch)
    # Ambiguous keys are DROPPED, not resolved by keep="first": two birth-history rows claiming
    # the same household line cannot both be that child, and picking one would invent a fact.
    # The affected children simply get no birth order, and the count is reported.
    link_frame, _n_linkable, _n_ambiguous = child_birth_order(bh, derived, child_line)

    merged = ch[["HH1", "HH2", child_line]].merge(link_frame, on=["HH1", "HH2", child_line],
                                                  how="left", indicator=True)
    matched = int((merged["_merge"] == "both").sum())
    row["n_children_linked"] = matched
    row["link_rate"] = round(matched / len(ch), 5) if len(ch) else 0.0
    row["pct_children_with_birth_order"] = round(
        100 * float(merged["birth_order"].notna().mean()), 2) if len(merged) else 0.0

    # --- verdict -------------------------------------------------------------
    # Usability turns on whether the DERIVATION is sound, not on how many children happen to
    # link. Link coverage is a property of the survey design (bh.sav covers only births to
    # interviewed women 15-49, ch.sav covers every under-five in the household), so it is
    # reported as recorded missingness rather than used to fail a survey.
    reasons: list[str] = []
    if n_cmp == 0:
        reasons.append("the derived rank could not be validated (no birth carries both a date "
                       "of birth and a brthord band)")
    elif contain < MIN_BAND_CONTAINMENT:
        reasons.append(f"the derived rank falls inside the survey's own brthord band only "
                       f"{contain:.2%} of the time (required {MIN_BAND_CONTAINMENT:.1%})")

    if not reasons:
        row["status"] = "USABLE"
        row["birth_order_usable"] = True
        row["reason"] = ""
        if row["link_rate"] < LINK_COVERAGE_NOTE:
            row["reason"] = (f"usable; note link coverage {row['link_rate']:.1%} — the unlinked "
                             "children have no interviewed mother and get NA, not an imputed order")
    else:
        row["status"] = "SEMANTICS_UNVERIFIED"
        row["birth_order_usable"] = False
        row["reason"] = "; ".join(reasons)
    return row, labels


def main() -> int:
    cfg = yaml.safe_load((REPO_ROOT / "config.yaml").read_text(encoding="utf-8"))
    surveys = list(cfg["external_test_surveys"])
    status_path = MANIFESTS / "mics_extraction_status.csv"
    if not status_path.exists():
        print(f"!! {status_path} not found — run scripts/00_extract.py first.")
        return 1
    extraction = pd.read_csv(status_path)

    rows: list[dict] = []
    label_rows: list[dict] = []
    for survey in surveys:
        print(f"[bh-audit] {survey}")
        row, labels = audit_survey(survey, extraction)
        rows.append(row)
        label_rows.extend(labels)

    audit = pd.DataFrame(rows)
    MANIFESTS.mkdir(parents=True, exist_ok=True)
    audit.to_csv(MANIFESTS / "mics_birth_history_audit.csv", index=False)
    pd.DataFrame(label_rows).to_csv(MANIFESTS / "mics_bh_variable_labels.csv", index=False)

    print("\n" + "=" * 100)
    print("MICS BIRTH-HISTORY AUDIT — birth_order usability")
    print("=" * 100)
    print(f"\nSurveys audited: {len(audit)}")
    print("\nStatus:")
    for state, grp in audit.groupby("status"):
        print(f"  {state:26s} {len(grp):3d}")
        for _, r in grp.iterrows():
            detail = f" — {r['reason']}" if r.get("reason") else ""
            print(f"      {r['survey']}{detail}")

    usable = audit[audit["birth_order_usable"] == True]  # noqa: E712
    print(f"\nbirth_order USABLE in {len(usable)}/{len(audit)} external-test surveys.")
    if len(usable):
        with pd.option_context("display.width", 220, "display.max_rows", None):
            cols = ["survey", "n_children", "n_children_linked", "link_rate",
                    "pct_children_with_birth_order", "derived_max_rank",
                    "band_containment", "n_ambiguous_link_keys"]
            print("\n" + usable[cols].to_string(index=False))

    print("\nVariable-label evidence for every birth history: "
          f"{MANIFESTS / 'mics_bh_variable_labels.csv'}")
    print(f"Machine-readable audit: {MANIFESTS / 'mics_birth_history_audit.csv'}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
