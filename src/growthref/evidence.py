"""Pure helpers that turn the audit manifests into per-survey evidence rows and cross-traceability
checks. Reshapes measured evidence only and makes no study-design decision.
"""

from __future__ import annotations

import pandas as pd

CASCADE_ORDER = ["all_children", "age_0_59", "valid_age_sex", "valid_height", "valid_weight",
                 "valid_haz", "anthro_acceptable", "maternal_linkage", "full_complete",
                 "reduced_complete"]


def cascade_wide(cascade: pd.DataFrame) -> pd.DataFrame:
    """Pivot the long cascade to one row per (program, survey) with a column per step."""
    wide = cascade.pivot_table(index=["program", "survey"], columns="step", values="n",
                               aggfunc="first").reset_index()
    for step in CASCADE_ORDER:
        if step not in wide.columns:
            wide[step] = 0
    return wide[["program", "survey"] + CASCADE_ORDER]


def per_survey_n(cascade: pd.DataFrame) -> pd.DataFrame:
    """Per-survey usable/reduced/full Ns (usable = valid HAZ). Descriptive counts only."""
    w = cascade_wide(cascade)
    out = w[["program", "survey", "all_children"]].copy()
    out["usable_haz_n"] = w["valid_haz"]
    out["anthro_acceptable_n"] = w["anthro_acceptable"]
    out["reduced_complete_n"] = w["reduced_complete"]
    out["full_complete_n"] = w["full_complete"]
    return out


def usable_pct(nonmissing: float, special: float, total: float) -> float:
    """Usable value % = (nonmissing - special) / total * 100. Returns NaN when total is 0."""
    if not total:
        return float("nan")
    return round(100 * (nonmissing - special) / total, 2)


def check_traceability(master: pd.DataFrame, required_cols: list[str],
                       evidence_files: dict[str, str]) -> list[str]:
    """Return a list of problems (empty == OK) for the §7 decision-package assertions.

    Verifies: required columns exist; every row carries a non-empty evidence_refs pointer; and
    each referenced evidence file name is one the package actually wrote.
    """
    problems: list[str] = []
    for c in required_cols:
        if c not in master.columns:
            problems.append(f"missing required column: {c}")
    if "evidence_refs" in master.columns:
        blank = master["evidence_refs"].isna() | (master["evidence_refs"].astype(str).str.strip() == "")
        if blank.any():
            problems.append(f"{int(blank.sum())} row(s) with empty evidence_refs")
        known = set(evidence_files)
        for refs in master.get("evidence_refs", pd.Series(dtype=str)).dropna():
            for token in str(refs).split(";"):
                name = token.strip().split("#")[0].strip()
                if name and name not in known:
                    problems.append(f"evidence_refs points to unknown file: {name}")
    return sorted(set(problems))
