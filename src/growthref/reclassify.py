"""Reclassification between two growth references and the normalising-disadvantage decomposition:
who changes side of a cut-point, in which direction, and whether those changes concentrate in
disadvantaged groups. Nothing here identifies disease.
"""

from __future__ import annotations

import numpy as np
import pandas as pd

from growthref.evaluate import weighted_estimate


def classify(z: np.ndarray, cutpoint: float = -2.0) -> np.ndarray:
    """Flagged (below the cut-point) as a boolean, NaN-safe."""
    z = np.asarray(z, dtype=float)
    return np.where(np.isfinite(z), z < cutpoint, np.nan)


def reclassification_table(df: pd.DataFrame, who_col: str, cond_col: str,
                           cutpoint: float = -2.0, weight_col: str = "sample_weight") -> dict:
    """The 2x2 table between two references, weighted, with counts and weighted percentages."""
    ok = df[who_col].notna() & df[cond_col].notna()
    sub = df.loc[ok]
    if sub.empty:
        return {}
    who_flag = sub[who_col] < cutpoint
    cond_flag = sub[cond_col] < cutpoint
    w = sub[weight_col].to_numpy(dtype=float)
    total_w = w.sum()

    def cell(mask: pd.Series) -> dict:
        return {"n": int(mask.sum()),
                "pct_weighted": round(100 * float(w[mask.to_numpy()].sum() / total_w), 4)}

    return {
        "n_compared": int(len(sub)),
        "both_flagged": cell(who_flag & cond_flag),
        "neither_flagged": cell(~who_flag & ~cond_flag),
        # WHO flags the child, the conditional reference does not: the shortness is accounted
        # for by the conditioning set.
        "down_shift": cell(who_flag & ~cond_flag),
        # WHO does not flag the child, the conditional reference does: unremarkable against the
        # international standard, unusual within its own context.
        "up_shift": cell(~who_flag & cond_flag),
        "who_flagged_pct": round(100 * float(w[who_flag.to_numpy()].sum() / total_w), 4),
        "cond_flagged_pct": round(100 * float(w[cond_flag.to_numpy()].sum() / total_w), 4),
        "net_change_pct": round(100 * float(
            (w[cond_flag.to_numpy()].sum() - w[who_flag.to_numpy()].sum()) / total_w), 4),
        "pct_reclassified": round(100 * float(
            w[(who_flag != cond_flag).to_numpy()].sum() / total_w), 4),
    }


def stratified_reclassification(df: pd.DataFrame, who_col: str, cond_col: str, by: str,
                                cutpoint: float = -2.0) -> pd.DataFrame:
    """Reclassification within each level of a stratifier."""
    rows = []
    for level, grp in df.groupby(by, dropna=True):
        table = reclassification_table(grp, who_col, cond_col, cutpoint)
        if table:
            rows.append({"stratifier": by, "level": level,
                         "n": table["n_compared"],
                         "who_flagged_pct": table["who_flagged_pct"],
                         "cond_flagged_pct": table["cond_flagged_pct"],
                         "down_shift_pct": table["down_shift"]["pct_weighted"],
                         "up_shift_pct": table["up_shift"]["pct_weighted"],
                         "net_change_pct": table["net_change_pct"]})
    return pd.DataFrame(rows)


def disadvantage_gradient(df: pd.DataFrame, z_cols: dict[str, str], by: str = "wealth_quintile",
                          cutpoint: float = -2.0) -> pd.DataFrame:
    """Flagged share by socioeconomic position under each reference — the normalisation measure.

    Under the WHO standard, the flagged share falls steeply with wealth: that gradient *is* the
    social patterning of stunting. A conditional reference that conditions on wealth will flatten
    it. The degree of flattening is the quantitative statement of how much socially produced
    disadvantage the reference has absorbed into "expected", and it is reported as a primary
    result rather than as a caveat.
    """
    rows = []
    for level, grp in df.groupby(by, dropna=True):
        w = grp["sample_weight"].to_numpy(dtype=float)
        row = {"stratifier": by, "level": level, "n": len(grp)}
        for label, column in z_cols.items():
            ok = grp[column].notna().to_numpy()
            if ok.sum() == 0:
                row[f"flagged_pct_{label}"] = np.nan
                continue
            flagged = (grp[column] < cutpoint).to_numpy()
            row[f"flagged_pct_{label}"] = round(
                100 * float((w * flagged)[ok].sum() / w[ok].sum()), 4)
        rows.append(row)
    table = pd.DataFrame(rows).sort_values("level")
    # Gradient = flagged share in the most disadvantaged level minus the least, per reference.
    if len(table) >= 2:
        for label in z_cols:
            col = f"flagged_pct_{label}"
            table.attrs[f"gradient_{label}"] = float(table[col].iloc[0] - table[col].iloc[-1])
    return table


def characterise(df: pd.DataFrame, group_mask: pd.Series, variables: list[str]) -> pd.DataFrame:
    """Weighted description of a reclassified group against everyone else."""
    rows = []
    for variable in variables:
        if variable not in df.columns:
            continue
        values = pd.to_numeric(df[variable], errors="coerce")
        for label, mask in (("group", group_mask), ("rest", ~group_mask)):
            ok = values.notna() & mask
            if ok.sum() < 10:
                continue
            est = weighted_estimate(values[ok].to_numpy(),
                                    df.loc[ok, "sample_weight"].to_numpy(dtype=float),
                                    design_available=False)
            rows.append({"variable": variable, "subset": label, "n": est["n"],
                         "mean": round(est["estimate"], 4)})
    return pd.DataFrame(rows)


def enriched_phenotype(df: pd.DataFrame, cond_col: str, whz_col: str = "whz",
                       cutpoint: float = -2.0, whz_min: float = -1.0) -> dict:
    """Short relative to the conditional expectation but **not wasted**.

    A descriptive subgroup: low conditional height-for-age with weight-for-height above
    ``whz_min`` is the pattern least consistent with recent acute undernutrition. It is reported
    because it is the group for whom the conditional reference adds most information — not as
    evidence of any diagnosis.
    """
    ok = df[cond_col].notna() & df[whz_col].notna()
    sub = df.loc[ok]
    if sub.empty:
        return {}
    w = sub["sample_weight"].to_numpy(dtype=float)
    mask = ((sub[cond_col] < cutpoint) & (sub[whz_col] > whz_min)).to_numpy()
    return {"n": int(mask.sum()),
            "pct_weighted": round(100 * float(w[mask].sum() / w.sum()), 4),
            "n_compared": int(len(sub))}
