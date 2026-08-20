#!/usr/bin/env python
"""Records, per MICS survey, the anthropometry facts the ingest and the validation gate depend on:
variable presence, observed measurement ranges, sentinel values, and z-score ranges before and
after sentinel removal.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd
import pyreadstat
import yaml

from growthref.metadata import read_full_metadata

REPO_ROOT = Path(__file__).resolve().parents[1]
MANIFESTS = REPO_ROOT / "outputs" / "manifests"
MICS_DIR = REPO_ROOT / "data" / "extracted" / "mics"

#: Child-file variables the ingest and the gate need. Presence is checked, never assumed.
CH_VARS = [
    "HH1", "HH2", "AN3", "UF3", "AN5", "UF4", "HL4",
    "AN8", "AN11", "AN12",
    "CAGE", "CAGED", "CAGE_AN", "CAGED_AN",
    "CDOB", "CDOI", "AN13D", "AN13M", "AN13Y",
    "HAZ2", "WAZ2", "WHZ2", "HAZ", "WAZ", "WHZ",
    "HAZFLAG", "WAZFLAG", "WHZFLAG", "FLAG",
    "chweight", "PSU", "stratum", "HH6", "HH7",
]

#: Documented MICS sentinels (variable_notes.md sec 5.1-5.2), CHECKED here rather than trusted.
#: Height/weight refusal-and-no-response markers sit just below 1000 / 100; the WHO z-score
#: columns carry ~99.98/99.99 in-band.
HEIGHT_SENTINEL_MIN = 999.0
WEIGHT_SENTINEL_MIN = 99.0
Z_SENTINEL_MIN = 99.0

#: Plausible bounds used ONLY to describe the non-sentinel distribution in this evidence pass.
#: They are not an exclusion rule — Phase 2 owns exclusions (no scientific
#: inclusion/exclusion decisions inside ingestion).
PLAUSIBLE_HEIGHT = (30.0, 150.0)
PLAUSIBLE_WEIGHT = (1.0, 60.0)


def _describe(series: pd.Series, label: str) -> dict:
    s = pd.to_numeric(series, errors="coerce")
    out = {f"{label}_n": int(s.notna().sum())}
    if s.notna().any():
        out[f"{label}_min"] = round(float(s.min()), 3)
        out[f"{label}_max"] = round(float(s.max()), 3)
        out[f"{label}_mean"] = round(float(s.mean()), 4)
        out[f"{label}_sd"] = round(float(s.std()), 4)
    return out


def audit(survey: str) -> tuple[dict, list[dict]]:
    row: dict = {"survey": survey}
    labels: list[dict] = []
    ch_path = MICS_DIR / survey / "ch.sav"
    if not ch_path.exists():
        row["status"] = "CH_MISSING"
        return row, labels

    meta = read_full_metadata(ch_path)
    available = set(meta.column_names)
    for var in ("HL4", "AN12", "HAZFLAG", "WAZFLAG", "WHZFLAG", "FLAG"):
        if var in meta.variable_value_labels:
            labels.append({"survey": survey, "variable": var,
                           "label": meta.column_names_to_labels.get(var),
                           "value_labels": str(meta.variable_value_labels[var])})
    for var in CH_VARS:
        row[f"has_{var}"] = var in available

    present = [v for v in CH_VARS if v in available]
    ch, _ = pyreadstat.read_sav(str(ch_path), usecols=present)
    row["n_rows"] = len(ch)
    row["status"] = "OK"

    # ---- raw measurements and their sentinels -------------------------------
    if "AN11" in ch:
        h = pd.to_numeric(ch["AN11"], errors="coerce")
        row.update(_describe(h, "an11_raw"))
        sent = h >= HEIGHT_SENTINEL_MIN
        row["an11_n_sentinel"] = int(sent.sum())
        row["an11_sentinel_values"] = str(sorted(h[sent].dropna().unique().tolist())[:8])
        clean = h[~sent]
        row.update(_describe(clean, "an11_clean"))
        row["an11_n_outside_plausible"] = int(
            ((clean < PLAUSIBLE_HEIGHT[0]) | (clean > PLAUSIBLE_HEIGHT[1])).sum())
    if "AN8" in ch:
        w = pd.to_numeric(ch["AN8"], errors="coerce")
        row.update(_describe(w, "an8_raw"))
        sent = w >= WEIGHT_SENTINEL_MIN
        row["an8_n_sentinel"] = int(sent.sum())
        row["an8_sentinel_values"] = str(sorted(w[sent].dropna().unique().tolist())[:8])
        clean = w[~sent]
        row.update(_describe(clean, "an8_clean"))
        row["an8_n_outside_plausible"] = int(
            ((clean < PLAUSIBLE_WEIGHT[0]) | (clean > PLAUSIBLE_WEIGHT[1])).sum())

    # ---- WHO (*2) vs NCHS (unsuffixed) z-scores -----------------------------
    for who_var, nchs_var, tag in (("HAZ2", "HAZ", "haz"), ("WAZ2", "WAZ", "waz"),
                                   ("WHZ2", "WHZ", "whz")):
        if who_var in ch:
            z = pd.to_numeric(ch[who_var], errors="coerce")
            row.update(_describe(z, f"{tag}2_raw"))
            sent = z.abs() >= Z_SENTINEL_MIN
            row[f"{tag}2_n_sentinel"] = int(sent.sum())
            row[f"{tag}2_sentinel_values"] = str(
                sorted(z[sent].dropna().unique().tolist())[:6])
            row.update(_describe(z[~sent], f"{tag}2_clean"))
        # The NCHS variant must never be substituted for the WHO one; quantify how different
        # they are so "they are not interchangeable" is evidenced, not asserted.
        if who_var in ch and nchs_var in ch:
            a = pd.to_numeric(ch[who_var], errors="coerce")
            b = pd.to_numeric(ch[nchs_var], errors="coerce")
            ok = (a.abs() < Z_SENTINEL_MIN) & (b.abs() < 9.0)
            if ok.sum() > 10:
                row[f"{tag}_who_minus_nchs_mean"] = round(float((a[ok] - b[ok]).mean()), 4)
                row[f"{tag}_who_nchs_corr"] = round(float(a[ok].corr(b[ok])), 5)
                row[f"{tag}_who_nchs_n"] = int(ok.sum())

    # ---- age at measurement vs age at interview -----------------------------
    for var in ("CAGED_AN", "CAGED", "CAGE_AN", "CAGE"):
        if var in ch:
            row.update(_describe(ch[var], var.lower()))
    if "CAGED_AN" in ch and "CAGED" in ch:
        a = pd.to_numeric(ch["CAGED_AN"], errors="coerce")
        b = pd.to_numeric(ch["CAGED"], errors="coerce")
        d = (a - b).dropna()
        if len(d):
            row["caged_an_minus_caged_mean"] = round(float(d.mean()), 3)
            row["caged_an_minus_caged_max_abs"] = round(float(d.abs().max()), 1)
            row["caged_an_minus_caged_pct_nonzero"] = round(float(100 * (d != 0).mean()), 2)

    # ---- design ------------------------------------------------------------
    for var in ("PSU", "stratum", "chweight"):
        if var in ch:
            s = pd.to_numeric(ch[var], errors="coerce")
            row[f"{var}_n_nonmissing"] = int(s.notna().sum())
            row[f"{var}_n_distinct"] = int(s.nunique(dropna=True))
    return row, labels


def main() -> int:
    cfg = yaml.safe_load((REPO_ROOT / "config.yaml").read_text(encoding="utf-8"))
    rows, label_rows = [], []
    for survey in cfg["external_test_surveys"]:
        print(f"[anthro-evidence] {survey}")
        row, labels = audit(survey)
        rows.append(row)
        label_rows.extend(labels)

    ev = pd.DataFrame(rows)
    MANIFESTS.mkdir(parents=True, exist_ok=True)
    ev.to_csv(MANIFESTS / "mics_anthro_evidence.csv", index=False)
    pd.DataFrame(label_rows).to_csv(MANIFESTS / "mics_anthro_value_labels.csv", index=False)

    print("\n" + "=" * 96)
    print("MICS ANTHROPOMETRY EVIDENCE")
    print("=" * 96)
    n = len(ev)
    print(f"\nSurveys: {n}")

    print("\n1. Variable presence (surveys carrying each):")
    for var in CH_VARS:
        col = f"has_{var}"
        if col in ev:
            k = int(ev[col].sum())
            mark = "" if k == n else "   <-- NOT UNIVERSAL"
            print(f"   {var:12s} {k:2d}/{n}{mark}")

    print("\n2. Sentinels actually observed:")
    for tag, col, vals in (("AN11 height", "an11_n_sentinel", "an11_sentinel_values"),
                           ("AN8 weight", "an8_n_sentinel", "an8_sentinel_values"),
                           ("HAZ2", "haz2_n_sentinel", "haz2_sentinel_values")):
        if col in ev:
            total = int(ev[col].fillna(0).sum())
            seen = sorted({v for s in ev[vals].dropna() for v in eval(s)})  # noqa: S307
            print(f"   {tag:12s} {total:7,d} values in {int((ev[col].fillna(0) > 0).sum())}/{n} "
                  f"surveys; distinct: {seen[:10]}")

    print("\n3. WHO (*2) vs NCHS (unsuffixed) — they are NOT interchangeable:")
    if "haz_who_minus_nchs_mean" in ev:
        d = ev["haz_who_minus_nchs_mean"].dropna()
        r = ev["haz_who_nchs_corr"].dropna()
        print(f"   HAZ2 - HAZ: mean difference {d.min():+.3f} to {d.max():+.3f} z "
              f"(median {d.median():+.3f}); correlation {r.min():.4f} to {r.max():.4f}")
        print("   => using the unsuffixed NCHS variant against DHS would shift every child.")

    print("\n4. Age at measurement vs age at interview:")
    if "caged_an_minus_caged_pct_nonzero" in ev:
        p = ev["caged_an_minus_caged_pct_nonzero"].dropna()
        m = ev["caged_an_minus_caged_max_abs"].dropna()
        print(f"   CAGED_AN differs from CAGED for {p.min():.1f}%-{p.max():.1f}% of children "
              f"(max |difference| up to {m.max():.0f} days)")
    print(f"   CAGED_AN present in {int(ev.get('has_CAGED_AN', pd.Series(dtype=bool)).sum())}/{n}; "
          f"CAGED in {int(ev.get('has_CAGED', pd.Series(dtype=bool)).sum())}/{n}")

    print("\n5. Design variables present:")
    for var in ("PSU", "stratum", "chweight"):
        col = f"has_{var}"
        if col in ev:
            print(f"   {var:10s} {int(ev[col].sum()):2d}/{n}")

    print(f"\nWrote {MANIFESTS / 'mics_anthro_evidence.csv'}")
    print(f"Wrote {MANIFESTS / 'mics_anthro_value_labels.csv'}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
