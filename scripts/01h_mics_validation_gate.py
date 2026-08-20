#!/usr/bin/env python
"""Checks that WHO-2006 z-scores reconstructed from the raw MICS measurements reproduce each
survey's own stored HAZ2/WAZ2/WHZ2. This is a data-integrity gate on the harmonisation: no model
is fitted and nothing is tuned here.
"""

from __future__ import annotations

import argparse
import json
import urllib.error
import urllib.request
from pathlib import Path

import numpy as np
import pandas as pd
import yaml

from growthref import who_lms

REPO_ROOT = Path(__file__).resolve().parents[1]
MANIFESTS = REPO_ROOT / "outputs" / "manifests"
INTERIM = REPO_ROOT / "data" / "interim"
EVIDENCE = REPO_ROOT / "docs" / "_evidence"

#: Same standard as the DHS gate (config Phase-2 validation gate).
MIN_CORR = 0.999
#: A corruption must change at least this share of inputs before its failure is required.
MIN_BITE_PCT = 5.0
#: Tolerances for the indicative published comparison.
TOL_PREVALENCE_PP = 5.0

#: UNICEF public data warehouse (SDMX). Indicator ids resolved from its NUTRITION dataflow.
UNICEF_SDMX = "https://sdmx.data.unicef.org/ws/public/sdmxapi/rest/data/UNICEF,NUTRITION,1.0"
UNICEF_INDICATORS = {
    "NT_ANT_HAZ_NE2": "stunted_pct",
    "NT_ANT_WHZ_NE2": "wasted_pct",
    "NT_ANT_WAZ_NE2": "underweight_pct",
}

INDEX_SPEC = [("haz", "zlen", "haz_dhs_supplied"),
              ("waz", "zwei", "waz_dhs_supplied"),
              ("whz", "zwfl", "whz_dhs_supplied")]


def _log(msg: str = "") -> None:
    print(msg)


# ---------------------------------------------------------------------------
def recompute(df: pd.DataFrame, *, height: pd.Series | None = None,
              weight: pd.Series | None = None, age_days: pd.Series | None = None,
              lying: pd.Series | None = None) -> pd.DataFrame:
    """Recompute the three WHO-2006 z-scores from the ingested raw measurements."""
    return who_lms.zscores(
        sex=df["child_sex"],
        age_days=df["child_age_days"] if age_days is None else age_days,
        age_months=df["child_age_months"],
        height_cm=df["child_height_cm"] if height is None else height,
        weight_kg=df["child_weight_kg"] if weight is None else weight,
        measured_lying=df["measured_lying"] if lying is None else lying,
    )


def agreement(recomputed: pd.Series, stored: pd.Series, label: str,
              bite_pct: float = np.nan) -> dict:
    """Per-child agreement between a recomputed and a stored z-score."""
    both = recomputed.notna() & stored.notna()
    out = {"variant": label, "bite_pct": bite_pct, "n": int(both.sum())}
    if both.sum() < 2:
        out.update({k: np.nan for k in
                    ("corr", "mean_diff", "sd_diff", "max_abs_diff", "pct_within_0.1",
                     "mean_recomputed", "mean_stored", "sd_recomputed", "sd_stored")})
        return out
    a, b = recomputed[both], stored[both]
    diff = a - b
    out.update({
        "corr": float(a.corr(b)),
        "mean_diff": float(diff.mean()),
        "sd_diff": float(diff.std()),
        "max_abs_diff": float(diff.abs().max()),
        "pct_within_0.1": float(100 * (diff.abs() <= 0.1).mean()),
        "mean_recomputed": float(a.mean()), "mean_stored": float(b.mean()),
        "sd_recomputed": float(a.std()), "sd_stored": float(b.std()),
    })
    return out


def analysis_subset(df: pd.DataFrame) -> pd.DataFrame:
    """Children with a measurement, an age and a sex — the rows a z-score can exist for.

    This is *not* a scientific exclusion: it is the domain on which the arithmetic is defined.
    Phase 2 owns the exclusion cascade.
    """
    return df[df["child_height_cm"].notna() & df["child_weight_kg"].notna()
              & df["child_age_days"].notna() & df["child_sex"].isin([1, 2])].copy()


def survey_checks(df: pd.DataFrame) -> tuple[list[dict], list[dict]]:
    """Run checks A-D for one survey. Returns (per-index rows, corruption rows)."""
    d = analysis_subset(df)
    if d.empty:
        return [], []
    base = recompute(d)

    index_rows: list[dict] = []
    for name, zcol, stored_col in INDEX_SPEC:
        row = agreement(pd.Series(base[zcol].to_numpy(), index=d.index), d[stored_col], name)
        row["index"] = name
        index_rows.append(row)

    # --- D. corruptions, per index -----------------------------------------
    n = len(d)
    lying_known = float(100 * d["measured_lying"].notna().mean())
    inverted = d["measured_lying"].map({True: False, False: True})
    raw_h, raw_w = d["child_height_cm_raw"], d["child_weight_kg_raw"]
    sentinel_bite = float(100 * ((raw_h != d["child_height_cm"])
                                 | (raw_w != d["child_weight_kg"])).mean())
    months_age = pd.Series(who_lms.age_months_to_days(d["child_age_months"]), index=d.index)
    months_bite = float(100 * (months_age != d["child_age_days"]).mean())

    corruptions = [
        ("height scaled /10 (as if DHS hw3)", dict(height=d["child_height_cm"] / 10), 100.0),
        ("height scaled x10", dict(height=d["child_height_cm"] * 10), 100.0),
        ("weight scaled /10", dict(weight=d["child_weight_kg"] / 10), 100.0),
        ("sentinels NOT removed", dict(height=raw_h, weight=raw_w), sentinel_bite),
        ("AN12 lying/standing inverted", dict(lying=inverted), lying_known),
        ("age from months, not CAGED", dict(age_days=months_age), months_bite),
    ]
    corruption_rows: list[dict] = []
    for label, kwargs, bite in corruptions:
        got = recompute(d, **kwargs)
        for name, zcol, stored_col in INDEX_SPEC:
            row = agreement(pd.Series(got[zcol].to_numpy(), index=d.index), d[stored_col],
                            label, bite_pct=bite)
            row["index"] = name
            corruption_rows.append(row)

    # Comparing our WHO recomputation against the stored NCHS field: it must agree much WORSE
    # than against the WHO field, which is what demonstrates HAZ2-not-HAZ actually matters.
    if "haz_nchs_stored" in d.columns:
        row = agreement(pd.Series(base["zlen"].to_numpy(), index=d.index),
                        d["haz_nchs_stored"], "compared against NCHS HAZ, not WHO HAZ2",
                        bite_pct=100.0)
        row["index"] = "haz"
        corruption_rows.append(row)

    # --- C. age basis ------------------------------------------------------
    if months_bite > 0:
        pass  # already covered by the corruption above; the informative case is CAGED_AN below
    return index_rows, corruption_rows


# ---------------------------------------------------------------------------
def fetch_unicef(iso3_years: list[tuple[str, int]]) -> pd.DataFrame:
    """Published stunting/wasting/underweight per country-year from UNICEF's warehouse."""
    rows: list[dict] = []
    raw: dict[str, dict] = {}
    countries = sorted({c for c, _ in iso3_years})
    for indicator, metric in UNICEF_INDICATORS.items():
        url = (f"{UNICEF_SDMX}/{'+'.join(countries)}.{indicator}._T._T._T./"
               f"?format=sdmx-json&startPeriod=2015&endPeriod=2026")
        try:
            with urllib.request.urlopen(url, timeout=180) as resp:
                payload = json.load(resp)
        except (urllib.error.URLError, TimeoutError, OSError, json.JSONDecodeError) as exc:
            _log(f"  !! UNICEF fetch failed for {indicator}: {exc}")
            continue
        raw[indicator] = {"url": url, "response": payload}
        try:
            structure = payload["data"]["structure"]
            series_dims = structure["dimensions"]["series"]
            time_values = [v["id"] for v in structure["dimensions"]["observation"][0]["values"]]
            country_dim = next(i for i, dim in enumerate(series_dims)
                               if dim["id"] in ("REF_AREA", "GEO_PICT"))
            country_values = [v["id"] for v in series_dims[country_dim]["values"]]
            for key, series in payload["data"]["dataSets"][0].get("series", {}).items():
                idx = int(key.split(":")[country_dim])
                iso3 = country_values[idx]
                for obs_key, obs in series["observations"].items():
                    # Time ids are usually "2019" but some series are monthly ("2019-01");
                    # take the calendar year either way rather than dropping the whole indicator.
                    period = str(time_values[int(obs_key)])
                    rows.append({"country_iso3": iso3, "year": int(period[:4]),
                                 "metric": metric, "published": float(obs[0])})
        except (KeyError, IndexError, StopIteration, ValueError) as exc:
            _log(f"  !! UNICEF parse failed for {indicator}: {type(exc).__name__}: {exc}")
    EVIDENCE.mkdir(parents=True, exist_ok=True)
    (EVIDENCE / "unicef_published_nutrition.json").write_text(
        json.dumps(raw, indent=1), encoding="utf-8")
    if not rows:
        return pd.DataFrame(columns=["country_iso3", "year", "metric", "published"])
    return pd.DataFrame(rows).drop_duplicates()


def our_prevalence(df: pd.DataFrame) -> dict:
    """Weighted prevalence from the ingested table, using each survey's own child weight."""
    out: dict[str, float] = {}
    for metric, col in (("stunted_pct", "haz_dhs_supplied"), ("wasted_pct", "whz_dhs_supplied"),
                        ("underweight_pct", "waz_dhs_supplied")):
        ok = df[col].notna()
        w = pd.to_numeric(df.loc[ok, "sample_weight"], errors="coerce").fillna(0).to_numpy()
        z = df.loc[ok, col].to_numpy(dtype=float)
        total = w.sum()
        out[metric] = float(100 * (w * (z < -2)).sum() / total) if total else np.nan
    return out


# ---------------------------------------------------------------------------
def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--offline", action="store_true", help="skip the published comparison")
    args = ap.parse_args()

    cfg = yaml.safe_load((REPO_ROOT / "config.yaml").read_text(encoding="utf-8"))
    surveys = list(cfg["external_test_surveys"])
    MANIFESTS.mkdir(parents=True, exist_ok=True)

    _log("=" * 100)
    _log("PHASE 1c — MICS ANTHROPOMETRY REPRODUCTION GATE")
    _log("=" * 100)
    _log(f"Gate: per-child corr >= {MIN_CORR} against the survey's own WHO-2006 z-scores, "
         "each index tested separately.")

    all_index: list[pd.DataFrame] = []
    all_corrupt: list[pd.DataFrame] = []
    prevalence_rows: list[dict] = []
    verdicts: list[dict] = []

    for survey in surveys:
        path = INTERIM / f"{survey}.parquet"
        if not path.exists():
            verdicts.append({"survey": survey, "status": "NOT_INGESTED",
                             "reason": f"{path.name} missing — run scripts/01g_ingest_mics.py"})
            continue
        df = pd.read_parquet(path)
        idx_rows, corrupt_rows = survey_checks(df)
        if not idx_rows:
            verdicts.append({"survey": survey, "status": "NO_MEASURED_CHILDREN",
                             "reason": "no child has height, weight, age and sex together"})
            continue

        idx = pd.DataFrame(idx_rows); idx.insert(0, "survey", survey)
        cor = pd.DataFrame(corrupt_rows); cor.insert(0, "survey", survey)
        all_index.append(idx); all_corrupt.append(cor)

        prev = our_prevalence(df)
        prevalence_rows.append({"survey": survey, "country_iso3": df["country_iso3"].iloc[0],
                                "year": df["survey_year"].iloc[0], **prev})

        by_index = {r["index"]: r for r in idx_rows}
        passed = {name: bool(by_index[name]["corr"] >= MIN_CORR) for name, _, _ in INDEX_SPEC}
        biting = cor[(cor["bite_pct"] >= MIN_BITE_PCT)]
        power_ok = bool((biting["corr"] < MIN_CORR).all()) and len(biting) > 0

        worst = min(by_index.values(), key=lambda r: (r["corr"] if pd.notna(r["corr"]) else -1))
        reason = ""
        if not all(passed.values()):
            failing = [k for k, v in passed.items() if not v]
            reason = (f"{', '.join(failing)} below the gate; worst {worst['index']} "
                      f"corr={worst['corr']:.5f}, {worst['pct_within_0.1']:.1f}% within 0.1 z")
        verdicts.append({
            "survey": survey, "n_compared": by_index["haz"]["n"],
            **{f"corr_{k}": round(by_index[k]["corr"], 6) for k in ("haz", "waz", "whz")},
            **{f"within01_{k}": round(by_index[k]["pct_within_0.1"], 2)
               for k in ("haz", "waz", "whz")},
            "all_indices_pass": all(passed.values()),
            "power_demonstrated": power_ok,
            "status": "PASS" if all(passed.values()) else "BELOW_GATE",
            "reason": reason,
        })
        _log(f"  {survey:32s} HAZ r={by_index['haz']['corr']:.5f}  "
             f"WAZ r={by_index['waz']['corr']:.5f}  WHZ r={by_index['whz']['corr']:.5f}  "
             f"n={by_index['haz']['n']:,}")

    index_df = pd.concat(all_index, ignore_index=True) if all_index else pd.DataFrame()
    corrupt_df = pd.concat(all_corrupt, ignore_index=True) if all_corrupt else pd.DataFrame()
    ver_df = pd.DataFrame(verdicts)
    index_df.to_csv(MANIFESTS / "mics_gate_per_index.csv", index=False)
    corrupt_df.to_csv(MANIFESTS / "mics_gate_corruptions.csv", index=False)
    ver_df.to_csv(MANIFESTS / "mics_gate_verdict.csv", index=False)

    # ---- E. published comparison ------------------------------------------
    prev_df = pd.DataFrame(prevalence_rows)
    if not args.offline and not prev_df.empty:
        _log("\n[E] Published prevalence (UNICEF warehouse) — INDICATIVE, not decisive")
        pub = fetch_unicef([(r.country_iso3, int(r.year)) for r in prev_df.itertuples()])
        if not pub.empty:
            wide = pub.pivot_table(index=["country_iso3", "year"], columns="metric",
                                   values="published").reset_index()
            merged = prev_df.merge(wide, on=["country_iso3", "year"], how="left",
                                   suffixes=("_ours", "_pub"))
            for metric in ("stunted_pct", "wasted_pct", "underweight_pct"):
                if f"{metric}_pub" in merged:
                    merged[f"{metric}_diff"] = merged[f"{metric}_ours"] - merged[f"{metric}_pub"]
            merged.to_csv(MANIFESTS / "mics_gate_published.csv", index=False)
            matched = merged["stunted_pct_pub"].notna().sum() if "stunted_pct_pub" in merged else 0
            _log(f"    matched a published country-year figure for {matched}/{len(merged)} surveys")
            if matched:
                d = merged["stunted_pct_diff"].dropna()
                within = int((d.abs() <= TOL_PREVALENCE_PP).sum())
                _log(f"    stunting: {within}/{len(d)} within {TOL_PREVALENCE_PP} pp; "
                     f"median difference {d.median():+.2f} pp, range {d.min():+.2f} to {d.max():+.2f}")
        else:
            _log("    no published figures retrieved; check E not satisfied (reported, not hidden)")
            prev_df.to_csv(MANIFESTS / "mics_gate_published.csv", index=False)
    else:
        prev_df.to_csv(MANIFESTS / "mics_gate_published.csv", index=False)

    # ---- summary -----------------------------------------------------------
    _log("\n" + "#" * 100)
    _log("# VERDICT")
    _log("#" * 100)
    with pd.option_context("display.max_columns", None, "display.width", 240,
                           "display.max_rows", None):
        cols = ["survey", "n_compared", "corr_haz", "corr_waz", "corr_whz",
                "within01_haz", "within01_waz", "within01_whz", "status"]
        _log(ver_df[[c for c in cols if c in ver_df.columns]].to_string(index=False))

    n_pass = int((ver_df.get("status") == "PASS").sum())
    _log(f"\n{n_pass}/{len(ver_df)} surveys reproduce all three WHO-2006 indices at r >= {MIN_CORR}.")

    failing = ver_df[ver_df.get("status") != "PASS"]
    if len(failing):
        _log("\nSurveys not reaching the gate (reported, never silently excluded):")
        for _, r in failing.iterrows():
            _log(f"  {r['survey']}: {r.get('reason') or r.get('status')}")

    if not corrupt_df.empty:
        _log("\n[D] Power demonstration — agreement under deliberate corruption, all surveys "
             "pooled.")
        _log("    Reported PER INDEX, because a corruption can only bite where the index depends")
        _log("    on it: height affects HAZ and WHZ, weight affects WAZ and WHZ, age affects all")
        _log("    three. HAZ is weight-free, so a weight corruption leaving HAZ intact is correct")
        _log("    behaviour, not a failure of the check.")
        piv = corrupt_df.groupby(["variant", "index"])["corr"].median().unstack()
        _log("\n    median correlation, by index:")
        _log(piv.round(5).to_string())
        bite = corrupt_df.groupby("variant")["bite_pct"].median()
        worst = corrupt_df.groupby("variant")["corr"].min()
        _log("\n    variant                                    bite%    worst corr   verdict")
        vacuous = []
        for variant in worst.sort_values().index:
            b = bite[variant]
            if b < MIN_BITE_PCT:
                note = "inert by construction (changes nothing here)"
            elif worst[variant] < MIN_CORR:
                note = "breaks the gate — check has power"
            else:
                note = "DOES NOT BREAK THE GATE — CHECK IS VACUOUS"
                vacuous.append(variant)
            _log(f"    {variant:<40} {b:7.2f} {worst[variant]:>12.5f}   {note}")
        if vacuous:
            _log(f"\n    !! {len(vacuous)} corruption(s) failed to break the gate; the "
                 "reproduction check cannot be relied on for what they represent.")

    _log(f"\nWrote 4 tables to {MANIFESTS}")
    return 0 if n_pass == len(ver_df) else 1


if __name__ == "__main__":
    raise SystemExit(main())
