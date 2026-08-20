#!/usr/bin/env python
"""Draws the table-driven figures from the committed analysis artifacts under outputs/tables/.
Writes 300 dpi PNGs to outputs/figures/.
"""

from __future__ import annotations

from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
import yaml  # noqa: E402

from growthref import references  # noqa: E402


def _seed() -> int:
    """The one seed, read from config.

    Two figures need randomness -- a jitter and a scatter subsample. Both previously carried a
    literal, which contradicts the project rule that changing ``seed`` in config changes the
    whole pipeline. Neither affects a reported number, but a rule with an exception is not a
    rule (DEVIATIONS D23).
    """
    return int(yaml.safe_load((REPO_ROOT / "config.yaml").read_text(encoding="utf-8"))["seed"])

REPO_ROOT = Path(__file__).resolve().parents[1]
PROCESSED = REPO_ROOT / "data" / "processed"
TABLES = REPO_ROOT / "outputs" / "tables"
FIGURES = REPO_ROOT / "outputs" / "figures"
MANIFESTS = REPO_ROOT / "outputs" / "manifests"

DPI = 300
PALETTE = {"WHO": "#B4462E", "POOLED": "#4C72B0", "COND": "#2E7D5B",
           "C_A": "#8C6BB1", "C_AB": "#D08C2E"}
plt.rcParams.update({
    "font.size": 9, "axes.titlesize": 10, "axes.labelsize": 9,
    "axes.spines.top": False, "axes.spines.right": False,
    "figure.constrained_layout.use": True,
})


def _save(fig: plt.Figure, name: str) -> None:
    """Write both a raster and a vector copy.

    Journals want vector artwork for line figures; the PNG stays because it is what every
    preview, README and slide deck already points at. Same figure object, so the two can never
    disagree.
    """
    FIGURES.mkdir(parents=True, exist_ok=True)
    for suffix, kwargs in ((".png", {"dpi": DPI}), (".pdf", {})):
        fig.savefig(FIGURES / f"{name}{suffix}", bbox_inches="tight", **kwargs)
    plt.close(fig)
    print(f"  wrote {name}.png and {name}.pdf")


def _read(name: str) -> pd.DataFrame | None:
    path = TABLES / name
    return pd.read_csv(path) if path.exists() else None


# ---------------------------------------------------------------------------
def fig1_study_flow() -> None:
    """Exclusion cascade as a flow diagram, one column per programme."""
    cascade = _read("exclusion_cascade.csv")
    if cascade is None:
        return
    fig, axes = plt.subplots(1, 2, figsize=(9, 5.5))
    for ax, programme in zip(axes, ("DHS", "MICS")):
        sub = cascade[cascade.programme == programme]
        agg = (sub.groupby(["order", "step"], as_index=False)
               .agg(n_out=("n_out", "sum"), n_dropped=("n_dropped", "sum"))
               .sort_values("order"))
        y = np.arange(len(agg))[::-1]
        ax.barh(y, agg["n_out"], color="#4C72B0", alpha=0.85, height=0.6)
        for yi, (_, r) in zip(y, agg.iterrows()):
            label = f"{int(r['n_out']):,}"
            if r["n_dropped"] > 0:
                label += f"  (−{int(r['n_dropped']):,})"
            ax.text(r["n_out"] * 1.02, yi, label, va="center", fontsize=7)
        ax.set_yticks(y)
        ax.set_yticklabels([f"{int(o)}. {s}" for o, s in zip(agg["order"], agg["step"])],
                           fontsize=7)
        start = int(agg["n_out"].iloc[0])
        final = int(agg["n_out"].iloc[-1])
        ax.set_title(f"{programme}\n{start:,} → {final:,} children ({100 * final / start:.1f}%)")
        ax.set_xlabel("children remaining (n)")
        ax.set_xlim(0, agg["n_out"].max() * 1.35)
    fig.suptitle("Exclusion cascade, by programme", fontsize=11)
    _save(fig, "fig01_study_flow")


def fig2_cohort_composition() -> None:
    """Children per survey and the DHS/MICS split."""
    cascade = _read("exclusion_cascade.csv")
    if cascade is None:
        return
    final = cascade[cascade.order == 11][["programme", "survey", "n_out"]]
    fig, axes = plt.subplots(1, 2, figsize=(10, 6),
                             gridspec_kw={"width_ratios": [1, 1.15]})
    for ax, programme in zip(axes, ("DHS", "MICS")):
        sub = final[final.programme == programme].sort_values("n_out")
        colour = "#4C72B0" if programme == "DHS" else "#2E7D5B"
        ax.barh(np.arange(len(sub)), sub["n_out"], color=colour, height=0.7)
        ax.set_yticks(np.arange(len(sub)))
        ax.set_yticklabels([s.split("_")[0] for s in sub["survey"]], fontsize=6)
        ax.set_xlabel("children after cleaning (n)")
        ax.set_title(f"{programme} — {len(sub)} surveys, {int(sub['n_out'].sum()):,} children")
    fig.suptitle("Analysis cohort by survey", fontsize=11)
    _save(fig, "fig02_cohort_composition")


def fig3_anthropometric_validation() -> None:
    """Reproduction of each programme's own z-scores — the ingest validation gates."""
    dhs = pd.read_csv(MANIFESTS / "dhs_sanity_check_verdict.csv") \
        if (MANIFESTS / "dhs_sanity_check_verdict.csv").exists() else None
    mics = pd.read_csv(MANIFESTS / "mics_gate_verdict.csv") \
        if (MANIFESTS / "mics_gate_verdict.csv").exists() else None
    if dhs is None or mics is None:
        return
    fig, axes = plt.subplots(1, 2, figsize=(9, 4.5))
    axes[0].hist(dhs["corr_all"].dropna(), bins=np.linspace(0.90, 1.0, 41),
                 color="#4C72B0", edgecolor="white")
    axes[0].axvline(0.999, color="#B4462E", ls="--", lw=1.2, label="pre-registered gate 0.999")
    axes[0].set_title(f"DHS: recomputed vs supplied HAZ\n{int((dhs['corr_all'] >= 0.999).sum())}"
                      f"/{len(dhs)} at r ≥ 0.999")
    axes[0].set_xlabel("Pearson r (per survey)")
    axes[0].set_ylabel("surveys")
    axes[0].legend(fontsize=7)

    for idx, key in enumerate(("corr_haz", "corr_waz", "corr_whz")):
        axes[1].scatter(mics[key], np.full(len(mics), idx)
                        + np.random.default_rng(_seed() + idx).normal(0, 0.06, len(mics)),
                        s=14, alpha=0.75,
                        color=["#2E7D5B", "#4C72B0", "#D08C2E"][idx])
    axes[1].axvline(0.999, color="#B4462E", ls="--", lw=1.2)
    axes[1].set_yticks([0, 1, 2]); axes[1].set_yticklabels(["HAZ", "WAZ", "WHZ"])
    axes[1].set_xlim(0.96, 1.001)
    axes[1].set_xlabel("Pearson r vs the survey's own WHO-2006 z-score")
    axes[1].set_title(f"MICS: each index separately\n"
                      f"{int((mics['status'] == 'PASS').sum())}/{len(mics)} pass all three")
    fig.suptitle("Anthropometric reconstruction validated against each programme",
                 fontsize=11)
    _save(fig, "fig03_anthropometric_validation")


def fig4_reference_curves() -> None:
    """Median height-for-age by sex under each reference, plus the conditional spread."""
    train = pd.read_parquet(PROCESSED / "pooled_train.parquet")
    cfg = yaml.safe_load((REPO_ROOT / "config.yaml").read_text(encoding="utf-8"))
    specs = cfg["analysis_specifications"]
    grid_age = np.arange(0, 60, 1.0)
    fig, axes = plt.subplots(1, 2, figsize=(9.5, 4.4), sharey=True)

    who = references.WHOReference()
    cond_cov = [c for c in specs["COND"] if c in train.columns]
    fit_rows = train.dropna(subset=cond_cov)
    cond = references.QuantileGBM(cond_cov, seed=int(cfg["seed"]),
                                  **{k: v for k, v in (
                                      ("n_estimators", cfg["model_config"]["n_estimators"]),
                                      ("num_leaves", cfg["model_config"]["num_leaves"]),
                                      ("learning_rate", cfg["model_config"]["learning_rate"]),
                                      ("min_child_samples",
                                       cfg["model_config"]["min_child_samples"]))}).fit(fit_rows)
    pooled = references.QuantileGBM(["child_age_months", "child_sex"],
                                    seed=int(cfg["seed"])).fit(train)

    for ax, sex, label in zip(axes, (1, 2), ("Boys", "Girls")):
        base = pd.DataFrame({
            "child_age_months": grid_age, "child_sex": sex,
            "child_age_days": grid_age * 30.4375,
            "wealth_quintile": 3, "urban_rural": fit_rows["urban_rural"].mode().iloc[0],
            "mother_edu_level2": 0,
        })
        ax.plot(grid_age, who.predict_quantiles(base, np.array([0.5]))[:, 0],
                color=PALETTE["WHO"], lw=2, label="WHO 2006 standard")
        ax.plot(grid_age, pooled.predict_quantiles(base, np.array([0.5]))[:, 0],
                color=PALETTE["POOLED"], lw=2, ls="--", label="Pooled DHS population")
        for edu, style in ((0, ":"), (1, "-.")):
            b = base.copy(); b["mother_edu_level2"] = edu
            ax.plot(grid_age, cond.predict_quantiles(b, np.array([0.5]))[:, 0],
                    color=PALETTE["COND"], lw=1.6, ls=style,
                    label=f"Conditional, mother {'≤primary' if edu == 0 else 'secondary+'}")
        ax.set_title(label)
        ax.set_xlabel("age (completed months)")
    axes[0].set_ylabel("median height (cm)")
    axes[0].legend(fontsize=7, loc="lower right")
    fig.suptitle("Median height-for-age under each reference "
                 "(wealth quintile 3, modal residence)", fontsize=11)
    _save(fig, "fig04_reference_curves")


def fig5_score_distributions() -> None:
    """WHO HAZ against the conditional score, both cohorts."""
    for tag, name in (("train", "DHS (leave-one-country-out)"),
                      ("external", "MICS (external test)")):
        path = PROCESSED / f"chaz_{tag}.parquet"
        if not path.exists():
            continue
        df = pd.read_parquet(path)
        fig, axes = plt.subplots(1, 2, figsize=(9.5, 4.2))
        bins = np.linspace(-6, 6, 121)
        for key, colour in (("chaz_WHO", PALETTE["WHO"]), ("chaz_POOLED", PALETTE["POOLED"]),
                            ("chaz_COND", PALETTE["COND"])):
            if key in df.columns:
                z = df[key].dropna()
                axes[0].hist(z, bins=bins, histtype="step", lw=1.6, density=True,
                             color=colour, label=f"{key[5:]} (mean {z.mean():+.2f}, "
                                                 f"SD {z.std():.2f})")
        axes[0].plot(bins, np.exp(-bins ** 2 / 2) / np.sqrt(2 * np.pi), color="black",
                     lw=1, ls=":", label="standard normal")
        axes[0].axvline(-2, color="grey", lw=0.8)
        axes[0].set_xlabel("z-score"); axes[0].set_ylabel("density")
        axes[0].legend(fontsize=7)
        axes[0].set_title("Score distributions")

        if {"chaz_WHO", "chaz_COND"} <= set(df.columns):
            sample = df[["chaz_WHO", "chaz_COND"]].dropna().sample(
                min(20000, len(df.dropna(subset=["chaz_WHO", "chaz_COND"]))),
                random_state=_seed())
            axes[1].hexbin(sample["chaz_WHO"], sample["chaz_COND"], gridsize=55,
                           cmap="Blues", mincnt=1, bins="log")
            axes[1].axvline(-2, color="#B4462E", lw=1); axes[1].axhline(-2, color="#B4462E", lw=1)
            axes[1].plot([-6, 6], [-6, 6], color="grey", lw=0.8, ls=":")
            axes[1].set_xlim(-6, 4); axes[1].set_ylim(-6, 4)
            axes[1].set_xlabel("WHO height-for-age z"); axes[1].set_ylabel("conditional z (cHAZ)")
            axes[1].set_title("Agreement (red lines: −2 cut-point)")
        fig.suptitle(f"Score distributions — {name}",
                     fontsize=11)
        _save(fig, f"fig05{'a' if tag == 'train' else 'b'}_score_distributions_{tag}")


def fig6_calibration() -> None:
    """PIT histograms: a calibrated reference is uniform."""
    from scipy.stats import norm
    fig, axes = plt.subplots(2, 3, figsize=(10, 6), sharey=True)
    for row, (tag, name) in enumerate((("train", "DHS leave-one-country-out"),
                                       ("external", "MICS external test"))):
        path = PROCESSED / f"chaz_{tag}.parquet"
        if not path.exists():
            continue
        df = pd.read_parquet(path)
        for col, key in enumerate(("chaz_WHO", "chaz_POOLED", "chaz_COND")):
            ax = axes[row, col]
            if key not in df.columns:
                continue
            pit = norm.cdf(df[key].dropna())
            ax.hist(pit, bins=20, range=(0, 1), color=PALETTE[key[5:]], alpha=0.85,
                    edgecolor="white", density=True)
            ax.axhline(1.0, color="black", ls=":", lw=1)
            ax.set_title(f"{key[5:]} — {name}", fontsize=8)
            ax.set_xlabel("PIT")
            if col == 0:
                ax.set_ylabel("density")
    fig.suptitle("Probability-integral transform by reference and cohort\n"
                 "(flat = calibrated)", fontsize=11)
    _save(fig, "fig06_calibration")


def fig7_reclassification() -> None:
    """Down-shift and up-shift shares, both cohorts."""
    head = _read("reclassification_headline.csv")
    if head is None or head.empty:
        return
    fig, ax = plt.subplots(figsize=(7.5, 4))
    x = np.arange(len(head))
    ax.bar(x - 0.2, head["who_flagged_pct"], 0.4, label="flagged by WHO",
           color=PALETTE["WHO"])
    ax.bar(x + 0.2, head["cond_flagged_pct"], 0.4, label="flagged by conditional",
           color=PALETTE["COND"])
    for xi, r in zip(x, head.itertuples()):
        ax.text(xi, max(r.who_flagged_pct, r.cond_flagged_pct) + 1.0,
                f"reclassified {r.pct_reclassified:.1f}%\n"
                f"↓{r.down_shift_pct:.1f}%  ↑{r.up_shift_pct:.1f}%",
                ha="center", fontsize=7)
    ax.set_xticks(x); ax.set_xticklabels(head["analysis"], fontsize=8)
    ax.set_ylabel("children flagged below −2 z (weighted %)")
    ax.legend(fontsize=8)
    ax.set_title("Flagged prevalence and reclassification between references")
    _save(fig, "fig07_reclassification")


def fig8_disadvantage_gradient() -> None:
    """The normalising-disadvantage result: flagged share by wealth under each reference."""
    grad = _read("disadvantage_gradient.csv")
    if grad is None or grad.empty:
        return
    analyses = grad["analysis"].unique()
    fig, axes = plt.subplots(1, len(analyses), figsize=(5 * len(analyses), 4.2), sharey=True)
    axes = np.atleast_1d(axes)
    for ax, analysis in zip(axes, analyses):
        sub = grad[grad.analysis == analysis].sort_values("level")
        for key in ("WHO", "POOLED", "COND"):
            col = f"flagged_pct_{key}"
            if col in sub.columns and sub[col].notna().any():
                ax.plot(sub["level"], sub[col], "o-", color=PALETTE[key], lw=2, label=key)
        ax.set_xlabel("wealth quintile (1 = poorest)")
        ax.set_title(analysis, fontsize=9)
        ax.set_xticks(sorted(sub["level"].dropna().unique()))
    axes[0].set_ylabel("flagged below −2 z (weighted %)")
    axes[0].legend(fontsize=8)
    fig.suptitle("Socioeconomic gradient in flagging under each reference\n"
                 "A flatter conditional line means more of the gradient has been absorbed "
                 "into 'expected'", fontsize=11)
    _save(fig, "fig08_disadvantage_gradient")


def fig9_country_performance() -> None:
    """Per-country external CRPS and calibration."""
    country = _read("country_results.csv")
    if country is None or country.empty:
        return
    ext = country[country.split == "EXTERNAL-MICS"]
    if ext.empty:
        return
    order = (ext[ext.specification == "COND"].sort_values("crps")["country_iso3"].tolist())
    fig, axes = plt.subplots(1, 2, figsize=(10, 7), sharey=True)
    y = np.arange(len(order))
    for key in ("WHO", "POOLED", "COND"):
        sub = ext[ext.specification == key].set_index("country_iso3").reindex(order)
        axes[0].plot(sub["crps"], y, "o", color=PALETTE[key], ms=4, label=key)
        axes[1].plot(sub["chaz_sd"], y, "o", color=PALETTE[key], ms=4, label=key)
    axes[0].set_yticks(y); axes[0].set_yticklabels(order, fontsize=6)
    axes[0].set_xlabel("CRPS (cm) — lower is better"); axes[0].legend(fontsize=8)
    axes[1].axvline(1.0, color="black", ls=":", lw=1)
    axes[1].set_xlabel("SD of the conditional score (1.0 = calibrated)")
    fig.suptitle("External (MICS) performance by country", fontsize=11)
    _save(fig, "fig09_country_performance")


def fig10_s1_decomposition() -> None:
    """Constitutional vs environmental conditioning, DHS-internal."""
    grad = _read("s1_disadvantage_gradient.csv")
    s1 = _read("s1_constitutional_vs_environmental.csv")
    if grad is None or s1 is None:
        return
    fig, axes = plt.subplots(1, 2, figsize=(9.5, 4.2))
    sub = grad.sort_values("level")
    for key in ("WHO", "C_A", "C_AB"):
        col = f"flagged_pct_{key}"
        if col in sub.columns:
            axes[0].plot(sub["level"], sub[col], "o-", lw=2,
                         color=PALETTE.get(key, "grey"),
                         label=key.replace("C_A", "$C_A$").replace("$C_A$B", "$C_{AB}$"))
    axes[0].set_xlabel("wealth quintile (1 = poorest)")
    axes[0].set_ylabel("flagged below −2 z (weighted %)")
    # Quintiles are five categories, not a continuum: the default locator labelled them
    # 1.0, 1.5, 2.0 and invited the reader to look for a household in the 1.5th quintile.
    axes[0].set_xticks(sorted(sub["level"].dropna().unique()))
    axes[0].legend(fontsize=8)
    axes[0].set_title("Flagged share by wealth")

    x = np.arange(len(s1))
    axes[1].bar(x - 0.2, s1["down_shift_pct"], 0.4, label="down-shift", color="#4C72B0")
    axes[1].bar(x + 0.2, s1["up_shift_pct"], 0.4, label="up-shift", color="#D08C2E")
    axes[1].set_xticks(x); axes[1].set_xticklabels(s1["reference"], fontsize=7, rotation=15)
    axes[1].set_ylabel("weighted %")
    axes[1].legend(fontsize=8)
    axes[1].set_title("Reclassification vs WHO")
    fig.suptitle("Constitutional ($C_A$) versus circumstantial ($C_{AB}$) conditioning,\n"
                 "DHS-internal (maternal height is unavailable in MICS)", fontsize=11)
    _save(fig, "fig10_s1_decomposition")


def fig11_sensitivity() -> None:
    """Sensitivity summary against the primary up-shift prevalence."""
    sens = _read("sensitivity_results.csv")
    if sens is None or sens.empty or "up_shift_pct" not in sens.columns:
        return
    sub = sens.dropna(subset=["up_shift_pct"]).copy()
    sub["label"] = sub["analysis"].astype(str) + " — " + sub.get("cohort", "").astype(str)
    fig, ax = plt.subplots(figsize=(7.5, 0.35 * len(sub) + 2))
    y = np.arange(len(sub))[::-1]
    colours = ["#B4462E" if str(a).startswith("PRIMARY") else "#4C72B0"
               for a in sub["analysis"]]
    ax.barh(y, sub["up_shift_pct"], color=colours, height=0.6)
    primary = sub[sub.analysis == "PRIMARY"]["up_shift_pct"]
    if len(primary):
        ax.axvline(primary.iloc[0], color="#B4462E", ls="--", lw=1,
                   label="primary (MICS external)")
        ax.legend(fontsize=8)
    ax.set_yticks(y); ax.set_yticklabels(sub["label"], fontsize=7)
    ax.set_xlabel("up-shift prevalence (weighted %)")
    ax.set_title("Sensitivity of the up-shift prevalence")
    _save(fig, "fig11_sensitivity")


def main() -> int:
    print("Generating figures...")
    for fn in (fig1_study_flow, fig2_cohort_composition, fig3_anthropometric_validation,
               fig4_reference_curves, fig5_score_distributions, fig6_calibration,
               fig7_reclassification, fig8_disadvantage_gradient, fig9_country_performance,
               fig10_s1_decomposition, fig11_sensitivity):
        try:
            fn()
        except Exception as exc:  # a missing upstream artifact must not kill the whole run
            print(f"  !! {fn.__name__}: {type(exc).__name__}: {exc}")
    print(f"Figures in {FIGURES}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
