#!/usr/bin/env python
"""Draws the seven main figures, including the four that need refitted models: stratified reference
curves, SHAP attributions and worm plots. Writes 300 dpi PNGs named figure1..figure7 to
outputs/figures/.
"""

from __future__ import annotations

import argparse
import io
import json
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt          # noqa: E402
import numpy as np                       # noqa: E402
import pandas as pd                      # noqa: E402
import yaml                              # noqa: E402
from matplotlib.patches import Polygon   # noqa: E402
from scipy.stats import norm             # noqa: E402

from growthref import references         # noqa: E402

REPO_ROOT = Path(__file__).resolve().parents[1]
PROCESSED = REPO_ROOT / "data" / "processed"
TABLES = REPO_ROOT / "outputs" / "tables"
FIGURES = REPO_ROOT / "outputs" / "figures"
MODELS = REPO_ROOT / "outputs" / "models"

DPI = 300
PALETTE = {"WHO": "#B4462E", "POOLED": "#4C72B0", "COND": "#2E7D5B",
           "C_A": "#8C6BB1", "C_AB": "#D08C2E"}
plt.rcParams.update({
    "font.size": 9, "axes.titlesize": 10, "axes.labelsize": 9,
    "axes.spines.top": False, "axes.spines.right": False,
    "figure.constrained_layout.use": True,
})


def _utf8_stdout() -> None:
    if hasattr(sys.stdout, "buffer"):
        sys.stdout = io.TextIOWrapper(sys.stdout.buffer, encoding="utf-8", errors="replace")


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


def _cfg() -> dict:
    return yaml.safe_load((REPO_ROOT / "config.yaml").read_text(encoding="utf-8"))


def _wshare(v: pd.Series, w: pd.Series, cut: float = -2.0) -> float:
    ok = v.notna()
    if not ok.any():
        return np.nan
    return 100.0 * float(np.average((v[ok] < cut).astype(float), weights=w[ok]))


def _build(name: str, covariates: list[str], cfg: dict):
    if name == "WHO":
        return references.WHOReference()
    mc = cfg["model_config"]
    return references.QuantileGBM(
        covariates=list(covariates), seed=int(cfg["seed"]), name=name,
        n_estimators=int(mc["n_estimators"]), num_leaves=int(mc["num_leaves"]),
        learning_rate=float(mc["learning_rate"]),
        min_child_samples=int(mc["min_child_samples"]),
        who_offset=bool(mc["who_offset"]))


_FITTED: dict[str, object] = {}


def fitted(name: str):
    """Refit a frozen specification on all DHS data, once per process."""
    if name in _FITTED:
        return _FITTED[name]
    cfg = _cfg()
    train = pd.read_parquet(PROCESSED / "pooled_train.parquet")
    needed = [c for c in cfg["analysis_specifications"][name] if c in train.columns]
    model = _build(name, needed, cfg)
    if not isinstance(model, references.WHOReference):
        print(f"    fitting {name} ({len(needed)} covariates)...", flush=True)
        model.fit(train.dropna(subset=needed) if needed else train)
    _FITTED[name] = model
    return model


# =============================================================================================
# Figure 1 — reference curves, with a maternal-height tertile panel
# =============================================================================================

AGES = np.arange(0, 60, 1.0)


def _median_curve(model, profiles: pd.DataFrame, seed: int, n: int = 300,
                  **overrides) -> np.ndarray:
    """Population median curve: predict for real covariate profiles and average across them.

    Sweeping a *single* profile across the age range would make the curve's level an artefact of
    which row happened to be picked — in particular of that child's country. Averaging predictions
    over a random sample of real profiles gives a curve that represents the fitted reference for
    the population, which is what the figure claims to show.
    """
    rng = np.random.default_rng(seed)
    take = profiles.iloc[rng.choice(len(profiles), size=min(n, len(profiles)), replace=False)]
    grid = take.loc[take.index.repeat(len(AGES))].copy()
    grid["child_age_months"] = np.tile(AGES, len(take))
    grid["child_age_days"] = np.round(np.tile(AGES, len(take)) * 30.4375)
    for key, value in overrides.items():
        grid[key] = value
    q = model.predict_quantiles(grid)
    med = q[:, int(np.argmin(np.abs(references.TAU_GRID - 0.5)))]
    return med.reshape(len(take), len(AGES)).mean(axis=0)


def figure1_reference_curves() -> None:
    cfg = _cfg()
    seed = int(cfg["seed"])
    train = pd.read_parquet(PROCESSED / "pooled_train.parquet")
    fig, axes = plt.subplots(1, 2, figsize=(10.5, 4.4))

    # --- left: the three references, both sexes ---
    ax = axes[0]
    base = train.dropna(subset=["wealth_quintile", "urban_rural", "mother_edu_level2"])
    for sex, style in ((1, "-"), (2, "--")):
        pool = base[base.child_sex == sex]
        for name in ("WHO", "POOLED", "COND"):
            curve = _median_curve(fitted(name), pool, seed, child_sex=sex)
            ax.plot(AGES, curve, style, color=PALETTE[name], lw=1.6,
                    label=name if sex == 1 else None)
    ax.set_xlabel("age (months)"); ax.set_ylabel("median height (cm)")
    ax.set_title("Median height-for-age by reference\n(solid = boys, dashed = girls)")
    ax.legend(frameon=False, loc="lower right")

    # --- right: the conditional reference by maternal-height tertile (DHS-internal C_AB) ---
    ax = axes[1]
    have = train.dropna(subset=["mother_height_cm", "wealth_quintile", "urban_rural",
                                "mother_edu_level2", "country_iso3"])
    cuts = have.mother_height_cm.quantile([1 / 3, 2 / 3]).to_numpy()
    model = fitted("C_AB")
    colours = ["#8C6BB1", "#6BAED6", "#D08C2E"]
    bands = [(-np.inf, cuts[0], f"shortest third (<{cuts[0]:.0f} cm)"),
             (cuts[0], cuts[1], f"middle third ({cuts[0]:.0f}–{cuts[1]:.0f} cm)"),
             (cuts[1], np.inf, f"tallest third (>{cuts[1]:.0f} cm)")]
    curves = {}
    for k, (lo, hi, label) in enumerate(bands):
        band = have[(have.mother_height_cm >= lo) & (have.mother_height_cm < hi)]
        curves[k] = _median_curve(model, band, seed)
        ax.plot(AGES, curves[k], color=colours[k], lw=1.6, label=label)
    ax.plot(AGES, _median_curve(fitted("WHO"), have, seed), color=PALETTE["WHO"], lw=1.6,
            ls=":", label="WHO standard")
    spread = curves[2][-1] - curves[0][-1]
    ax.set_xlabel("age (months)"); ax.set_ylabel("median height (cm)")
    ax.set_title(f"Conditional reference by maternal-height tertile\n"
                 f"($C_{{AB}}$, DHS-internal; tertiles differ by {spread:.1f} cm at 59 months)")
    ax.legend(frameon=False, loc="lower right", fontsize=8)

    _save(fig, "figure1_reference_curves")


# =============================================================================================
# Figure 2 — PIT calibration and worm plots
# =============================================================================================

def _weighted_sorted(df: pd.DataFrame, column: str) -> tuple[np.ndarray, np.ndarray]:
    """cHAZ values sorted ascending with their sampling weights alongside.

    Calibration in Table 1 is survey-weighted. An unweighted PIT or worm plot answers a different
    question and, in these data, gives a visibly different answer — the external conditional score
    has an unweighted SD of 1.03 against a weighted 0.91 — so the figures weight too.
    """
    sub = df[[column, "sample_weight"]].dropna().sort_values(column)
    return sub[column].to_numpy(float), sub["sample_weight"].to_numpy(float)


def figure2_calibration_worm() -> None:
    train = pd.read_parquet(PROCESSED / "chaz_train.parquet")
    ext = pd.read_parquet(PROCESSED / "chaz_external.parquet")
    train, ext = train[train.chaz_COND.notna()], ext[ext.chaz_COND.notna()]

    fig, axes = plt.subplots(2, 2, figsize=(9.5, 7.4))
    for col, (label, df) in enumerate((("DHS, leave-one-country-out", train),
                                       ("MICS, external test", ext))):
        # --- PIT, survey-weighted so the figure matches the calibration statistics in Table 1 ---
        ax = axes[0, col]
        grid = np.linspace(0, 1, 201)
        for name in ("WHO", "POOLED", "COND"):
            z, w = _weighted_sorted(df, f"chaz_{name}")
            pit = norm.cdf(z)
            ax.plot(grid, np.interp(grid, pit, np.cumsum(w) / w.sum(), left=0, right=1),
                    color=PALETTE[name], lw=1.5, label=name)
        ax.plot([0, 1], [0, 1], color="0.4", lw=0.8, ls="--")
        ax.set_xlabel("nominal"); ax.set_ylabel("empirical")
        ax.set_title(f"PIT calibration — {label}")
        if col == 0:
            ax.legend(frameon=False, loc="upper left")

        # --- worm: detrended QQ of cHAZ against the standard normal ---
        # Plotted over |z| <= 3 (the central 99.7%), the conventional worm-plot range. Beyond it a
        # handful of children carry cHAZ produced by linear-in-z extrapolation past the outermost
        # fitted quantile, and their excursion compresses the range that carries the information.
        # The excluded extreme is reported rather than dropped silently.
        ax = axes[1, col]
        beyond = {}
        for name in ("WHO", "POOLED", "COND"):
            z, w = _weighted_sorted(df, f"chaz_{name}")
            # Weighted plotting position: the mid-point of each observation's weight interval.
            cum = np.cumsum(w)
            theo = norm.ppf((cum - 0.5 * w) / cum[-1])
            take = np.linspace(0, len(z) - 1, 1200).astype(int)
            zz, theo = z[take], theo[take]
            inside = np.abs(theo) <= 3
            ax.plot(theo[inside], (zz - theo)[inside], color=PALETTE[name], lw=1.4, label=name)
            beyond[name] = float(np.abs((zz - theo)[~inside]).max()) if (~inside).any() else 0.0
        ax.axhline(0, color="0.4", lw=0.8, ls="--")
        ax.set_xlim(-3.2, 3.2)
        ax.set_xlabel("standard normal quantile")
        ax.set_ylabel("observed − expected (z)")
        ax.set_title(f"Worm plot — {label}\n"
                     f"(beyond |z| = 3 the largest excursion is "
                     f"{max(beyond.values()):.0f} z, {max(beyond, key=beyond.get)})",
                     fontsize=9)

    fig.suptitle("A well-calibrated reference lies on the diagonal (top) and flat at zero (bottom).\n"
                 "Both fitted references are near-perfect within DHS and displaced out-of-programme.",
                 fontsize=9)
    _save(fig, "figure2_calibration_worm")


# =============================================================================================
# Figure 3 — reclassification between the WHO standard and the conditional reference
#
# This figure is cited by the Results paragraph on reclassification volume, which describes the
# derivation cohort on the left and the external cohort on the right, and quotes the reciprocal
# group as three children internally and one externally. It previously drew the C_A / C_AB
# contrast instead -- a real figure, but not the one the caption and the surrounding prose
# describe, and that contrast already has a supplementary figure of its own.
# =============================================================================================

def _alluvial(ax, df: pd.DataFrame, title: str, cut: float) -> None:
    w = df.sample_weight
    flagged_who = df.chaz_WHO < cut
    flagged_new = df.chaz_COND < cut
    cells = {"both": (flagged_who & flagged_new), "down": (flagged_who & ~flagged_new),
             "up": (~flagged_who & flagged_new), "neither": (~flagged_who & ~flagged_new)}
    pct = {k: 100 * float(np.average(v.astype(float), weights=w)) for k, v in cells.items()}
    n_up = int(cells["up"].sum())

    left = {"flagged": pct["both"] + pct["down"], "not flagged": pct["up"] + pct["neither"]}
    right = {"flagged": pct["both"] + pct["up"], "not flagged": pct["down"] + pct["neither"]}

    # Bars. Every share is labelled *outside* its bar: the flagged segment is a sixth of the
    # column in one cohort and a fiftieth in the other, so a label centred inside it runs off
    # both edges and lands white-on-pink over the ribbon behind.
    for x, side, offset, ha in ((0.0, left, -0.10, "right"), (1.0, right, 0.10, "left")):
        bottom = 0.0
        for key, colour in (("flagged", PALETTE["WHO"] if x == 0 else PALETTE["COND"]),
                            ("not flagged", "0.85")):
            ax.bar(x, side[key], bottom=bottom, width=0.12, color=colour, edgecolor="white")
            if side[key] > 0.05:
                ax.text(x + offset, bottom + side[key] / 2, f"{side[key]:.1f}%", ha=ha,
                        va="center", fontsize=8, color="0.25")
            bottom += side[key]

    # Ribbons
    l_flag_top, r_flag_top = left["flagged"], right["flagged"]
    ribbons = [(0.0, pct["both"], 0.0, pct["both"], PALETTE["COND"], 0.55),
               (pct["both"], pct["down"], right["flagged"], pct["down"], PALETTE["WHO"], 0.45)]
    for y0, h, y1, h1, colour, alpha in ribbons:
        if h <= 0:
            continue
        ax.add_patch(Polygon([[0.06, y0], [0.94, y1], [0.94, y1 + h1], [0.06, y0 + h]],
                             closed=True, facecolor=colour, alpha=alpha, edgecolor="none"))
    del l_flag_top, r_flag_top

    ax.set_xlim(-0.45, 1.45); ax.set_ylim(0, 100)
    ax.set_xticks([0, 1]); ax.set_xticklabels(["WHO standard", "conditional"])
    ax.set_ylabel("% of children (survey-weighted)")
    # The reciprocal group is one child in the external cohort. A percentage to four decimal
    # places is not a number a reader can hold, so it is reported the way the Results report it.
    ax.set_title(f"{title}\nde-flagged {pct['down']:.1f}%   "
                 f"newly flagged {n_up} child{'' if n_up == 1 else 'ren'}", fontsize=9)


def _composition(df: pd.DataFrame, mask: pd.Series) -> np.ndarray:
    """Wealth-quintile composition of a group, survey-weighted, as percentages summing to 100."""
    w = df.loc[mask].groupby("wealth_quintile").sample_weight.sum()
    w = w.reindex([1.0, 2.0, 3.0, 4.0, 5.0], fill_value=0.0)
    return 100 * (w / w.sum()).to_numpy()


def figure3_alluvial() -> None:
    """Where children move at the cut-point, and the wealth composition of who is left flagged.

    Movement is almost entirely out of the flagged group and hardly at all into it, in both
    cohorts. The lower panels are what the volume alone cannot show: conditioning does not
    reduce the flagged group evenly, it removes the poorest of it, so the children who remain
    flagged look like the cohort they were drawn from rather than like its poorest fifth.
    """
    cut = float(_cfg()["thresholds"]["reclass_cutpoint"])
    cohorts = [("chaz_train.parquet", "DHS derivation cohort\n(leave-one-country-out)"),
               ("chaz_external.parquet", "MICS external cohort\n(frozen models, applied once)")]

    fig = plt.figure(figsize=(7.2, 5.6))
    gs = fig.add_gridspec(2, 2, height_ratios=[1.35, 1.0], hspace=0.12, wspace=0.28)
    quintile_colours = ["#6E3B2E", "#A8624A", "#C89B7B", "#9BB8CC", "#4C72B0"]

    for j, (parquet_name, title) in enumerate(cohorts):
        # Common support: the children every reference can score, which is the sample every
        # between-reference comparison in the paper is made on.
        df = pd.read_parquet(PROCESSED / parquet_name)
        sub = df[df.chaz_COND.notna()]
        _alluvial(fig.add_subplot(gs[0, j]), sub, title, cut)

        ax = fig.add_subplot(gs[1, j])
        groups = [("everyone\n(the cohort)", pd.Series(True, index=sub.index)),
                  ("de-flagged", (sub.chaz_WHO < cut) & (sub.chaz_COND >= cut)),
                  ("still flagged", sub.chaz_COND < cut)]
        for row, (_, mask) in enumerate(groups):
            comp = _composition(sub, mask)
            left = 0.0
            for q in range(5):
                ax.barh(row, comp[q], left=left, height=0.62, color=quintile_colours[q],
                        edgecolor="white", linewidth=0.6)
                if comp[q] > 7:
                    ax.text(left + comp[q] / 2, row, f"{comp[q]:.0f}", ha="center", va="center",
                            fontsize=7.5, color="white")
                left += comp[q]
        ax.set_yticks(range(3))
        ax.set_yticklabels([g[0] for g in groups], fontsize=8)
        ax.invert_yaxis()
        ax.set_xlim(0, 100)
        ax.set_xlabel("wealth-quintile composition (%),\npoorest (dark) to richest (blue)",
                      fontsize=8)
        flagged = _composition(sub, sub.chaz_COND < cut)
        ax.set_title(f"still flagged: {flagged[0]:.0f}% poorest, {flagged[4]:.0f}% richest",
                     fontsize=8.5)

    fig.suptitle("Movement at the $-2$ z cut-point is almost entirely out of the flagged group,\n"
                 "and what is left behind resembles the whole cohort rather than its poorest "
                 "fifth.", fontsize=9.5)
    _save(fig, "figure3_alluvial")


# =============================================================================================
# Figure 4 — THE gradient figure
# =============================================================================================

def figure4_gradient() -> None:
    cut = float(_cfg()["thresholds"]["reclass_cutpoint"])
    train = pd.read_parquet(PROCESSED / "chaz_train.parquet")
    ext = pd.read_parquet(PROCESSED / "chaz_external.parquet")
    train, ext = train[train.chaz_COND.notna()], ext[ext.chaz_COND.notna()]

    fig = plt.figure(figsize=(7.4, 6.4))
    gs = fig.add_gridspec(2, 3, height_ratios=[1.05, 1.0], hspace=0.10, wspace=0.12)

    # --- top row: flagged share by quintile, three panels ---
    # One shared log scale across the three, so the eye compares slopes between panels rather
    # than being told three different stories by three different axes. The tick labels are
    # written as plain numbers: matplotlib's default renders this range as "4x10^1, 3x10^1,
    # 10^1, 6x10^0", which no reader should have to decode to read a percentage.
    # The legend goes wherever that panel's lines are not: in the external panel the two fitted
    # references sit just above 1%, which is exactly where a lower-left legend lands.
    panels = [("DHS (leave-one-country-out)", train, ("WHO", "POOLED", "COND"), "lower left"),
              ("DHS — constitution vs circumstance", train, ("WHO", "C_A", "C_AB"), "lower left"),
              ("MICS (external test)", ext, ("WHO", "POOLED", "COND"), "upper right")]
    ticks = [0.5, 1, 2, 5, 10, 20, 40]
    axes = []
    for j, (title, df, specs, legend_loc) in enumerate(panels):
        ax = fig.add_subplot(gs[0, j])
        axes.append(ax)
        for name in specs:
            if f"chaz_{name}" not in df:
                continue
            sub = df[df[f"chaz_{name}"].notna()]
            y = [_wshare(sub[sub.wealth_quintile == q][f"chaz_{name}"],
                         sub[sub.wealth_quintile == q].sample_weight, cut) for q in range(1, 6)]
            label = name.replace("_", "$_{") + "}$" if name.startswith("C_") else name
            ax.plot(range(1, 6), y, "o-", color=PALETTE[name], lw=1.8, ms=4, label=label)
            # The Q1:Q5 ratio, set beside the right-hand end of its own line and inside the
            # axes: as an offset annotation it hung over the panel border.
            ax.text(5.18, y[4], f"{y[0] / y[4]:.2f}" if y[4] else "n.e.", fontsize=7.5,
                    color=PALETTE[name], fontweight="bold", ha="left", va="center")
        ax.set_yscale("log")
        ax.set_ylim(0.45, 62)
        ax.set_yticks(ticks)
        ax.set_yticklabels([f"{t:g}" for t in ticks], fontsize=8)
        ax.minorticks_off()
        ax.set_xlim(0.6, 5.9)
        ax.set_xticks(range(1, 6))
        ax.set_xticklabels(["1\npoorest", "2", "3", "4", "5\nrichest"], fontsize=8)
        ax.set_xlabel("household wealth quintile", fontsize=8)
        if j == 0:
            ax.set_ylabel("% flagged below $-2$ z (log scale)", fontsize=8)
        else:
            ax.set_yticklabels([])
        ax.set_title(title, fontsize=8.5)
        ax.legend(frameon=False, fontsize=7.5, loc=legend_loc, handlelength=1.4,
                  borderaxespad=0.2)

    # --- bottom left: the ratio itself, as a bar chart, the paper's headline ---
    ax = fig.add_subplot(gs[1, :2])
    order = [("WHO", train, "DHS"), ("POOLED", train, "DHS"), ("COND", train, "DHS"),
             ("C_A", train, "DHS"), ("C_AB", train, "DHS"),
             ("WHO", ext, "MICS"), ("POOLED", ext, "MICS"), ("COND", ext, "MICS")]
    labels, values, colours = [], [], []
    for name, df, tag in order:
        if f"chaz_{name}" not in df:
            continue
        sub = df[df[f"chaz_{name}"].notna()]
        q1 = _wshare(sub[sub.wealth_quintile == 1][f"chaz_{name}"],
                     sub[sub.wealth_quintile == 1].sample_weight, cut)
        q5 = _wshare(sub[sub.wealth_quintile == 5][f"chaz_{name}"],
                     sub[sub.wealth_quintile == 5].sample_weight, cut)
        display = name.replace("_", "$_{") + "}$" if name.startswith("C_") else name
        labels.append(f"{display}\n{tag}"); values.append(q1 / q5); colours.append(PALETTE[name])
    bars = ax.bar(range(len(values)), values, color=colours, width=0.62)
    ax.axhline(1.0, color="0.3", lw=1.0, ls="--")
    ax.set_ylim(0, max(values) * 1.28)
    # Against the right-hand end of the reference line, where the last bar is below it and there
    # is nothing to sit on top of.
    ax.text(len(values) - 0.55, 1.03, "no gradient", fontsize=7.5, color="0.3", ha="right",
            va="bottom")
    for b, v in zip(bars, values):
        ax.text(b.get_x() + b.get_width() / 2, v + max(values) * 0.03, f"{v:.2f}",
                ha="center", fontsize=7.5, fontweight="bold")
    ax.set_xticks(range(len(labels))); ax.set_xticklabels(labels, fontsize=7.5)
    ax.set_ylabel("Q1 : Q5 flagging ratio", fontsize=8)
    ax.tick_params(axis="y", labelsize=8)
    ax.set_title("Fitting steepens the wealth gradient; conditioning on circumstance erases it",
                 fontsize=8.5)

    # --- bottom right: robustness of the external inversion ---
    ax = fig.add_subplot(gs[1, 2])
    gr = pd.read_csv(TABLES / "gradient_robustness.csv")
    per = gr[(gr.scope == "country") & (gr.specification == "COND")].dropna(subset=["ratio_q1_q5"])
    loo = gr[(gr.scope == "drop-one-country") & (gr.specification == "COND")]
    pooled = gr[(gr.scope == "pooled") & (gr.specification == "COND")].ratio_q1_q5.iloc[0]
    s7 = gr[(gr.scope == "S7") & gr.preregistered.fillna(False).astype(bool)
            & (gr.specification == "COND")].ratio_q1_q5.iloc[0]
    ax.hist(per.ratio_q1_q5, bins=np.arange(0, 3.2, 0.2), color="0.75", edgecolor="white")
    ax.axvline(1.0, color="0.3", lw=1.0, ls="--")
    ax.axvline(pooled, color=PALETTE["COND"], lw=2.0, label=f"pooled {pooled:.2f}")
    ax.axvline(s7, color=PALETTE["COND"], lw=1.4, ls=":", label=f"S7 (n ≥ 2000) {s7:.2f}")
    ax.axvspan(loo.ratio_q1_q5.min(), loo.ratio_q1_q5.max(), color=PALETTE["COND"], alpha=0.12,
               label=f"drop-one-country\n{loo.ratio_q1_q5.min():.2f}–"
                     f"{loo.ratio_q1_q5.max():.2f}")
    ax.set_ylim(0, per.ratio_q1_q5.value_counts(
        bins=np.arange(0, 3.2, 0.2)).max() * 1.75)
    ax.set_xlabel("Q1 : Q5 ratio, conditional reference", fontsize=8)
    ax.set_ylabel("external countries", fontsize=8)
    ax.tick_params(labelsize=8)
    ax.set_title(f"External inversion is broad: {int((per.ratio_q1_q5 < 1).sum())} of "
                 f"{len(per)} countries\nfall below 1", fontsize=8.5)
    ax.legend(frameon=False, fontsize=7, loc="upper right", handlelength=1.4)

    _save(fig, "figure4_gradient")


# =============================================================================================
# Figure 5 — per-country CRPS difference against burden
# =============================================================================================

def _declutter(fig, ax, labels, step: float = 1.6, rounds: int = 60) -> None:
    """Push annotation labels apart vertically until none of them overlap.

    Four of the labelled countries sit within a whisker of each other on both panels, so the
    fixed offsets that placed them printed SRB over TCA. Each label is nudged one point at a
    time away from whatever it collides with, which is enough for a handful of labels and
    leaves the ones with room exactly where they were put.
    """
    renderer = fig.canvas.get_renderer()
    for _ in range(rounds):
        boxes = [t.get_window_extent(renderer) for t in labels]
        moved = False
        for i, box_i in enumerate(boxes):
            for j, box_j in enumerate(boxes):
                if i >= j or not box_i.overlaps(box_j):
                    continue
                lower = i if box_i.y0 < box_j.y0 else j
                upper = j if lower == i else i
                for who, direction in ((lower, -step), (upper, +step)):
                    x_off, y_off = labels[who].xyann
                    labels[who].xyann = (x_off, y_off + direction)
                moved = True
        if not moved:
            return
        fig.canvas.draw()
    del ax


def figure5_crps_vs_burden() -> None:
    df = pd.read_csv(TABLES / "crps_vs_stunting_burden.csv")
    models = df[df.scope == "model"].set_index("model")
    per = df[df.scope == "country"]

    fig, axes = plt.subplots(1, 2, figsize=(7.2, 3.4))
    for ax, xcol, xlabel, key in (
            (axes[0], "stunting_prevalence_pct", "national stunting prevalence (%)",
             "WHO-COND CRPS ~ stunting prevalence (OLS)"),
            (axes[1], "mean_haz", "mean height-for-age (z)",
             "WHO-COND CRPS ~ mean HAZ (OLS)")):
        wins = per.who_wins.astype(bool)
        ax.scatter(per.loc[~wins, xcol], per.loc[~wins, "crps_WHO_minus_COND"],
                   s=np.sqrt(per.loc[~wins, "n"]) / 2.4, color=PALETTE["COND"], alpha=0.75,
                   edgecolor="white", linewidth=0.5, label="conditional predicts better")
        ax.scatter(per.loc[wins, xcol], per.loc[wins, "crps_WHO_minus_COND"],
                   s=np.sqrt(per.loc[wins, "n"]) / 2.4, color=PALETTE["WHO"], alpha=0.75,
                   edgecolor="white", linewidth=0.5, label="WHO predicts better")
        m = models.loc[key]
        xs = np.linspace(per[xcol].min(), per[xcol].max(), 50)
        ax.plot(xs, m.intercept + m.slope * xs, color="0.25", lw=1.3)
        ax.axhline(0, color="0.5", lw=0.8, ls="--")
        ax.set_xlabel(xlabel, fontsize=8)
        ax.set_ylabel("WHO CRPS − conditional CRPS (cm)", fontsize=8)
        ax.tick_params(labelsize=8)
        # A hyphen is not a minus sign, and a negative slope printed with one reads as a dash.
        ax.set_title(f"$R^2$ = {m.r_squared:.3f},  slope "
                     f"{m.slope:+.4f}".replace("-", "−"), fontsize=8.5)
        labelled = pd.concat([per.nlargest(4, "n"),
                              per.nsmallest(3, "crps_WHO_minus_COND")]).drop_duplicates(
            subset="country_iso3")
        texts = [ax.annotate(r.country_iso3, (r[xcol], r.crps_WHO_minus_COND), fontsize=7,
                             xytext=(5, 2), textcoords="offset points", color="0.3")
                 for _, r in labelled.iterrows()]
        fig.canvas.draw()
        _declutter(fig, ax, texts)
    axes[0].legend(frameon=False, fontsize=7.5, loc="upper left", handletextpad=0.3)
    crossover = -models.loc["WHO-COND CRPS ~ stunting prevalence (OLS)", "intercept"] / \
        models.loc["WHO-COND CRPS ~ stunting prevalence (OLS)", "slope"]
    axes[0].axvline(crossover, color="0.4", lw=0.9, ls=":")
    # At the top of the panel this label ran into the legend and the regression line; the
    # crossover is a statement about the x axis, so it is set against the x axis.
    axes[0].annotate(f"crossover {crossover:.1f}%",
                     (crossover, axes[0].get_ylim()[0]), fontsize=7.5, color="0.35",
                     xytext=(4, 6), textcoords="offset points")
    fig.suptitle("The fitted advantage is the measured distance between the WHO standard "
                 "population and the surveyed one.\nMarker area is proportional to sample size.",
                 fontsize=8.5)
    _save(fig, "figure5_crps_vs_burden")


# =============================================================================================
# Figure 6 — up-shift forest: the empty group
# =============================================================================================

def figure6_upshift_forest() -> None:
    cut = float(_cfg()["thresholds"]["reclass_cutpoint"])
    ext = pd.read_parquet(PROCESSED / "chaz_external.parquet")
    ext = ext[ext.chaz_COND.notna()]

    rows = []
    for country, g in ext.groupby("country_iso3"):
        up = ((g.chaz_WHO >= cut) & (g.chaz_COND < cut)).astype(float)
        down = ((g.chaz_WHO < cut) & (g.chaz_COND >= cut)).astype(float)
        w = g.sample_weight
        k, n = int(up.sum()), len(g)
        # A Wilson interval is an interval for an UNWEIGHTED binomial proportion. An earlier
        # version drew it around the survey-weighted share, which is a different estimand: the
        # point and the bar were not estimates of the same quantity. The panel is therefore
        # unweighted throughout -- point and interval agree -- and the weighted share is kept
        # alongside for the annotation rather than plotted (DEVIATIONS D24). With at most one
        # event per country the interval is driven by the small count, and it ignores
        # clustering, so it is a display aid and not an inferential claim.
        z = 1.96
        centre = (k + z * z / 2) / (n + z * z)
        half = z * np.sqrt(k * (n - k) / n + z * z / 4) / (n + z * z)
        rows.append({"country": country, "n": n, "up_n": k,
                     "up_pct": 100 * k / n,
                     "up_pct_weighted": 100 * float(np.average(up, weights=w)),
                     "lo": 100 * max(centre - half, 0), "hi": 100 * (centre + half),
                     "down_pct": 100 * float(np.average(down, weights=w))})
    f = pd.DataFrame(rows).sort_values("down_pct")

    fig, axes = plt.subplots(1, 2, figsize=(10.0, 8.4), sharey=True,
                             gridspec_kw={"width_ratios": [1.3, 1.0]})
    y = np.arange(len(f))

    ax = axes[0]
    ax.barh(y, f.down_pct, color=PALETTE["WHO"], alpha=0.85, height=0.7)
    ax.set_xlabel("down-shift: flagged by WHO, not by conditional (%)")
    ax.set_yticks(y); ax.set_yticklabels(f.country, fontsize=7)
    ax.set_title("Children the conditional reference stops flagging", fontsize=9)
    ax.invert_yaxis()

    ax = axes[1]
    ax.hlines(y, f.lo, f.hi, color="0.65", lw=1.0)
    ax.plot(f.up_pct, y, "o", color=PALETTE["COND"], ms=4)
    ax.axvline(0, color="0.4", lw=0.8, ls="--")
    ax.set_xlabel("up-shift: not flagged by WHO, flagged conditionally (%, unweighted)")
    ax.set_title(f"…and the children it newly flags\ntotal: {int(f.up_n.sum())} of "
                 f"{int(f.n.sum()):,} children", fontsize=9)
    ax.set_xlim(-0.02, max(0.35, f.hi.max() * 1.05))

    fig.suptitle(
        "The group the conditional-reference hypothesis predicts does not exist.\n"
        f"Bars: {f.down_pct.min():.0f}–{f.down_pct.max():.0f}% of children de-flagged, "
        "survey-weighted. Points: the reciprocal movement, unweighted, with 95% Wilson "
        "intervals on the same unweighted proportion.", fontsize=9)
    _save(fig, "figure6_upshift_forest")


# =============================================================================================
# Figure 7 — SHAP at the median and at the flagging tail
# =============================================================================================

def figure7_shap() -> None:
    import shap

    cfg = _cfg()
    train = pd.read_parquet(PROCESSED / "pooled_train.parquet")
    needed = [c for c in cfg["analysis_specifications"]["COND"] if c in train.columns]
    model = fitted("COND")

    rng = np.random.default_rng(int(cfg["seed"]))
    pool = train.dropna(subset=needed)
    sample = pool.iloc[rng.choice(len(pool), size=min(4000, len(pool)), replace=False)]
    X = model._design(sample, fitting=False)

    pretty = {"child_age_months": "age (months)", "child_sex": "sex",
              "wealth_quintile": "wealth quintile", "urban_rural": "urban/rural",
              "mother_edu_level2": "maternal education"}
    X = X.rename(columns=pretty)

    # shap.summary_plot calls tight_layout internally, which fights constrained_layout and
    # collides the suptitle with the panel titles. Lay this figure out manually.
    fig = plt.figure(figsize=(13.6, 4.8), constrained_layout=False)
    # shap prints the feature names to the left of each beeswarm, so the panels need far more
    # horizontal separation than a normal three-panel figure would.
    gs = fig.add_gridspec(1, 3, width_ratios=[1.0, 1.0, 0.66], wspace=1.05,
                          left=0.115, right=0.965, top=0.80, bottom=0.16)

    mean_abs = {}
    for k, (tau, title) in enumerate(((0.50, "τ = 0.50 — the median height model"),
                                      (0.03, "τ = 0.03 — the tail the −2 z cut-point lives in"))):
        ax = fig.add_subplot(gs[0, k])
        values = shap.TreeExplainer(model._models[float(tau)]).shap_values(X)
        mean_abs[tau] = pd.Series(np.abs(values).mean(axis=0), index=X.columns)
        plt.sca(ax)
        shap.summary_plot(values, X, show=False, plot_size=None, color_bar=(k == 1), sort=True)
        ax.set_title(title, fontsize=9.5)
        ax.set_xlabel("SHAP value (cm of height)", fontsize=9)

    # Third panel: the magnitudes, since the beeswarms compress everything but age to a spike.
    ax = fig.add_subplot(gs[0, 2])
    order = mean_abs[0.50].sort_values().index
    y = np.arange(len(order))
    ax.barh(y - 0.19, mean_abs[0.50][order], height=0.36, color="#4C72B0", label="τ = 0.50")
    ax.barh(y + 0.19, mean_abs[0.03][order], height=0.36, color="#2E7D5B", label="τ = 0.03")
    ax.set_yticks(y); ax.set_yticklabels(order, fontsize=8)
    ax.set_xscale("log")
    ax.set_xlabel("mean |SHAP| (cm, log scale)", fontsize=9)
    ax.set_title("Magnitude, both quantiles", fontsize=9.5)
    ax.legend(frameon=False, fontsize=8, loc="lower right")

    env = [c for c in order if c != "age (months)"]
    ratio_med = mean_abs[0.50]["age (months)"] / mean_abs[0.50][env].sum()
    ratio_tail = mean_abs[0.03]["age (months)"] / mean_abs[0.03][env].sum()
    fig.suptitle(
        "Covariate attribution in the conditional reference (DHS training data, 4,000 children).\n"
        f"Age dominates at both quantiles — {ratio_med:.0f}× the combined environmental "
        f"contribution at the median and {ratio_tail:.0f}× in the lower tail.", fontsize=9)
    _save(fig, "figure7_shap")


FIGURES_ALL = {
    1: figure1_reference_curves, 2: figure2_calibration_worm, 3: figure3_alluvial,
    4: figure4_gradient, 5: figure5_crps_vs_burden, 6: figure6_upshift_forest,
    7: figure7_shap,
}


def main() -> int:
    _utf8_stdout()
    ap = argparse.ArgumentParser()
    ap.add_argument("--only", help="comma-separated figure numbers, e.g. 4,5")
    args = ap.parse_args()
    wanted = ([int(x) for x in args.only.split(",")] if args.only else sorted(FIGURES_ALL))

    print(f"Manuscript figures -> {FIGURES}")
    for k in wanted:
        print(f"  figure {k}...")
        FIGURES_ALL[k]()
    return 0


if __name__ == "__main__":
    sys.exit(main())
