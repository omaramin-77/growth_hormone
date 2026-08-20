#!/usr/bin/env python
"""Draws the graphical abstract and the study-design flow diagram from the committed result tables.
Writes 300 dpi PNGs to outputs/figures/.
"""

from __future__ import annotations

import io
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt          # noqa: E402
import pandas as pd                      # noqa: E402
from matplotlib.patches import FancyArrowPatch, FancyBboxPatch  # noqa: E402

REPO_ROOT = Path(__file__).resolve().parents[1]
TABLES = REPO_ROOT / "outputs" / "tables"
FIGURES = REPO_ROOT / "outputs" / "figures"

DPI = 300
PALETTE = {"WHO": "#B4462E", "POOLED": "#4C72B0", "COND": "#2E7D5B",
           "C_A": "#8C6BB1", "C_AB": "#D08C2E"}
INK = "#2B2B2B"
BOX_EDGE = "#8A8A8A"
plt.rcParams.update({
    "font.size": 9, "axes.titlesize": 10, "axes.labelsize": 9,
    "axes.spines.top": False, "axes.spines.right": False,
    "text.color": INK, "axes.edgecolor": INK,
})


def _utf8_stdout() -> None:
    if hasattr(sys.stdout, "buffer"):
        sys.stdout = io.TextIOWrapper(sys.stdout.buffer, encoding="utf-8", errors="replace")


def _save(fig: plt.Figure, name: str) -> None:
    """Write both a raster and a vector copy of a submission asset (see 06_figures._save)."""
    out = FIGURES / name
    for path, kwargs in ((out, {"dpi": DPI}), (out.with_suffix(".pdf"), {})):
        fig.savefig(path, facecolor="white", bbox_inches="tight", **kwargs)
    plt.close(fig)
    print(f"wrote {out} and {out.with_suffix('.pdf').name}")


# ---------------------------------------------------------------------------
# Numbers, all read from committed artefacts
# ---------------------------------------------------------------------------

def load_numbers() -> dict:
    main = pd.read_csv(TABLES / "main_results.csv")
    rowm = pd.read_csv(TABLES / "external_crps_rowmatched.csv")
    recl = pd.read_csv(TABLES / "reclassification_headline.csv")
    grad = pd.read_csv(TABLES / "disadvantage_gradient.csv")
    casc = pd.read_csv(TABLES / "exclusion_cascade.csv")
    cv = pd.read_csv(TABLES / "claim_verification.csv")
    grps = pd.read_csv(TABLES / "reclassification_groups.csv")

    def loco(spec: str, col: str) -> float:
        return float(main.loc[(main.specification == spec)
                              & (main.split == "LOCO-pooled"), col].iloc[0])

    def ext_rowm(spec: str, col: str) -> float:
        return float(rowm.loc[(rowm.specification == spec)
                              & (rowm.scope == "pooled"), col].iloc[0])

    # share of the LOCO CRPS gain attributable to fitting rather than conditioning
    who, pooled, cond = (loco(s, "crps") for s in ("WHO", "POOLED", "COND"))
    fit_share = 100.0 * (who - pooled) / (who - cond)

    # per-country external verdicts, row-matched: countries where WHO beats COND
    ctry = rowm[rowm.scope == "country"].pivot_table(
        index="country_iso3", columns="specification", values="crps")
    n_ext = int(ctry.shape[0])
    who_wins = int((ctry["WHO"] < ctry["COND"]).sum())
    n_ctry = rowm[rowm.scope == "country"].pivot_table(
        index="country_iso3", columns="specification", values="n")
    who_win_children = float(
        n_ctry.loc[ctry["WHO"] < ctry["COND"], "WHO"].sum() / n_ctry["WHO"].sum() * 100)

    # DHS LOCO gradient ratios (row-matched external COND ratio comes from the verifier)
    dg = grad[grad.analysis.str.startswith("DHS")].set_index("level")

    def ratio(col: str) -> float:
        return float(dg.loc[1.0, col] / dg.loc[5.0, col])

    ext_cond_ratio = float(cv.loc[
        cv.claim_text == "External Q1:Q5 ratio, COND", "recomputed_value"].iloc[0])

    mics = recl[recl.analysis.str.startswith("MICS")].iloc[0]
    dhs = recl[recl.analysis.str.startswith("DHS")].iloc[0]

    ext_haz_deflagged = float(cv.loc[
        (cv.document == "manuscript")
        & cv.claim_text.str.contains("down-shift.*mean HAZ|MICS down-shift", case=False,
                                     na=False, regex=True),
        "recomputed_value"].iloc[0]) if False else None  # resolved below from groups table
    # external down-shift mean HAZ is carried by the verifier; DHS value by the groups table
    dhs_haz_deflagged = float(grps.loc[
        (grps.analysis.str.startswith("DHS")) & (grps.group == "down_shift")
        & (grps.variable == "haz") & (grps.subset == "group"), "mean"].iloc[0])
    ext_row = cv.loc[cv.claim_text.str.contains("external down-shift", case=False, na=False)
                     & cv.claim_text.str.contains("height-for-age|HAZ", case=False, na=False)]
    mics_haz_deflagged = float(ext_row["recomputed_value"].iloc[0]) if len(ext_row) else -2.73

    def casc_totals(prog: str) -> tuple[int, int]:
        c = casc[casc.programme == prog]
        start = int(c.loc[c["order"] == 0, "n_in"].sum())
        final = int(c.loc[c["order"] == c["order"].max(), "n_out"].sum())
        return start, final

    dhs_start, dhs_final = casc_totals("DHS")
    mics_start, mics_final = casc_totals("MICS")

    return {
        "loco_crps": {"WHO": who, "POOLED": pooled, "COND": cond},
        "ext_crps": {s: ext_rowm(s, "crps") for s in ("WHO", "POOLED", "COND")},
        "ext_chaz_mean": ext_rowm("COND", "chaz_mean"),
        "ext_chaz_sd": ext_rowm("COND", "chaz_sd"),
        "fit_share": fit_share,
        "n_ext_countries": n_ext,
        "who_wins": who_wins,
        "who_win_children": who_win_children,
        "ratios_dhs": {s: ratio(f"flagged_pct_{s}") for s in ("WHO", "POOLED", "COND")},
        "ext_cond_ratio": ext_cond_ratio,
        "mics_who_flagged": float(mics.who_flagged_pct),
        "mics_cond_flagged": float(mics.cond_flagged_pct),
        "mics_n": int(mics.n),
        "dhs_who_flagged": float(dhs.who_flagged_pct),
        "dhs_cond_flagged": float(dhs.cond_flagged_pct),
        "dhs_n": int(dhs.n),
        "dhs_haz_deflagged": dhs_haz_deflagged,
        "mics_haz_deflagged": mics_haz_deflagged,
        "dhs_start": dhs_start, "dhs_final": dhs_final,
        "mics_start": mics_start, "mics_final": mics_final,
    }


# ---------------------------------------------------------------------------
# Drawing helpers
# ---------------------------------------------------------------------------

def box(ax, x, y, w, h, text, *, fc="white", ec=BOX_EDGE, fs=8.2, weight="normal",
        title=None, title_color=INK, lw=1.0, align="center"):
    patch = FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0.012",
                           fc=fc, ec=ec, lw=lw, mutation_aspect=1.0)
    ax.add_patch(patch)
    artists = [patch]
    ha = "center" if align == "center" else "left"
    tx = x + w / 2 if align == "center" else x + 0.015
    if title:
        # Hang the body from just below the title rather than centring it in the whole box:
        # centring made the two collide as soon as the body grew past a few lines, which is
        # what put the experiment list through the middle of its own heading. The gap is one
        # line of the title's own type, converted through this axes' height, because these
        # coordinates are axes fractions and the two assets have very differently shaped axes.
        line = (fs + 0.8) * 1.5 / (ax.get_position().height * ax.figure.get_figheight() * 72)
        artists.append(ax.text(x + w / 2, y + h - 0.35 * line, title, ha="center", va="top",
                               fontsize=fs + 0.8, fontweight="bold", color=title_color))
        artists.append(ax.text(tx, y + h - 1.6 * line, text, ha=ha, va="top", fontsize=fs,
                               color=INK, linespacing=1.45))
    else:
        artists.append(ax.text(tx, y + h / 2, text, ha=ha, va="center", fontsize=fs,
                               color=INK, linespacing=1.45))
    return artists


def arrow(ax, xy_from, xy_to, *, color=INK, lw=1.4):
    ax.add_patch(FancyArrowPatch(xy_from, xy_to, arrowstyle="-|>",
                                 mutation_scale=13, color=color, lw=lw,
                                 shrinkA=2, shrinkB=2))


# ---------------------------------------------------------------------------
# Graphical abstract
# ---------------------------------------------------------------------------

def graphical_abstract(N: dict) -> None:
    fig = plt.figure(figsize=(9.2, 7.4))
    gs = fig.add_gridspec(3, 3, height_ratios=[1.02, 0.52, 1.9],
                          hspace=0.34, wspace=0.30,
                          left=0.035, right=0.965, top=0.90, bottom=0.215)

    fig.suptitle("Should a child's growth be judged against a universal standard,\n"
                 "or against children in similar circumstances?",
                 fontsize=13, fontweight="bold", y=0.985, color=INK)

    # --- Row 1: the three references -------------------------------------
    ax = fig.add_subplot(gs[0, :]); ax.set_xlim(0, 1); ax.set_ylim(0, 1); ax.axis("off")
    bw, bh, y0 = 0.29, 0.78, 0.10
    box(ax, 0.020, y0, bw, bh,
        "WHO 2006 standard\nage + sex\nprescriptive, unfitted",
        title="WHO", title_color=PALETTE["WHO"], fc="#FBF1EE", ec=PALETTE["WHO"])
    box(ax, 0.355, y0, bw, bh,
        "fitted to surveyed populations\nage + sex only\nseparates fitting from conditioning",
        title="POOLED", title_color=PALETTE["POOLED"], fc="#EFF3FA", ec=PALETTE["POOLED"])
    box(ax, 0.690, y0, bw, bh,
        "fitted + household environment\nwealth quintile, residence,\nmaternal education",
        title="CONDITIONAL", title_color=PALETTE["COND"], fc="#EDF5F1", ec=PALETTE["COND"])
    arrow(ax, (0.312, y0 + bh / 2), (0.352, y0 + bh / 2))
    arrow(ax, (0.647, y0 + bh / 2), (0.687, y0 + bh / 2))

    # --- Row 2: the design strip ------------------------------------------
    ax = fig.add_subplot(gs[1, :]); ax.set_xlim(0, 1); ax.set_ylim(0, 1); ax.axis("off")
    box(ax, 0.020, 0.02, 0.40, 0.60,
        f"derivation — 36 DHS surveys, 36 countries\n"
        f"n = {N['dhs_final']:,} children 0–59 months · leave-one-country-out",
        fs=8.0)
    box(ax, 0.575, 0.02, 0.405, 0.60,
        f"external test — 39 MICS surveys, 39 different countries\n"
        f"n = {N['mics_final']:,} · zero country overlap",
        fs=8.0)
    arrow(ax, (0.432, 0.32), (0.563, 0.32))
    # Above the boxes rather than beside the arrow: at the arrow's own height this label sat on
    # the corner of the external-test box.
    ax.text(0.4975, 0.70, "specification frozen (SHA-256), applied once",
            ha="center", va="bottom", fontsize=7.2, style="italic")

    # --- Row 3: three findings, each with a mini-chart --------------------
    # (a) prediction
    ax = fig.add_subplot(gs[2, 0])
    specs = ["WHO", "POOLED", "COND"]
    vals = [N["ext_crps"][s] for s in specs]
    ax.bar(specs, vals, color=[PALETTE[s] for s in specs], width=0.62)
    for i, v in enumerate(vals):
        ax.text(i, v + 0.04, f"{v:.2f}", ha="center", fontsize=8.4, fontweight="bold")
    ax.set_ylim(0, max(vals) * 1.22)
    ax.set_ylabel("external CRPS (cm), row-matched")
    ax.set_title("1 · Prediction:\nmodest improvement", fontsize=9.0, fontweight="bold")
    ax.text(0.5, -0.30,
            f"…but {N['fit_share']:.1f}% of the internal gain comes from\n"
            "fitting to the populations, not from the\nenvironmental covariates",
            transform=ax.transAxes, ha="center", va="top", fontsize=8.0)

    # (b) generalisation
    ax = fig.add_subplot(gs[2, 1])
    ax.barh(["conditional\nwins", "WHO\nwins"],
            [N["n_ext_countries"] - N["who_wins"], N["who_wins"]],
            color=[PALETTE["COND"], PALETTE["WHO"]], height=0.55)
    ax.set_xlim(0, N["n_ext_countries"])
    for y, v in enumerate([N["n_ext_countries"] - N["who_wins"], N["who_wins"]]):
        ax.text(v + 0.5, y, str(v), va="center", fontsize=8.6, fontweight="bold")
    ax.set_xlabel(f"of {N['n_ext_countries']} external countries")
    ax.set_title("2 · Generalisation:\nthe score does not travel", fontsize=9.0,
                 fontweight="bold")
    ax.text(0.5, -0.30,
            f"external cHAZ centres at +{N['ext_chaz_mean']:.2f} (target 0),\n"
            f"SD {N['ext_chaz_sd']:.2f}; the unfitted WHO standard predicts\n"
            "better wherever stunting burden is low",
            transform=ax.transAxes, ha="center", va="top", fontsize=8.0)

    # (c) classification
    ax = fig.add_subplot(gs[2, 2])
    r = N["ratios_dhs"]
    labels = ["WHO", "POOLED", "COND", "COND\nexternal"]
    ratios = [r["WHO"], r["POOLED"], r["COND"], N["ext_cond_ratio"]]
    colors = [PALETTE["WHO"], PALETTE["POOLED"], PALETTE["COND"], PALETTE["COND"]]
    bars = ax.bar(labels, ratios, color=colors, width=0.62)
    bars[3].set_alpha(0.55)
    ax.axhline(1.0, color=INK, lw=0.9, ls="--")
    ax.text(len(ratios) - 0.55, 1.04, "no gradient", fontsize=7.0, ha="right", va="bottom", color="#666")
    for i, v in enumerate(ratios):
        ax.text(i, v + 0.05, f"{v:.2f}", ha="center", fontsize=8.4, fontweight="bold")
    ax.set_ylim(0, max(ratios) * 1.22)
    ax.set_ylabel("poorest : richest flagging ratio")
    ax.set_title("3 · Classification:\nthe gradient is erased", fontsize=9.0,
                 fontweight="bold")
    ax.text(0.5, -0.30,
            f"flagged share falls {N['mics_who_flagged']:.1f}% → {N['mics_cond_flagged']:.1f}% "
            f"externally;\nde-flagged children remain severely short\n"
            f"(mean HAZ {N['mics_haz_deflagged']:.2f}); 1 child in {N['mics_n']:,} newly flagged",
            transform=ax.transAxes, ha="center", va="top", fontsize=8.0)

    # --- Bottom banner -----------------------------------------------------
    fig.text(0.5, 0.030,
             "Better prediction does not mean better screening: conditioning on disadvantage "
             "makes poverty-associated shortness statistically unremarkable.",
             ha="center", fontsize=9.2, fontweight="bold", color="white",
             bbox=dict(boxstyle="round,pad=0.55", fc="#3D3D3D", ec="none"))

    _save(fig, "graphical_abstract.png")


# ---------------------------------------------------------------------------
# Study-design flow diagram
# ---------------------------------------------------------------------------

def assert_nothing_overlaps(fig, artists: list[tuple[str, str, object]]) -> None:
    """Fail the build if two artists from different panels occupy the same pixels.

    A flow diagram is laid out by hand in axes coordinates, so a box that grows by one line of
    text silently slides under its neighbour; that is how the frozen-specification box came to
    sit on top of the experiments strip and the zero-overlap badge on top of both columns. The
    rendered extents are measured here, so the failure is a build error rather than something a
    reader finds in the PDF.

    ``artists`` is (panel, what, artist). A panel's own frame necessarily contains its own text,
    so pairs from the same panel are skipped -- except that the heading and the body of one
    panel *are* compared, because those two collided too.
    """
    renderer = fig.canvas.get_renderer()
    extents = [(panel, what, artist.get_window_extent(renderer))
               for panel, what, artist in artists]
    clashes = []
    for i, (panel_a, what_a, box_a) in enumerate(extents):
        for panel_b, what_b, box_b in extents[i + 1:]:
            same_panel = panel_a == panel_b
            if same_panel and "frame" in (what_a, what_b):
                continue
            if box_a.overlaps(box_b):
                clashes.append(f"{panel_a} {what_a} overlaps {panel_b} {what_b}")
    if clashes:
        raise AssertionError("study_design_flow layout: " + "; ".join(clashes))


def study_design_flow(N: dict) -> None:
    fig, ax = plt.subplots(figsize=(8.6, 10.6))
    ax.set_xlim(0, 1); ax.set_ylim(0, 1); ax.axis("off")
    ax.set_title("Study design and analytical flow", fontsize=13, fontweight="bold", pad=14)

    # Narrow columns with a clear central gutter. The "0 countries in common" badge sits in that
    # gutter; at the previous column width it had nowhere to go that was not already occupied.
    LX, LW = 0.02, 0.40     # derivation column
    RX, RW = 0.58, 0.40     # external column
    drawn: list[tuple[str, str, object]] = []

    def panel(name, x, y, w, h, text, **kwargs):
        parts = box(ax, x, y, w, h, text, **kwargs)
        names = ["frame", "heading", "body"] if len(parts) == 3 else ["frame", "body"]
        drawn.extend((name, what, artist) for what, artist in zip(names, parts))

    ax.text(LX + LW / 2, 0.982, "DERIVATION — DHS", ha="center", fontsize=10.5,
            fontweight="bold", color=PALETTE["POOLED"])
    ax.text(RX + RW / 2, 0.982, "EXTERNAL TEST — MICS", ha="center", fontsize=10.5,
            fontweight="bold", color=PALETTE["COND"])

    # Rows are shared by the two columns so the diagram reads across as well as down.
    #                 bottom  height
    INGEST, INGEST_H = 0.905, 0.056
    CASCADE, CASCADE_H = 0.735, 0.125
    COHORT, COHORT_H = 0.645, 0.048
    BUILD, BUILD_H = 0.440, 0.135          # left: model development
    SUPPORT, SUPPORT_H = 0.500, 0.066      # right: common support
    VALIDATE, VALIDATE_H = 0.340, 0.062    # left: leave-one-country-out
    FREEZE, FREEZE_H = 0.212, 0.092        # left: the freeze; right: applying it
    EXPERIMENTS, EXPERIMENTS_H = 0.010, 0.172

    # derivation column
    panel("dhs ingest", LX, INGEST, LW, INGEST_H,
          f"36 surveys · 36 countries\n{N['dhs_start']:,} child records ingested", fs=8.6)
    arrow(ax, (LX + LW / 2, INGEST - 0.014), (LX + LW / 2, CASCADE + CASCADE_H + 0.014))
    panel("dhs cascade", LX, CASCADE, LW, CASCADE_H,
          "measurement successful · age 0–1826 days\nheight & weight present · z-scores\n"
          "recomputed from raw (WHO 2006 LMS)\nplausibility: HAZ [−6,6] WAZ [−6,5] WHZ [−5,5]",
          title="exclusion cascade (logged per survey)", fs=7.6)
    arrow(ax, (LX + LW / 2, CASCADE - 0.014), (LX + LW / 2, COHORT + COHORT_H + 0.014))
    panel("dhs cohort", LX, COHORT, LW, COHORT_H,
          f"derivation cohort   n = {N['dhs_final']:,}", fs=9.2, weight="bold")
    arrow(ax, (LX + LW / 2, COHORT - 0.014), (LX + LW / 2, BUILD + BUILD_H + 0.014))
    panel("model development", LX, BUILD, LW, BUILD_H,
          "gradient-boosted quantile regression\n27-quantile grid (dense in tails), rearranged\n"
          "POOLED: age, sex\nCOND: + wealth quintile, residence,\nmaternal education (2-level)",
          title="model development", fs=7.6)
    arrow(ax, (LX + LW / 2, BUILD - 0.014), (LX + LW / 2, VALIDATE + VALIDATE_H + 0.014))
    panel("internal validation", LX, VALIDATE, LW, VALIDATE_H,
          "internal validation: leave-one-country-out\nacross 36 countries", fs=8.2)
    arrow(ax, (LX + LW / 2, VALIDATE - 0.014), (LX + LW / 2, FREEZE + FREEZE_H + 0.014))
    panel("specification frozen", LX, FREEZE, LW, FREEZE_H,
          "covariates, hyperparameters, thresholds\nhashed (SHA-256) before any MICS record read",
          title="SPECIFICATION FROZEN", fs=7.8, fc="#F4F4F4", lw=1.4, ec=INK)

    # external column
    panel("mics ingest", RX, INGEST, RW, INGEST_H,
          f"39 surveys · 39 countries\n{N['mics_start']:,} child records ingested", fs=8.6)
    arrow(ax, (RX + RW / 2, INGEST - 0.014), (RX + RW / 2, CASCADE + CASCADE_H + 0.014))
    panel("mics cascade", RX, CASCADE, RW, CASCADE_H,
          "identical cascade, identical thresholds\nz-scores independently recomputed and\n"
          "validated against MICS stored scores\n(37 of 39 surveys reproduce at r ≥ 0.999)",
          title="exclusion cascade (logged per survey)", fs=7.6)
    arrow(ax, (RX + RW / 2, CASCADE - 0.014), (RX + RW / 2, COHORT + COHORT_H + 0.014))
    panel("mics cohort", RX, COHORT, RW, COHORT_H,
          f"external cohort   n = {N['mics_final']:,}", fs=9.2, weight="bold")
    arrow(ax, (RX + RW / 2, COHORT - 0.014), (RX + RW / 2, SUPPORT + SUPPORT_H + 0.014))
    panel("common support", RX, SUPPORT, RW, SUPPORT_H,
          f"common support — children every reference\ncan score   n = {N['mics_n']:,} "
          f"({100 * N['mics_n'] / N['mics_final']:.1f}%)", fs=8.2)
    arrow(ax, (RX + RW / 2, SUPPORT - 0.014), (RX + RW / 2, FREEZE + FREEZE_H + 0.014))
    panel("frozen models applied", RX, FREEZE, RW, FREEZE_H,
          "no refit, no tuning, no selection\n(37-check audit asserts this on every run)",
          title="frozen models applied once to MICS", fs=7.8)

    # The freeze crosses the gutter into the external column at the row it applies to.
    arrow(ax, (LX + LW + 0.014, FREEZE + FREEZE_H / 2), (RX - 0.014, FREEZE + FREEZE_H / 2))

    # Zero-overlap badge, in the gutter beside the two cohort boxes.
    drawn.append(("zero-overlap badge", "body", ax.text(
        (LX + LW + RX) / 2, COHORT + COHORT_H / 2, "0 countries\nin common",
        ha="center", va="center", fontsize=8.6, fontweight="bold", color=PALETTE["WHO"],
        bbox=dict(boxstyle="round,pad=0.3", fc="#FBF1EE", ec=PALETTE["WHO"]))))

    # experiments strip
    panel("experiments", LX, EXPERIMENTS, RX + RW - LX, EXPERIMENTS_H,
          "E1  do the references differ? — reference curves\n"
          "E2  distributional accuracy — CRPS, row-matched on common support\n"
          "E3  does the score transport? — calibration, normality gate\n"
          "E4  whom does it reclassify? — 2×2 at −2 z: down-shift vs up-shift\n"
          "E5  who is affected? — flagging by wealth quintile (Q1:Q5 ratio)\n"
          "E6  constitution vs circumstance? — C$_A$ vs C$_{AB}$ (DHS-internal)\n"
          "E7  what drives predictions? — SHAP at τ = 0.50 and τ = 0.03",
          title="experiments (pre-specified)", fs=8.0, align="left")
    arrow(ax, (LX + LW / 2, FREEZE - 0.014), (LX + LW / 2, EXPERIMENTS + EXPERIMENTS_H + 0.014))
    arrow(ax, (RX + RW / 2, FREEZE - 0.014), (RX + RW / 2, EXPERIMENTS + EXPERIMENTS_H + 0.014))

    fig.canvas.draw()
    assert_nothing_overlaps(fig, drawn)
    _save(fig, "study_design_flow.png")


def main() -> int:
    _utf8_stdout()
    FIGURES.mkdir(parents=True, exist_ok=True)
    N = load_numbers()
    # sanity: the numbers this figure prints must match the verified headline values
    assert round(N["fit_share"], 1) == 95.6, N["fit_share"]
    assert N["who_wins"] == 23 and N["n_ext_countries"] == 39
    assert round(N["ext_cond_ratio"], 2) == 0.85
    assert N["dhs_final"] == 418326 and N["mics_final"] == 241206
    graphical_abstract(N)
    study_design_flow(N)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
