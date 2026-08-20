"""Birth order reconstructed from the MICS birth history. The MICS brthord variable is labelled
Birth order but its own value labels make it a four-category band, so it is not comparable with
the DHS integer rank bord.
"""

from __future__ import annotations

import numpy as np
import pandas as pd


class BandParseError(ValueError):
    """Raised when a survey's ``brthord`` value labels are not a parseable band scheme."""


def parse_bands(value_labels: dict) -> dict[int, tuple[int, float]]:
    """Parse ``{1: '1', 2: '2-3', 3: '4-6', 4: '7+'}`` into ``{code: (lo, hi)}``.

    Read from the survey's **own** value labels rather than hard-coded (HARD RULE 1), so a survey
    that bands birth order differently is caught rather than forced into the expected scheme.
    ``hi`` is ``inf`` for an open-ended top band.
    """
    bands: dict[int, tuple[int, float]] = {}
    for code, label in value_labels.items():
        text = str(label).strip()
        try:
            if text.endswith("+"):
                bands[int(code)] = (int(text[:-1]), float("inf"))
            elif "-" in text:
                lo, hi = text.split("-", 1)
                bands[int(code)] = (int(lo), float(int(hi)))
            else:
                value = int(text)
                bands[int(code)] = (value, float(value))
        except ValueError as exc:
            raise BandParseError(
                f"brthord label {label!r} (code {code}) is not a parseable band"
            ) from exc
    if not bands:
        raise BandParseError("brthord carries no value labels")
    return bands


def derive_birth_order(bh: pd.DataFrame, woman_key: str = "WM3") -> pd.Series:
    """Integer birth order: the within-mother rank of each birth by date of birth.

    Parameters
    ----------
    bh
        A birth-history frame carrying ``HH1``, ``HH2``, ``BH4C`` (date of birth, century-month
        code) and the woman's line number, optionally ``BHLN`` (birth-history line number).
    woman_key
        Column holding the woman's line number. ``LN`` and ``WM3`` are the same value in every
        survey inspected, but the caller resolves which exists rather than assuming.

    Notes
    -----
    Twins share a century-month date of birth. Ties are broken by ``BHLN`` so twins take
    consecutive ranks in the order the history itself records them, matching how MICS's own
    ``brthord`` bands them. A birth with **no** date of birth is left NA — it is not ranked and no
    position is invented for it.

    Returns a Series aligned to ``bh.index``.
    """
    required = {"HH1", "HH2", "BH4C", woman_key}
    missing = required - set(bh.columns)
    if missing:
        raise KeyError(f"birth history lacks {sorted(missing)}; cannot derive birth order")

    tiebreak = bh["BHLN"] if "BHLN" in bh.columns else bh["BH4C"]
    frame = pd.DataFrame({
        "hh1": bh["HH1"],
        "hh2": bh["HH2"],
        "woman": bh[woman_key],
        "dob": pd.to_numeric(bh["BH4C"], errors="coerce"),
        "tiebreak": pd.to_numeric(tiebreak, errors="coerce"),
    }, index=bh.index)

    ranked = pd.Series(np.nan, index=bh.index, dtype=float)
    dated = frame["dob"].notna()
    if dated.any():
        ordered = frame.loc[dated].sort_values(["hh1", "hh2", "woman", "dob", "tiebreak"])
        ranked.loc[ordered.index] = ordered.groupby(["hh1", "hh2", "woman"]).cumcount() + 1
    return ranked


def band_containment(brthord: pd.Series, derived: pd.Series,
                     bands: dict[int, tuple[int, float]]) -> tuple[float, int]:
    """Share of births whose derived rank falls inside the survey's own ``brthord`` band.

    Returns ``(rate, n_compared)``. Births missing either the band or the derived rank are
    excluded from the comparison and counted out — never assumed to agree.
    """
    code = pd.to_numeric(brthord, errors="coerce")
    comparable = code.notna() & derived.notna()
    if not comparable.any():
        return float("nan"), 0
    lo = code[comparable].map(lambda c: bands.get(int(c), (np.nan, np.nan))[0])
    hi = code[comparable].map(lambda c: bands.get(int(c), (np.nan, np.nan))[1])
    inside = (derived[comparable] >= lo) & (derived[comparable] <= hi)
    return float(inside.mean()), int(comparable.sum())


def child_birth_order(bh: pd.DataFrame, derived: pd.Series,
                      child_line_col: str) -> tuple[pd.DataFrame, int, int]:
    """Birth order keyed for merging onto the child file.

    ``BH8`` is the child's line number in the household roster and is filled only for a child who
    is alive and living with the respondent; anything not a positive line number means "not in
    this household", not "line 0".

    Rows whose ``(cluster, household, child line)`` key is **not unique** are dropped entirely
    rather than resolved by keeping the first: two birth-history rows claiming the same household
    line cannot both be that child, and choosing one would invent a fact. Those children simply
    receive no birth order.

    Returns ``(frame, n_linkable, n_ambiguous_dropped)`` where ``frame`` has columns
    ``HH1``, ``HH2``, ``<child_line_col>``, ``birth_order``.
    """
    line = pd.to_numeric(bh["BH8"], errors="coerce")
    linkable = line.notna() & (line > 0)
    n_linkable = int(linkable.sum())

    frame = pd.DataFrame({
        "HH1": bh.loc[linkable, "HH1"],
        "HH2": bh.loc[linkable, "HH2"],
        child_line_col: line[linkable],
        "birth_order": derived.loc[linkable],
    })
    key = ["HH1", "HH2", child_line_col]
    ambiguous = frame.duplicated(subset=key, keep=False)
    n_ambiguous = int(ambiguous.sum())
    return frame.loc[~ambiguous].reset_index(drop=True), n_linkable, n_ambiguous
