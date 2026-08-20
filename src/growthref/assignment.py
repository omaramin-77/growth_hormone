"""The train / external-test assignment rule, kept importable and unit-tested separately from the
script that applies it. A country lands in exactly one programme.
"""

from __future__ import annotations

STALE_YEARS = 8  # DHS "more than 8 years older than its MICS" -> drop DHS, keep MICS


def assign_country(
    has_dhs: bool,
    has_mics: bool,
    dhs_year: int | None,
    mics_year: int | None,
    has_v438: bool,
    *,
    stale_years: int = STALE_YEARS,
) -> tuple[str, str]:
    """Return (assignment, reason) where assignment is 'train' (DHS) or 'external' (MICS).

    Rule:
      * DHS-only            -> train
      * MICS-only           -> external
      * both (overlap):
          - DHS lacks v438 (maternal height)            -> external (keep MICS)
          - DHS more than `stale_years` older than MICS -> external (keep MICS)
          - otherwise                                   -> train (default: DHS)

    `dhs_year=None` in the overlap case (e.g. a non-Gregorian calendar we decline to compare)
    skips the staleness test, so the country defaults to training.
    """
    if has_dhs and not has_mics:
        return "train", "DHS only"
    if has_mics and not has_dhs:
        return "external", "MICS only"
    if not (has_dhs and has_mics):
        return "external", "no survey"  # defensive; should not occur

    # overlap
    if not has_v438:
        return "external", "DHS lacks maternal height (v438)"
    if dhs_year is not None and mics_year is not None and (mics_year - dhs_year) > stale_years:
        return "external", f"DHS >{stale_years}y older than MICS ({mics_year - dhs_year}y)"
    return "train", "default (DHS to training)"
