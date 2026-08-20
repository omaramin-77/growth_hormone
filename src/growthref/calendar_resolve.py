"""Resolves the Gregorian survey year for DHS surveys that record dates in a national calendar,
carrying the raw reported year, the calendar system, the conversion source and a confidence.
Anything not resolvable from the file's own variables or a cited source is left unresolved.
"""

from __future__ import annotations

import math
from dataclasses import dataclass

# ---------------------------------------------------------------------------
# Documented, cited conversions for surveys whose v007/v008 are in a national calendar.
# Keyed by DHS survey stem. Each entry is a fixed documented fact with its source.
# ---------------------------------------------------------------------------
DOCUMENTED_CONVERSIONS: dict[str, dict] = {
    # Nepal DHS 2022: the recode stores dates in Bikram Sambat (v007 median 2078 BS, v006 month
    # ~10 -> ~Jan 2022). Documented Gregorian survey year = 2022.
    # Source: Nepal DHS 2022 Final Report (FR379) / World Bank microdata catalog "Nepal DHS 2022";
    # main fieldwork began 5 January 2022 (Gregorian) and ran to mid-2022.
    "NP82": {
        "calendar_system": "Bikram Sambat",
        "gregorian_year": 2022,
        "conversion_source": "Nepal DHS 2022 Final Report (FR379); fieldwork began 5 Jan 2022 "
                             "(dhsprogram.com; worldbank microdata catalog 5910)",
        "conversion_confidence": "high",
    },
}


@dataclass(frozen=True)
class YearResolution:
    survey: str
    raw_reported_year: int | None   # v007 median, in the survey's OWN calendar (never overwritten)
    v008_median: float | None
    cmc_year_gregorian_assumption: int | None  # 1900 + floor((v008-1)/12), Gregorian assumption
    calendar_system: str            # "Gregorian" | "Bikram Sambat" | ... | "UNRESOLVED"
    gregorian_year: int | None      # the resolved survey year in Gregorian, or None
    conversion_source: str
    conversion_confidence: str      # high | medium | low
    note: str = ""


def _cmc_to_year(cmc: float | None) -> int | None:
    if cmc is None or (isinstance(cmc, float) and math.isnan(cmc)):
        return None
    return int(math.floor((cmc - 1) / 12) + 1900)


def resolve_year(
    survey: str,
    v007_median: float | None,
    v008_median: float | None,
    *,
    year_min: int,
    year_max: int,
) -> YearResolution:
    """Resolve one survey's Gregorian year with full provenance; never overwrite the raw year."""
    raw_stored = None if v007_median is None or (isinstance(v007_median, float) and math.isnan(v007_median)) \
        else int(round(v007_median))
    # Older DHS store v007 as a 2-digit year (e.g. 99 = 1999). Normalise a COPY for comparison; the
    # as-stored raw_reported_year is preserved and never overwritten.
    raw = raw_stored
    two_digit_note = ""
    if raw is not None and 0 <= raw < 100:
        raw = raw + (1900 if raw >= 30 else 2000)
        two_digit_note = f"; v007 stored 2-digit ({raw_stored}) -> {raw}"
    cmc_year = _cmc_to_year(v008_median)

    # 1) Explicit documented conversion (cited).
    if survey in DOCUMENTED_CONVERSIONS:
        d = DOCUMENTED_CONVERSIONS[survey]
        return YearResolution(
            survey=survey, raw_reported_year=raw_stored, v008_median=v008_median,
            cmc_year_gregorian_assumption=cmc_year, calendar_system=d["calendar_system"],
            gregorian_year=d["gregorian_year"], conversion_source=d["conversion_source"],
            conversion_confidence=d["conversion_confidence"],
            note=f"raw v007={raw} in {d['calendar_system']}; converted via documented source",
        )

    # 2) File-native Gregorian: v007 (and cmc) sit in the plausible Gregorian window and agree.
    raw_ok = raw is not None and year_min <= raw <= year_max
    cmc_ok = cmc_year is not None and year_min <= cmc_year <= year_max
    if raw_ok and cmc_ok and abs(raw - cmc_year) <= 1:
        return YearResolution(
            survey=survey, raw_reported_year=raw_stored, v008_median=v008_median,
            cmc_year_gregorian_assumption=cmc_year, calendar_system="Gregorian",
            gregorian_year=cmc_year, conversion_source="file v007/v008 (Gregorian, self-dating)",
            conversion_confidence="high",
            note="v007 year-of-interview and v008 CMC agree within the Gregorian window" + two_digit_note,
        )
    # 2b) Only cmc available and plausible (no v007) -> Gregorian, medium confidence.
    if cmc_ok and raw is None:
        return YearResolution(
            survey=survey, raw_reported_year=None, v008_median=v008_median,
            cmc_year_gregorian_assumption=cmc_year, calendar_system="Gregorian",
            gregorian_year=cmc_year, conversion_source="file v008 CMC (Gregorian assumption)",
            conversion_confidence="medium", note="v007 unavailable; cmc within Gregorian window",
        )

    # 3) Unresolvable without a documented conversion.
    return YearResolution(
        survey=survey, raw_reported_year=raw_stored, v008_median=v008_median,
        cmc_year_gregorian_assumption=cmc_year, calendar_system="UNRESOLVED",
        gregorian_year=None, conversion_source="",
        conversion_confidence="low",
        note=(f"raw v007={raw}, cmc-year(Gregorian assumption)={cmc_year} outside window "
              f"[{year_min},{year_max}] or disagree; national-calendar conversion undocumented — "
              f"REQUIRES a cited source before the year is authoritative"),
    )
