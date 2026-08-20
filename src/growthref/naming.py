"""Parses DHS filenames and MICS distribution-folder names into country, recode type, version,
format, round and year. Nothing here decodes the meaning, units or decimals of a survey
variable.
"""

from __future__ import annotations

import re
import urllib.parse
from dataclasses import dataclass
from pathlib import Path

# ---------------------------------------------------------------------------
# DHS two-letter dataset country code -> (display name, ISO 3166-1 alpha-3).
# DHS codes are their OWN table and are not ISO: e.g. IA=India, KK=Kazakhstan,
# KY=Kyrgyz Republic, DR=Dominican Republic. Only the codes present in this
# project's URL list are included; anything else resolves to UNKNOWN and is surfaced.
# ---------------------------------------------------------------------------
DHS_COUNTRY: dict[str, tuple[str, str]] = {
    "AM": ("Armenia", "ARM"),
    "BD": ("Bangladesh", "BGD"),
    "BJ": ("Benin", "BEN"),
    "BO": ("Bolivia", "BOL"),
    "BF": ("Burkina Faso", "BFA"),
    "KH": ("Cambodia", "KHM"),
    "CM": ("Cameroon", "CMR"),
    "CO": ("Colombia", "COL"),
    "DR": ("Dominican Republic", "DOM"),
    "EG": ("Egypt", "EGY"),
    "ET": ("Ethiopia", "ETH"),
    "GH": ("Ghana", "GHA"),
    "GU": ("Guatemala", "GTM"),
    "GN": ("Guinea", "GIN"),
    "HT": ("Haiti", "HTI"),
    "HN": ("Honduras", "HND"),
    "IA": ("India", "IND"),
    "ID": ("Indonesia", "IDN"),
    "JO": ("Jordan", "JOR"),
    "KK": ("Kazakhstan", "KAZ"),
    "KE": ("Kenya", "KEN"),
    "KY": ("Kyrgyz Republic", "KGZ"),
    "MD": ("Madagascar", "MDG"),
    "MW": ("Malawi", "MWI"),
    "ML": ("Mali", "MLI"),
    "MA": ("Morocco", "MAR"),
    "MZ": ("Mozambique", "MOZ"),
    "MM": ("Myanmar", "MMR"),
    "NP": ("Nepal", "NPL"),
    "NG": ("Nigeria", "NGA"),
    "PK": ("Pakistan", "PAK"),
    "PG": ("Papua New Guinea", "PNG"),
    "PE": ("Peru", "PER"),
    "PH": ("Philippines", "PHL"),
    "RW": ("Rwanda", "RWA"),
    "SN": ("Senegal", "SEN"),
    "SL": ("Sierra Leone", "SLE"),
    "TJ": ("Tajikistan", "TJK"),
    "TZ": ("Tanzania", "TZA"),
    "TL": ("Timor-Leste", "TLS"),
    "TR": ("Turkey", "TUR"),
    "ZM": ("Zambia", "ZMB"),
    "ZW": ("Zimbabwe", "ZWE"),
}

# ---------------------------------------------------------------------------
# DHS recode type (the YY field). Short human labels for the catalogue only.
# The KR/IR/HW recodes are the ones this project extracts (see scripts/00_extract.py).
# ---------------------------------------------------------------------------
RECODE_LABELS: dict[str, str] = {
    "KR": "Children's Recode (kids)",
    "IR": "Individual Recode (women)",
    "BR": "Births Recode",
    "MR": "Men's Recode",
    "HR": "Household Recode",
    "PR": "Household Member (person) Recode",
    "CR": "Couples' Recode",
    "HW": "Height/Weight (WHO/NCHS anthropometry scores)",
    "WI": "Wealth Index",
    "SQ": "Supplemental / survey-specific",
    "VA": "Verbal Autopsy",
}

# ---------------------------------------------------------------------------
# DHS file format code (the FF field). This project requested Stata (DT) throughout.
# ---------------------------------------------------------------------------
FORMAT_LABELS: dict[str, str] = {
    "DT": "Stata",
    "FL": "Flat (fixed-width ASCII)",
    "SV": "SPSS",
    "SD": "SAS",
    "SS": "SPSS (alt)",
}

# ---------------------------------------------------------------------------
# ISO3 -> region, for the "surveys per region" summary. Covers the union of DHS
# and MICS countries present in data/raw. Coarse groupings for a sanity overview.
# ---------------------------------------------------------------------------
REGION: dict[str, str] = {
    # Sub-Saharan Africa
    **{c: "Sub-Saharan Africa" for c in (
        "BEN", "BFA", "CAF", "CMR", "COD", "COM", "ETH", "GHA", "GIN", "GMB",
        "GNB", "KEN", "LSO", "MDG", "MLI", "MOZ", "MWI", "NGA", "RWA", "SEN",
        "SLE", "STP", "SWZ", "TCD", "TGO", "TZA", "ZMB", "ZWE",
    )},
    # North Africa & West Asia
    **{c: "North Africa & West Asia" for c in (
        "DZA", "EGY", "IRQ", "JOR", "MAR", "PSE", "QAT", "TUN", "YEM",
    )},
    # Europe & Central Asia (incl. South Caucasus and Western Balkans)
    **{c: "Europe & Central Asia" for c in (
        "ARM", "AZE", "BLR", "GEO", "KAZ", "KGZ", "MKD", "MNE", "SRB", "TJK",
        "TKM", "TUR", "UZB", "XKX",
    )},
    # South & Southeast Asia
    **{c: "South & Southeast Asia" for c in (
        "AFG", "BGD", "IDN", "IND", "KHM", "LAO", "MMR", "NPL", "PAK", "PHL",
        "THA", "TLS", "VNM",
    )},
    # East Asia
    "MNG": "East Asia",
    # Latin America & Caribbean
    **{c: "Latin America & Caribbean" for c in (
        "ARG", "BOL", "COL", "CRI", "CUB", "DOM", "GTM", "GUY", "HND", "HTI",
        "JAM", "PER", "SUR", "TCA", "TTO",
    )},
    # Oceania
    **{c: "Oceania" for c in (
        "FJI", "KIR", "NRU", "PNG", "TON", "TUV", "VUT", "WSM",
    )},
}

UNKNOWN = "UNKNOWN"


@dataclass(frozen=True)
class DhsName:
    """Parsed DHS dataset filename (``XXYYVVFF.zip``)."""

    filename: str
    country_code: str
    country_name: str
    country_iso3: str
    recode_type: str
    version: str
    format: str
    region: str
    ok: bool
    note: str = ""

    @property
    def survey_stem(self) -> str:
        """Identifier for the *survey* a file belongs to: country code + version."""
        return f"{self.country_code}{self.version}"


@dataclass(frozen=True)
class MicsName:
    """Parsed MICS distribution folder (``ISO3_YEAR_MICSn_v01_M``)."""

    folder: str
    country_iso3: str
    round: str
    year: int | None
    region: str
    subpopulation: str
    ok: bool
    note: str = ""


_DHS_STEM_RE = re.compile(r"^([A-Za-z]{2})([A-Za-z]{2})([A-Za-z0-9]{2})([A-Za-z]{2})$")
_MICS_RE = re.compile(
    r"^(?P<iso3>[A-Z]{3})(?:\((?P<sub>[^)]*)\))?_(?P<year>\d{4})_(?P<round>MICS\d)_.*$"
)

# A MICS *survey* distribution folder ends in ``_v0N_M`` (e.g. ``AFG_2022_MICS6_v01_M``);
# this trailing marker separates it from the nested ``..._Datasets`` folder inside it.
MICS_SURVEY_DIR_RE = re.compile(r"MICS\d.*_v\d+_M$")


def parse_dhs_filename(name: str) -> DhsName:
    """Parse a DHS dataset filename such as ``AMBR72DT.zip``.

    XX=country_code, YY=recode_type, VV=version/phase, FF=format. Unknown country
    codes resolve to UNKNOWN (surfaced, never guessed); a stem that does not match the
    8-character convention returns ``ok=False`` with a note.
    """
    filename = name
    stem = re.sub(r"\.(zip|ZIP)$", "", name.strip())
    m = _DHS_STEM_RE.match(stem)
    if not m:
        return DhsName(
            filename=filename,
            country_code=stem[:2].upper() if len(stem) >= 2 else "",
            country_name=UNKNOWN,
            country_iso3=UNKNOWN,
            recode_type=stem[2:4].upper() if len(stem) >= 4 else "",
            version=stem[4:6].upper() if len(stem) >= 6 else "",
            format=stem[6:8].upper() if len(stem) >= 8 else "",
            region=UNKNOWN,
            ok=False,
            note=f"filename stem {stem!r} does not match XXYYVVFF (len={len(stem)})",
        )
    cc, recode, version, fmt = (g.upper() for g in m.groups())
    name_iso3 = DHS_COUNTRY.get(cc)
    if name_iso3 is None:
        country_name, iso3, region = UNKNOWN, UNKNOWN, UNKNOWN
        note = f"country code {cc!r} not in DHS_COUNTRY table"
        ok = False
    else:
        country_name, iso3 = name_iso3
        region = REGION.get(iso3, UNKNOWN)
        note = "" if region != UNKNOWN else f"ISO3 {iso3!r} not in REGION map"
        ok = True
    return DhsName(
        filename=filename,
        country_code=cc,
        country_name=country_name,
        country_iso3=iso3,
        recode_type=recode,
        version=version,
        format=fmt,
        region=region,
        ok=ok,
        note=note,
    )


def parse_mics_folder(name: str) -> MicsName:
    """Parse a MICS distribution folder name such as ``AFG_2022_MICS6_v01_M``.

    Clean national surveys parse with ``ok=True``. Subnational / special-population
    subsets carry a parenthetical (e.g. ``PAK(Balochistan)``, ``XKX(Roma, Ashkali,
    and Egyptian Communities)``): these parse but are flagged ``ok=False`` with a note,
    because they are not comparable national datasets and need manual resolution.
    Anything that does not match the pattern at all returns ``ok=False``.
    """
    folder = name.rstrip("/")
    m = _MICS_RE.match(folder)
    if not m:
        lead = re.match(r"^([A-Za-z]{3})", folder)
        iso3 = lead.group(1).upper() if lead else UNKNOWN
        return MicsName(
            folder=folder,
            country_iso3=iso3,
            round="",
            year=None,
            region=REGION.get(iso3, UNKNOWN),
            subpopulation="",
            ok=False,
            note=f"folder name {folder!r} does not match ISO3_YEAR_MICSn_v01_M",
        )
    iso3 = m.group("iso3")
    sub = m.group("sub") or ""
    year = int(m.group("year"))
    rnd = m.group("round")
    region = REGION.get(iso3, UNKNOWN)
    notes: list[str] = []
    ok = True
    if sub:
        ok = False
        notes.append(f"special-population/subnational subset: {sub}")
    if region == UNKNOWN:
        notes.append(f"ISO3 {iso3!r} not in REGION map")
    return MicsName(
        folder=folder,
        country_iso3=iso3,
        round=rnd,
        year=year,
        region=region,
        subpopulation=sub,
        ok=ok,
        note="; ".join(notes),
    )


def load_dhs_survey_ids(raw_dir: Path) -> dict[str, str]:
    """Map DHS filename (UPPER) -> surv_id, parsed from ``urlslist*.txt`` under ``raw_dir``.

    ``surv_id`` is DHS's authoritative survey identifier. It groups all recodes of one survey
    together even when an ancillary file (HW, MR, WI) carries a different version digit than
    that survey's KR/IR — which a filename-stem grouping would split apart.
    """
    mapping: dict[str, str] = {}
    for txt in Path(raw_dir).glob("urlslist*.txt"):
        for line in txt.read_text().splitlines():
            q = urllib.parse.parse_qs(urllib.parse.urlparse(line.strip()).query)
            fn = q.get("Filename", [None])[0]
            sid = q.get("surv_id", [None])[0]
            if fn and sid:
                mapping[fn.upper()] = sid
    return mapping


def dhs_region(country_code: str) -> str:
    """Region for a DHS two-letter country code, or UNKNOWN."""
    name_iso3 = DHS_COUNTRY.get(country_code.upper())
    if name_iso3 is None:
        return UNKNOWN
    return REGION.get(name_iso3[1], UNKNOWN)
