"""Maps an explicit concept-to-candidate-variable target list across the four MICS files, recording
per survey the variable found, its own label, the source file, the match method and a
confidence.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path

from growthref.metadata import MICS_FILES, read_var_metadata

# Short file tags used in outputs (ch/wm/hh/hl), matching MICS_FILES order.
FILE_TAGS = [f.replace(".sav", "") for f in MICS_FILES]


@dataclass(frozen=True)
class Target:
    """A concept we search each MICS survey for.

    candidates: exact variable names to try, in order of preference.
    files: which MICS file tag(s) the concept should live in (search order).
    label_keywords: fallback whole-token label search when no exact candidate is present;
        a hit here is recorded as match_type='label' with low confidence (needs review).
    domain: grouping for the report (outcome/anthro/maternal/socioeconomic/environment/
        child_family/design/key).
    note: fixed caveat carried into the mapping row (e.g. NCHS-vs-WHO).
    """

    concept: str
    domain: str
    candidates: list[str] = field(default_factory=list)
    files: tuple[str, ...] = ("ch",)
    label_keywords: list[str] = field(default_factory=list)
    note: str = ""


# ---------------------------------------------------------------------------
# The target list. Candidate names are the ones observed in the extracted files;
# unobserved-but-documented alternates (e.g. WAN* maternal anthropometry, HL7A) are
# included so their ABSENCE across all surveys is itself recorded as evidence.
# ---------------------------------------------------------------------------
MICS_TARGETS: list[Target] = [
    # ---- survey keys -----------------------------------------------------
    Target("cluster", "key", ["HH1", "AN1", "WM1", "HH1A"], ("ch", "hh", "wm", "hl")),
    Target("household", "key", ["HH2", "AN2", "WM2"], ("ch", "hh", "wm", "hl")),
    Target("child_line", "key", ["AN3", "UF3", "HF3", "LN"], ("ch",)),
    Target("child_line_hl", "key", ["LN", "HL1"], ("hl",)),
    # ---- core outcome ----------------------------------------------------
    Target("child_age_months", "outcome", ["CAGE", "CAGE_AN", "CAGED"], ("ch",),
           note="derived age in months; AN4/UB2 are age in completed years"),
    Target("child_age_years", "outcome", ["AN4", "UB2"], ("ch",)),
    Target("child_age_days", "outcome", ["CAGED", "CAGED_AN"], ("ch",)),
    Target("child_sex", "outcome", ["HL4"], ("ch",),
           note="sex is carried on the child anthro record via HL4 in MICS"),
    Target("child_height_cm", "outcome", ["AN11"], ("ch",),
           note="child's length OR height; position given by AN12"),
    Target("child_weight_kg", "outcome", ["AN8"], ("ch",)),
    Target("measured_lying_standing", "outcome", ["AN12"], ("ch",)),
    Target("measurement_date_cmc", "outcome", ["CDOI"], ("ch",)),
    Target("dob_cmc", "outcome", ["CDOB"], ("ch",)),
    # ---- anthropometric z-scores + flags ---------------------------------
    Target("haz_who", "anthro", ["HAZ2"], ("ch",),
           note="WHO-2006 HAZ (compare to DHS hw70); HAZ without suffix is NCHS"),
    Target("waz_who", "anthro", ["WAZ2"], ("ch",), note="WHO-2006 WAZ; WAZ is NCHS"),
    Target("whz_who", "anthro", ["WHZ2"], ("ch",), note="WHO-2006 WHZ; WHZ is NCHS"),
    Target("haz_nchs", "anthro", ["HAZ"], ("ch",), note="NCHS reference"),
    Target("waz_nchs", "anthro", ["WAZ"], ("ch",), note="NCHS reference"),
    Target("whz_nchs", "anthro", ["WHZ"], ("ch",), note="NCHS reference"),
    Target("haz_flag", "anthro", ["HAZFLAG"], ("ch",)),
    Target("waz_flag", "anthro", ["WAZFLAG"], ("ch",)),
    Target("whz_flag", "anthro", ["WHZFLAG"], ("ch",)),
    Target("anthro_flag", "anthro", ["FLAG"], ("ch",),
           note="overall anthropometric plausibility flag"),
    # ---- maternal link + anthropometry -----------------------------------
    Target("mother_line_ch", "maternal", ["AN5", "UF4", "HF4"], ("ch",),
           note="mother/caretaker line number on the child record"),
    Target("mother_line_hl", "maternal", ["MLINE", "HL14"], ("hl",),
           note="MLINE / HL14 = natural mother's line number in the household listing"),
    Target("mother_height_cm", "maternal", ["WAN9", "WAN3"], ("wm",),
           note="maternal height — MICS collects it only in surveys running the WM anthro "
                "module; absence is expected and is recorded per survey"),
    Target("mother_weight_kg", "maternal", ["WAN8", "WAN2"], ("wm",),
           note="maternal weight — WM anthropometry module, often absent"),
    Target("mother_measured", "maternal", ["WAN4", "WAN1"], ("wm",)),
    Target("woman_line", "maternal", ["WM3", "LN"], ("wm",)),
    Target("woman_age_years", "maternal", ["WB4", "WAGE"], ("wm",)),
    Target("woman_dob_cmc", "maternal", ["WDOB"], ("wm",)),
    Target("mother_edu_level", "maternal", ["welevel", "melevel"], ("wm", "ch"),
           note="recoded education level; melevel is the mother's edu carried on the child file"),
    Target("mother_edu_detail", "maternal", ["WB6A", "WB4"], ("wm",),
           note="highest level attended (raw)"),
    Target("marital_status", "maternal", ["MSTATUS", "MA6", "MA1"], ("wm",)),
    # ---- socioeconomic ---------------------------------------------------
    Target("wealth_quintile", "socioeconomic", ["windex5"], ("hh", "ch"),
           note="combined (national) wealth quintile; windex5u/r are urban/rural-specific"),
    Target("wealth_decile", "socioeconomic", ["windex10"], ("hh", "ch")),
    Target("wealth_score", "socioeconomic", ["wscore"], ("hh", "ch")),
    Target("hh_head_edu", "socioeconomic", ["helevel"], ("hh",)),
    # ---- environment -----------------------------------------------------
    Target("water_source", "environment", ["WS1"], ("hh",),
           note="main source of drinking water"),
    Target("sanitation_type", "environment", ["WS11"], ("hh",),
           note="type of toilet facility"),
    Target("sanitation_shared", "environment", ["WS15"], ("hh",)),
    Target("sanitation_shared_n", "environment", ["WS17"], ("hh",)),
    Target("urban_rural", "environment", ["HH6"], ("hh", "ch"),
           note="'Area' — urban/rural"),
    Target("region", "environment", ["HH7"], ("hh", "ch"),
           note="'Province' (MICS6) / 'Region' (MICS7) — first-level admin unit"),
    # ---- child / family --------------------------------------------------
    Target("ever_breastfed", "child_family", ["BD2", "MN36"], ("ch", "wm")),
    Target("still_breastfed", "child_family", ["BD3"], ("ch",)),
    Target("size_at_birth", "child_family", ["MN32"], ("wm",),
           note="mother-reported size at birth"),
    Target("birth_weight_kg", "child_family", ["MN34"], ("wm",),
           note="weight at birth (kg); MN33 flags whether weighed"),
    # ---- household listing demographics ----------------------------------
    Target("hl_age", "child_family", ["HL6"], ("hl",)),
    Target("hl_relationship", "child_family", ["HL3"], ("hl",)),
    # ---- survey design ---------------------------------------------------
    Target("weight_child", "design", ["chweight"], ("ch",),
           note="under-5 sample weight — the correct weight for child anthro estimates"),
    Target("weight_woman", "design", ["wmweight"], ("wm",)),
    Target("weight_household", "design", ["hhweight"], ("hh",)),
    Target("stratum", "design", ["stratum"], ("ch", "hh", "wm", "hl")),
    Target("psu", "design", ["PSU"], ("ch", "hh", "wm", "hl")),
]


@dataclass
class Mapping:
    """One resolved (survey, concept) mapping row."""

    survey: str
    round: str
    concept: str
    domain: str
    variable: str          # "" if unresolved
    label: str
    source_file: str       # ch/wm/hh/hl, or ""
    match_type: str        # exact | label | absent
    confidence: str        # high | medium | low | none
    note: str
    ambiguity: str = ""


def _read_survey_meta(survey_dir: Path) -> tuple[dict[str, tuple[set[str], dict[str, str]]],
                                                  list[dict]]:
    """Return {file_tag: (names, name->label)} and a list of read failures for one MICS survey."""
    meta: dict[str, tuple[set[str], dict[str, str]]] = {}
    failures: list[dict] = []
    for tag, fname in zip(FILE_TAGS, MICS_FILES):
        fpath = survey_dir / fname
        if not fpath.exists():
            failures.append({"survey": survey_dir.name, "file": fname, "reason": "missing"})
            continue
        try:
            names, labels = read_var_metadata(fpath)
            meta[tag] = (names, labels)
        except Exception as exc:  # noqa: BLE001 - surfaced, never silently dropped
            failures.append({"survey": survey_dir.name, "file": fname, "reason": str(exc)})
    return meta, failures


def _resolve_one(target: Target,
                 meta: dict[str, tuple[set[str], dict[str, str]]]) -> tuple[str, str, str, str, str, str]:
    """Resolve a single target against one survey's metadata.

    Returns (variable, label, source_file, match_type, confidence, ambiguity).
    Preference: an exact candidate hit (searched over target.files in order, candidates in
    order) beats a label-keyword hit. Records an ambiguity note when the same exact candidate
    appears in more than one of the searched files, or when several candidates are present.
    """
    files_to_search = [t for t in target.files if t in meta]

    # 1) exact candidate match, candidates in preference order, files in preference order.
    exact_hits: list[tuple[str, str]] = []  # (var, file_tag)
    for cand in target.candidates:
        for tag in files_to_search:
            names, _ = meta[tag]
            if cand in names:
                exact_hits.append((cand, tag))
    if exact_hits:
        var, tag = exact_hits[0]
        _, labels = meta[tag]
        others = [f"{v}@{t}" for v, t in exact_hits[1:]]
        ambiguity = ("also present: " + ", ".join(others)) if others else ""
        return var, labels.get(var, ""), tag, "exact", "high", ambiguity

    # 2) label-keyword fallback (whole-token), low confidence, flagged for review.
    if target.label_keywords:
        for tag in files_to_search or list(meta):
            names, labels = meta[tag]
            for var in sorted(names):
                lab = labels.get(var, "") or ""
                low = lab.lower()
                if any(kw.lower() in low for kw in target.label_keywords):
                    return var, lab, tag, "label", "low", "label-keyword match — verify"

    return "", "", "", "absent", "none", ""


def map_survey(survey_dir: Path, round_label: str) -> tuple[list[Mapping], list[dict]]:
    """Resolve every target for one MICS survey folder. Returns (mappings, read failures)."""
    meta, failures = _read_survey_meta(survey_dir)
    rows: list[Mapping] = []
    for target in MICS_TARGETS:
        var, label, src, mtype, conf, ambig = _resolve_one(target, meta)
        rows.append(Mapping(
            survey=survey_dir.name, round=round_label, concept=target.concept,
            domain=target.domain, variable=var, label=label, source_file=src,
            match_type=mtype, confidence=conf, note=target.note, ambiguity=ambig,
        ))
    return rows, failures
