"""Reads variable names and labels from DHS .dta and MICS .sav files without loading any data rows."""

from __future__ import annotations

import re
from pathlib import Path

import pyreadstat

from growthref.naming import parse_dhs_filename

# ---------------------------------------------------------------------------
# Target variable lists (Phase 0.5b). These are the variables whose presence we
# check per survey; their MEANING/units/decimals are NOT decided here — that is
# sourced from the DHS-8 Guide / codebooks in Phase 0.5c (docs/variable_notes.md).
# ---------------------------------------------------------------------------
DHS_KR_VARS: list[str] = [
    "hw1", "b19", "b4", "hw2", "hw3", "hw13", "hw15", "hw70", "hw71", "hw72",
    "bord", "m18", "m19", "m4", "m5", "v001", "v002", "v003", "v005", "v021",
    "v022", "v023",
]
DHS_IR_VARS: list[str] = [
    "v437", "v438", "v106", "v133", "v190", "v190a", "v024", "v025", "v212",
    "v113", "v116", "v001", "v002", "v003",
]

# MICS: variables are discovered by label keyword rather than by fixed name.
MICS_KEYWORDS: list[str] = ["height", "length", "weight", "age", "anthro"]
MICS_KEYS: list[str] = ["HH1", "HH2", "LN"]

# The four MICS files the concept mapper searches (mics_map.py resolves every concept from
# these). Changing this list changes outputs/manifests/mics_name_mapping.csv.
MICS_FILES: list[str] = ["ch.sav", "wm.sav", "hh.sav", "hl.sav"]

# The files extraction retains. A superset of MICS_FILES: ``bh.sav`` (the woman's birth history)
# is needed to derive the pre-registered ``birth_order`` covariate, which none of the four
# mapping files carries — see docs/DEVIATIONS.md D10. It is kept for extraction but deliberately
# NOT added to MICS_FILES, so the existing concept mapping is unchanged.
MICS_EXTRACT_FILES: list[str] = [*MICS_FILES, "bh.sav"]

# "age" as a whole word only, so it does not match coverage / percentage / message.
_AGE_RE = re.compile(r"\bage\b", re.IGNORECASE)


# Fallback encodings tried when a file's declared encoding fails (e.g. some MICS .sav files
# carry non-UTF-8 label bytes). Order: let pyreadstat auto-detect first, then common 8-bit
# codepages. This only affects label text decoding, not which variables exist.
_ENCODING_FALLBACKS = [None, "latin1", "cp1252", "utf-8"]


def classify_extraction(in_archive: bool, extracted: bool) -> str:
    """Classify one target file's extraction outcome.

    The distinction this encodes is the one docs/DEVIATIONS.md D10 turned on: a file we do not
    have because the raw archive never contained it is a **data limitation**, while a file the
    archive offered and we still do not have is a **pipeline bug**. Conflating the two is how a
    fixable extraction gap gets written up as an immutable fact about the data.
    """
    if extracted:
        return "EXTRACTED"
    if not in_archive:
        return "ABSENT_FROM_ARCHIVE"
    return "EXTRACTION_FAILED"


def read_full_metadata(path: str | Path):
    """Return the whole pyreadstat metadata object, retrying across fallback encodings.

    :func:`read_var_metadata` returns only names and labels; callers that need
    ``variable_value_labels`` (to decode a categorical from the survey's *own* codebook, as
    HARD RULE 1 requires) need the full object. Some MICS ``.sav`` files carry label bytes that
    are not valid in the declared encoding, so the same fallback ladder is used here.
    """
    path = Path(path)
    suffix = path.suffix.lower()
    if suffix == ".dta":
        reader = pyreadstat.read_dta
    elif suffix == ".sav":
        reader = pyreadstat.read_sav
    else:
        raise ValueError(f"unsupported metadata file type: {path.name}")

    last_exc: Exception | None = None
    for enc in _ENCODING_FALLBACKS:
        try:
            kwargs = {"metadataonly": True}
            if enc is not None:
                kwargs["encoding"] = enc
            _, meta = reader(str(path), **kwargs)
            return meta
        except Exception as exc:  # noqa: BLE001 - try the next encoding
            last_exc = exc
    raise last_exc  # type: ignore[misc]


def read_data(path: str | Path, usecols: list[str] | None = None):
    """Read data rows from a .dta/.sav, retrying across fallback encodings.

    The metadata readers already tolerate files whose label bytes are invalid in the declared
    encoding; the *data* readers need the same ladder, because some MICS ``.sav`` files carry
    such bytes in string columns too (MNG_2018 is one). Without this the survey fails to load
    for a reason that has nothing to do with its contents.
    """
    path = Path(path)
    suffix = path.suffix.lower()
    if suffix == ".dta":
        reader = pyreadstat.read_dta
    elif suffix == ".sav":
        reader = pyreadstat.read_sav
    else:
        raise ValueError(f"unsupported data file type: {path.name}")

    last_exc: Exception | None = None
    for enc in _ENCODING_FALLBACKS:
        try:
            kwargs: dict = {}
            if usecols is not None:
                kwargs["usecols"] = usecols
            if enc is not None:
                kwargs["encoding"] = enc
            df, _meta = reader(str(path), **kwargs)
            return df
        except Exception as exc:  # noqa: BLE001 - try the next encoding
            last_exc = exc
    raise last_exc  # type: ignore[misc]


def read_var_metadata(path: str | Path) -> tuple[set[str], dict[str, str]]:
    """Return (variable names, name->label) for a .dta or .sav file, no data rows loaded.

    Retries with fallback encodings if the default read fails on undecodable label bytes.
    Raises the last pyreadstat error if every attempt fails; callers decide whether to skip.
    """
    path = Path(path)
    suffix = path.suffix.lower()
    if suffix == ".dta":
        reader = pyreadstat.read_dta
    elif suffix == ".sav":
        reader = pyreadstat.read_sav
    else:
        raise ValueError(f"unsupported metadata file type: {path.name}")

    last_exc: Exception | None = None
    for enc in _ENCODING_FALLBACKS:
        try:
            kwargs = {"metadataonly": True}
            if enc is not None:
                kwargs["encoding"] = enc
            _, meta = reader(str(path), **kwargs)
            labels = dict(meta.column_names_to_labels or {})
            return set(meta.column_names), labels
        except Exception as exc:  # noqa: BLE001 - try the next encoding
            last_exc = exc
    raise last_exc  # type: ignore[misc]


def read_value_labels(path: str | Path) -> tuple[dict[str, str], dict[str, dict]]:
    """Return (name->variable label, name->{code: value label}) for a .dta/.sav file.

    Used by the Phase 0.5c evidence extractor to read code meanings (e.g. hw13) straight from
    each survey's own embedded codebook. Same encoding-fallback behaviour as read_var_metadata.
    """
    path = Path(path)
    suffix = path.suffix.lower()
    if suffix == ".dta":
        reader = pyreadstat.read_dta
    elif suffix == ".sav":
        reader = pyreadstat.read_sav
    else:
        raise ValueError(f"unsupported metadata file type: {path.name}")

    last_exc: Exception | None = None
    for enc in _ENCODING_FALLBACKS:
        try:
            kwargs = {"metadataonly": True}
            if enc is not None:
                kwargs["encoding"] = enc
            _, meta = reader(str(path), **kwargs)
            return dict(meta.column_names_to_labels or {}), dict(meta.variable_value_labels or {})
        except Exception as exc:  # noqa: BLE001
            last_exc = exc
    raise last_exc  # type: ignore[misc]


def find_recode_file(survey_dir: str | Path, recode: str) -> Path | None:
    """Find the .dta in a DHS survey folder whose recode type matches (e.g. 'KR', 'IR').

    Identifies the recode by parsing the internal filename stem (e.g. ``AMKR72FL``) rather
    than substring matching, which would be ambiguous. Returns None if not present.
    """
    survey_dir = Path(survey_dir)
    recode = recode.upper()
    for p in sorted(survey_dir.glob("*")):
        if p.suffix.lower() != ".dta":
            continue
        parsed = parse_dhs_filename(p.name)
        if parsed.recode_type == recode:
            return p
    return None


def label_matches(label: str | None, keywords: list[str] = MICS_KEYWORDS) -> str | None:
    """Return the first keyword the label mentions, else None.

    'age' matches as a whole word only; the others match as substrings (so 'anthro' catches
    'anthropometric'/'anthropometry').
    """
    if not label:
        return None
    low = label.lower()
    for kw in keywords:
        if kw == "age":
            if _AGE_RE.search(label):
                return "age"
        elif kw in low:
            return kw
    return None
