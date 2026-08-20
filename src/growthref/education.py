"""Harmonised maternal education across DHS and MICS: a three-level primary scale and a four-level
sensitivity scale, resolved from each survey's own value labels because single-year education
and raw welevel codes are not poolable across programmes.
"""

from __future__ import annotations

import unicodedata

import numpy as np
import pandas as pd

#: The four ISCED-style levels the label spans are expressed in.
NONE, PRIMARY, SECONDARY, HIGHER = 0, 1, 2, 3

#: Sentinel meaning "this category carries no educational level" (don't-know / missing / special).
MISSING: frozenset[int] = frozenset()


class UnknownEducationLabel(ValueError):
    """Raised when a survey carries an education label absent from :data:`LABEL_SPANS`."""


def _norm(label: str) -> str:
    """Case-, accent- and whitespace-insensitive key, so 'Supérieur' and 'Superieur' agree."""
    s = unicodedata.normalize("NFKD", str(label))
    s = "".join(c for c in s if not unicodedata.combining(c))
    return " ".join(s.lower().replace("-", " ").replace("/", " ").split())


# ---------------------------------------------------------------------------
# The label -> level-span table. Every distinct value label observed across the 36 DHS training
# surveys (v106) and the 39 MICS external-test surveys (welevel), from
# outputs/manifests/mics_education_audit.csv. Grouped by span with the reasoning stated.
# ---------------------------------------------------------------------------
_RAW_SPANS: list[tuple[frozenset[int], tuple[str, ...]]] = [
    # --- no education / pre-primary only. Pre-primary is not primary schooling, so all of
    #     these sit at level 0 and are NOT ambiguous even when they name two things.
    (frozenset({NONE}), (
        # NB "None" is XKX_2019's literal label for no education. It is easy to lose: a CSV
        # round-trip of the label list reads it back as a null. Only the hard failure in
        # resolve_value_labels surfaced it.
        "no education", "None", "Aucun", "Aucun/Préscolaire", "Préscolaire ou Aucun",
        "Préscolaire ou aucun", "Pré-Scolaire/Aucun", "Pré escolar / Nenhum",
        "Pré-escolar ou Nenhum", "Preprimaire/aucun", "Pre-primary or none",
        "Pre-primary/ECE or none", "ECE, Pre-primary and None", "Non or ECE",
        "Kindergarten or none",
        "Ninguna educación/Interactivo/ transición o preparatoria",
    )),
    # --- primary (or its national equivalent). DHS "basic" and Lusophone "Básico" are the
    #     primary cycle; Algeria's "Fondamental 1" is the first fundamental cycle = primary.
    (frozenset({PRIMARY}), (
        "primary", "Primary", "Primaire", "Primaria", "Primary Education",
        "Primary (grades 1-4)", "basic", "Básico", "Fondamental 1",
    )),
    # --- categories spanning none and primary. Single category on the 3-level scale,
    #     irrecoverable on the 4-level scale (D9 finding 3).
    (frozenset({NONE, PRIMARY}), (
        "Primary or none", "Primary or less", "Primary or lower", "Primary, preschool or none",
        "Pre-school or none/Primary", "Pre-primary/none- Primary incomplete",
        "Primaria/Prescolar o ninguna", "Préscolaire/ Primaire", "Up to primary",
        "None or Basic", "None, primary or lower",
    )),
    # --- secondary, at any stage. Lower/junior/basic/upper/senior are all secondary; Algeria's
    #     "Fondamental 2" and Guinea-Bissau's "Moyen" are the middle (lower-secondary) cycle;
    #     Cuba's "Preuniversitario/Téc med." is the pre-university upper-secondary stage.
    (frozenset({SECONDARY}), (
        "secondary", "Secondary", "Secondaire", "Secundaria", "Secundário",
        "Lower secondary", "Lower Secondary", "Lower Secondary Education",
        "Lower secondary (basic)", "Lower secondary (grades 5-9)",
        "Upper secondary", "Upper Secondary", "Upper Secondary Education",
        "Upper secondary (grades 10-11/12)", "Junior Secondary", "Senior Secondary",
        "Basic secondary", "Complete secondary", "Secondaire 1", "Secondaire 2",
        "Secundaria/Esc. ofic", "Preuniversitario/Téc med.", "Fondamental 2", "Moyen",
        "Junior secondary complete, below Sr. secondary 2nd level",
        "Secondary vocational", "Vocational secondary education",
    )),
    # --- spanning primary and secondary.
    (frozenset({PRIMARY, SECONDARY}), (
        "Primary complete - Junior secondary incomplete", "Primary or Lower Secondary",
    )),
    # --- spanning none, primary and secondary.
    (frozenset({NONE, PRIMARY, SECONDARY}), (
        "Lower secondary or less",
    )),
    # --- higher / tertiary / post-secondary.
    (frozenset({HIGHER}), (
        "higher", "Higher", "Superior", "Superieur", "Supérieur", "College, university",
        "Bachelor's", "Master's", "Doctorate", "Post secondary",
        "Post secondary / Non tertiary", "Post secondary or tertiary",
        "Tertiary or vocational", "Above secondary",
    )),
    # --- spanning secondary and higher. Vocational and technical tracks sit between upper
    #     secondary and tertiary and their placement differs by national system, so they are
    #     recorded as genuinely ambiguous rather than assigned. Also the explicit "and above"
    #     top categories, which absorb tertiary into a secondary label.
    (frozenset({SECONDARY, HIGHER}), (
        "Secondaire et plus", "Secondaire ou plus", "Secondary +",
        "Upper secondary +", "Upper secondary+", "Senior secondary 2nd level +",
        "TVE", "Technical vocational", "High technical vocational", "Vocational",
        "Vocational Education", "Initial vocational", "Professional primary/middle",
        "Médio / Técnico Profissional",
    )),
    # --- carry no educational level at all.
    (MISSING, (
        "missing", "Missing", "Missing/DK", "DK/Missing", "DK / Missing", "don't know",
        "Don't know/missing", "NSP", "NSP/Manquant", "Manquant/NSP", "ND/NS", "Ignorada/NS",
        "No sabe/no responde", "Não sabe/Em falta", "Special Needs Education",
    )),
]

#: Normalised label -> the set of levels that label spans.
LABEL_SPANS: dict[str, frozenset[int]] = {
    _norm(label): span for span, labels in _RAW_SPANS for label in labels
}

#: 4-level scale: the span must pin exactly one level.
#: 3-level scale: none and primary collapse, so a {none, primary} span is unambiguous there.
#: 2-level scale: additionally secondary and higher collapse, which resolves the "and above"
#: categories ({secondary, higher}) that defeat the 3-level scale. It does NOT resolve spans
#: straddling primary and secondary ({primary, secondary}), so it is not a universal fix —
#: see scripts/02c_specification_options.py for the measured consequences.
_LEVEL3_OF: dict[int, int] = {NONE: 0, PRIMARY: 0, SECONDARY: 1, HIGHER: 2}
_LEVEL2_OF: dict[int, int] = {NONE: 0, PRIMARY: 0, SECONDARY: 1, HIGHER: 1}


def span_to_level4(span: frozenset[int]) -> float:
    """The 4-level code a span implies, or NaN when the span does not pin one level."""
    return float(next(iter(span))) if len(span) == 1 else np.nan


def span_to_level3(span: frozenset[int]) -> float:
    """The 3-level code a span implies, or NaN when it straddles two 3-level categories."""
    mapped = {_LEVEL3_OF[level] for level in span} if span else set()
    return float(next(iter(mapped))) if len(mapped) == 1 else np.nan


def span_to_level2(span: frozenset[int]) -> float:
    """The 2-level code (0 = up to primary, 1 = secondary or higher), or NaN if ambiguous."""
    mapped = {_LEVEL2_OF[level] for level in span} if span else set()
    return float(next(iter(mapped))) if len(mapped) == 1 else np.nan


def resolve_value_labels(value_labels: dict) -> pd.DataFrame:
    """Turn one survey's education value labels into a per-code level assignment.

    Parameters
    ----------
    value_labels
        The survey's own ``variable_value_labels`` entry for its education variable
        (DHS ``v106`` or MICS ``welevel``), i.e. ``{code: label}``.

    Returns
    -------
    DataFrame with one row per code: ``code``, ``label``, ``span``, ``level3``, ``level4``.
    Ready to be written to an audit manifest so every assignment is reviewable.

    Raises
    ------
    UnknownEducationLabel
        If any label is absent from :data:`LABEL_SPANS`. A new survey must be reviewed and added
        to the table rather than mapped by guesswork.
    """
    rows = []
    unknown = []
    for code, label in value_labels.items():
        key = _norm(label)
        if key not in LABEL_SPANS:
            unknown.append(label)
            continue
        span = LABEL_SPANS[key]
        rows.append({
            "code": code,
            "label": label,
            "span": "|".join(str(s) for s in sorted(span)) if span else "",
            "level2": span_to_level2(span),
            "level3": span_to_level3(span),
            "level4": span_to_level4(span),
        })
    if unknown:
        raise UnknownEducationLabel(
            f"education labels not in LABEL_SPANS: {unknown!r}. Review them and add an explicit "
            "span to growthref.education._RAW_SPANS — never map an unseen label by guesswork."
        )
    return pd.DataFrame(rows)


def encode(codes: pd.Series, value_labels: dict) -> tuple[pd.Series, pd.Series]:
    """Map a survey's raw education codes to ``(level3, level4)``.

    Codes with no label, or whose label carries no educational level, become NA.
    """
    level2, level3, level4 = encode_all(codes, value_labels)
    return level3, level4


def encode_all(codes: pd.Series, value_labels: dict) -> tuple[pd.Series, pd.Series, pd.Series]:
    """Map raw education codes to ``(level2, level3, level4)``."""
    table = resolve_value_labels(value_labels).set_index("code")
    numeric = pd.to_numeric(codes, errors="coerce")
    return (numeric.map(table["level2"]), numeric.map(table["level3"]),
            numeric.map(table["level4"]))
