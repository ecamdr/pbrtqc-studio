"""How configuration terms are shown in the interface, in Turkish or English.

The computational core (Classes/) works with Turkish names such as
'Dışlama', 'Kesme Yok' or 'Geleneksel'.  Those names are what the
configuration, the results, the joblib files and the exported workbooks
hold, and they never change.  This module only decides how a name is
*displayed*:

* Türkçe  - the core name itself (as in the thesis and the original figures);
* English - the manuscript term.  Two forms exist:
    - ``long``  for the check lists, where there is room for a short
      explanation ('Exclusion (set to missing)');
    - ``short`` for tables, drop-down lists, log lines and figures
      ('Exclusion'), the same words the English figures use.

``to_key`` turns any displayed form back into the core name, so a widget can
hold whatever text is on screen and the program still passes the right
value to the core.
"""

from __future__ import annotations

import re
from typing import Any, Iterable, Optional

from . import config as C
from . import figures as F

# Bias type in Turkish (the English labels are config.LABELS).
TR_BIAS = {"add": "Sabit (toplamsal) bias", "mult": "Orantısal (çarpımsal) bias"}

# English check-list labels that differ from config.LABELS so that the
# interface uses the manuscript abbreviation (RCVg, not the Turkish RDDg).
EN_LONG = {"RDDg": "RCVg (between-subject RCV)"}

# Table columns whose cells hold core names.
TERM_COLUMNS = ("Truncation", "Handling", "Transformation", "Moving statistic", "Model")


def lang_code(value: Optional[str]) -> str:
    return F.lang_code(value)


def short(key: Any, lang: str) -> Any:
    """Term for tables, drop-down lists and log lines."""
    if not isinstance(key, str) or lang_code(lang) != "en":
        return key
    if key in F.EN_TERMS:
        return F.EN_TERMS[key]
    if key in F.EN_MODELS:
        return F.EN_MODELS[key]
    if key in C.BIAS_MODES:
        return C.LABELS[key]
    return key


def long(key: Any, lang: str) -> Any:
    """Term for the check lists (English carries a short explanation)."""
    if not isinstance(key, str):
        return key
    if lang_code(lang) == "en":
        return (EN_LONG.get(key) or C.LABELS.get(key) or C.MODEL_LABELS.get(key)
                or short(key, "en"))
    return TR_BIAS.get(key, key)


def _all_forms(key: str) -> Iterable[str]:
    yield key
    for lang in ("tr", "en"):
        yield short(key, lang)
        yield long(key, lang)


_KNOWN_KEYS = (C.TRUNCATION_OPTIONS + C.EXCLUSION_OPTIONS + C.TRANSFORMATION_OPTIONS
               + C.MOVSTAT_OPTIONS + C.BIAS_MODES + [n for n, _ in C.DEFAULT_MODEL_GRID])
_REVERSE = {}
for _key in _KNOWN_KEYS:
    for _form in _all_forms(_key):
        _REVERSE.setdefault(_form, _key)


def to_key(text: Any) -> Any:
    """Core name for any displayed form (unknown text is returned unchanged)."""
    if not isinstance(text, str):
        return text
    return _REVERSE.get(text.strip(), text)


def cell(column: str, value: Any, lang: str) -> Any:
    """Value of a table cell as shown in the chosen language."""
    return short(value, lang) if column in TERM_COLUMNS else value


# Log lines of the run carry a "trunc / handling / transformation / movstat /
# window" tag; its parts are translated, the rest of the line is not touched.
_TAG_TERMS = sorted((k for k in _KNOWN_KEYS if k not in C.BIAS_MODES),
                    key=len, reverse=True)
_TAG_RE = re.compile(r"(?<![\w%-])(" + "|".join(re.escape(k) for k in _TAG_TERMS)
                     + r")(?![\w%-])")


def log_line(line: str, lang: str) -> str:
    if lang_code(lang) != "en" or " / " not in line:
        return line
    return _TAG_RE.sub(lambda m: short(m.group(1), "en"), line)
