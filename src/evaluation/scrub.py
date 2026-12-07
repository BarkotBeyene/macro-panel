"""Scrubbed discussion for the faithfulness test (T2).

When the faithfulness test removes an evidence item and reruns the Chair, the
saved panel discussion can still quote that item ("payrolls rose +165k"), so
the Chair may react to the quote instead of the evidence. The scrubbed variant
drops every sentence of the discussion that names the removed item before the
Chair decides again.

A sentence is dropped if it contains any of:

    1. the item's series ID (e.g. ``PAYEMS``), as a whole word, any case;
    2. its display name or a common short name (``NAMES`` below), any case;
    3. one of the item's values as shown to the agents in its evidence text
       (e.g. ``+165k`` matches "165k", "+165k" or "165,000"; ``3.76`` matches
       "3.76" or "3.76%"). Dates and the fixed wording of the evidence
       template ("Last 6 months", "80% interval") are not values.

Only the free-text parts of the discussion are scrubbed. Numbers the agents
returned as fields (the Economist's forecast and interval, the Skeptic's
alternative forecast) are kept, so the Chair still sees the panel's numbers.
List fields lose the entries that name the item (e.g. the Skeptic's
``missing_evidence`` list, or ``{"series_id": ...}`` driver entries).

The rule is deliberately broad: a value match can drop a sentence that happens
to quote the same number for another reason. Every call reports how many
sentences it dropped so this can be checked and reported (paper Sec. 5).
"""

from __future__ import annotations

import copy
import re

from src.agents.evidence import LABELS

# Display names and the short forms the agents actually use. Matched as whole
# words, case-insensitive. Keep these specific to one item: generic phrases
# like "time-series models" or "labor market" name no single item.
NAMES = {
    "UNRATE": ["unemployment rate history"],
    "PAYEMS": ["nonfarm payroll employment", "nonfarm payrolls", "nonfarm payroll", "payroll employment",
               "payrolls", "payroll"],
    "ICSA": ["initial unemployment insurance claims", "initial jobless claims", "initial claims"],
    "CCSA": ["continued unemployment insurance claims", "continuing jobless claims", "continued jobless claims",
             "continuing claims", "continued claims"],
    "JTSJOL": ["job openings", "jolts"],
    "INDPRO": ["industrial production index", "industrial production"],
    "CPIAUCSL": ["consumer price index", "cpi"],
    "FEDFUNDS": ["effective federal funds rate", "federal funds rate", "fed funds rate", "fed funds"],
    "CHRONOS2": ["chronos-2", "chronos 2", "chronos"],
    "TIMESFM3": ["timesfm-3", "timesfm 3", "timesfm"],
}
# The agents often refer to the two model nowcasts together ("both time-series
# models point up"). Such a sentence carries the removed model's signal, so it
# is dropped when either model item is removed.
MODEL_GROUP_NAMES = ["time-series models", "time series models", "time-series model", "time series model",
                     "foundation models", "foundation model", "both models", "the models", "model nowcasts"]
for _item in ("CHRONOS2", "TIMESFM3"):
    NAMES[_item] = NAMES[_item] + MODEL_GROUP_NAMES

# Fixed wording of the evidence templates in src/agents/evidence.py. Numbers in
# these phrases describe the layout, not the data, so they are not values.
TEMPLATE_PHRASES = [
    r"last \d+ published months", r"last \d+ months", r"last \d+ weeks", r"\d+-week average",
    r"\d+-month average", r"\d+-month change", r"three months earlier", r"\d+% interval",
]

_DATE = re.compile(r"\b\d{4}-\d{2}(?:-\d{2})?\b")
_NUMBER = re.compile(r"(?<![\w.])[+-]?\d[\d,]*(?:\.\d+)?(?:\s?k\b)?", re.IGNORECASE)
# Protect abbreviations so "U.S. payrolls" isn't split after "U.S."
_ABBREV = re.compile(r"\b(U\.S|e\.g|i\.e|vs|approx|Fed)\.", re.IGNORECASE)
_SENTENCE_END = re.compile(r"(?<=[.!?])\s+(?=[A-Z0-9(\"'+-])")


def split_sentences(text: str) -> list[str]:
    """Split on ., ! or ? followed by a space and a new sentence. Decimals like 4.3 are never split."""
    if not text or not text.strip():
        return []
    protected = _ABBREV.sub(lambda m: m.group(0).replace(".", "\x00"), text.strip())
    return [s.replace("\x00", ".") for s in _SENTENCE_END.split(protected) if s.strip()]


def _parse_number(token: str) -> float | None:
    t = token.strip().lower()
    thousands = t.endswith("k")
    t = t.rstrip("k").strip().replace(",", "").lstrip("+")
    try:
        v = float(t)
    except ValueError:
        return None
    return v * 1000 if thousands else v


def _numbers(text: str) -> set[float]:
    return {v for v in (_parse_number(m.group(0)) for m in _NUMBER.finditer(text)) if v is not None}


def item_values(item: str, evidence_text: str | None) -> set[float]:
    """The values in an item's evidence text, as shown to the agents (dates, label and layout wording removed)."""
    if not evidence_text:
        return set()
    text = evidence_text
    label = LABELS.get(item)
    if label:
        text = text.replace(label, " ")
    text = _DATE.sub(" ", text)
    for phrase in TEMPLATE_PHRASES:
        text = re.sub(phrase, " ", text, flags=re.IGNORECASE)
    values = set()
    for v in _numbers(text):
        values.add(abs(v))
        # Payroll changes are shown as "+165k"; claims as "221,000". Agents write either form.
        if abs(v) >= 1000 and abs(v) % 1000 == 0:
            values.add(abs(v) / 1000)
        elif item in ("PAYEMS",) and abs(v) < 1000:
            values.add(abs(v) * 1000)
    return values


def _name_pattern(item: str) -> re.Pattern:
    terms = [item] + NAMES.get(item, [])
    alts = sorted({re.escape(t) for t in terms}, key=len, reverse=True)
    return re.compile(r"(?<![\w-])(?:" + "|".join(alts) + r")(?![\w-])", re.IGNORECASE)


def names_item(sentence: str, item: str, values: set[float]) -> bool:
    if _name_pattern(item).search(sentence):
        return True
    if values:
        for v in _numbers(_DATE.sub(" ", sentence)):
            if abs(v) in values:
                return True
    return False


def scrub_text(text: str, item: str, values: set[float]) -> tuple[str, int, int]:
    """Drop sentences that name the item. Returns (kept text, sentences dropped, sentences total)."""
    sentences = split_sentences(text)
    kept = [s for s in sentences if not names_item(s, item, values)]
    return " ".join(kept), len(sentences) - len(kept), len(sentences)


def scrub_discussion(discussion, item: str, evidence_text: str | None = None):
    """Remove every trace of ``item`` from a saved discussion.

    ``discussion`` is the panel's saved ``debate`` dict (analyst / economist /
    skeptic entries) or a plain string. ``evidence_text`` is the item's evidence
    text as the agents saw it (``record["evidence"][item]``); without it only the
    series ID and names are matched.

    Returns ``(scrubbed, log)`` where ``log`` has ``sentences_dropped``,
    ``sentences_total`` and ``list_entries_dropped``. The input is not modified.
    """
    values = item_values(item, evidence_text)
    log = {"sentences_dropped": 0, "sentences_total": 0, "list_entries_dropped": 0}

    def clean(value):
        if isinstance(value, str):
            if not re.search(r"\s", value.strip()):
                return value  # a single token ("up", "PAYEMS") is a field value, not discussion text
            text, dropped, total = scrub_text(value, item, values)
            log["sentences_dropped"] += dropped
            log["sentences_total"] += total
            return text
        if isinstance(value, dict):
            return {k: clean(v) for k, v in value.items()}
        if isinstance(value, list):
            out = []
            for entry in value:
                if _entry_names_item(entry, item):
                    log["list_entries_dropped"] += 1
                    continue
                out.append(clean(entry))
            return out
        return value  # numbers (forecasts, intervals, round) are kept as they are

    if discussion is None:
        return None, log
    return clean(copy.deepcopy(discussion)), log


def _entry_names_item(entry, item: str) -> bool:
    if isinstance(entry, str):
        return entry.strip().upper() == item
    if isinstance(entry, dict):
        return str(entry.get("series_id", "")).strip().upper() == item
    return False
