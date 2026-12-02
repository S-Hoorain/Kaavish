"""Idea B: find statute sections that judgment chunks cite, e.g. "section 25 of the Guardians and Wards Act".

The link from a judgment to the law comes from the judge's own words, not from us. Read-only: this module
only parses text; nothing here changes retrieval until the retriever is told to use the links.
"""
from __future__ import annotations

import re
from collections import Counter

# Act name as written in judgments -> doc_id in our corpus
ACT_ALIASES: list[tuple[str, str]] = [
    (r"guardians?\s*(?:and|&)\s*wards?\s*act|g\s*&\s*w\s*act|gwa", "GWA-1890"),
    (r"family\s+courts?\s+act|fca", "FCA-1964"),
    (r"muslim\s+family\s+laws?\s+ordinance|mflo", "MFLO-1961"),
    (r"dissolution\s+of\s+muslim\s+marriages?\s+act|dmma", "DMMA-1939"),
]
_ACT = "|".join(f"(?:{a})" for a, _ in ACT_ALIASES)

_NUM = r"\d+[A-Z]?(?:\s*\([0-9a-zA-Z]+\))*"                    # 25, 19(b), 12 (3), 10A
_LIST = rf"{_NUM}(?:\s*(?:,|and|&)\s*{_NUM})*"                   # 07, 10, 26 & 29
_LINK = r"\s*(?:of|under|u/s|r/w|read\s+with)?\s*['‘’\"“”]?\s*(?:the\s+)?"

# "section(s) <list> of the <Act>"  |  "section(s) <list> of the Act"  (the Act a judgment defined earlier)
CITE_RE = re.compile(rf"\bsec(?:tion)?s?\.?\s+({_LIST}){_LINK}(?:({_ACT})|(act|ordinance))\b", re.I)
_ONE_NUM = re.compile(r"\d+[A-Z]?", re.I)


def _act_id(name: str) -> str | None:
    for pat, doc_id in ACT_ALIASES:
        if re.fullmatch(pat, name.strip(), re.I):
            return doc_id
    return None


def find_citations(text: str, default_act: str | None = None) -> list[dict]:
    """Every section cited in `text`. `default_act` resolves "of the Act" (None -> left unresolved)."""
    text = re.sub(r"\s+", " ", text)
    out = []
    for m in CITE_RE.finditer(text):
        nums, named, generic = m.group(1), m.group(2), m.group(3)
        act = _act_id(named) if named else default_act
        nums = re.sub(r"\([^)]*\)", " ", nums)                   # drop sub-sections: 12(3) -> 12
        for n in _ONE_NUM.findall(nums):
            n = n.lstrip("0").upper() or "0"                     # "07" -> "7"
            out.append({"act": act, "section": n, "inferred_act": named is None, "match": m.group(0)})
    return out


def dominant_act(texts: list[str]) -> str | None:
    """The Act a judgment names most often; used for its bare "of the Act" references."""
    c = Counter(x["act"] for t in texts for x in find_citations(t) if x["act"] and not x["inferred_act"])
    return c.most_common(1)[0][0] if c else None