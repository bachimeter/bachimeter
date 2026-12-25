"""Sounds that differ from General American, and S/Z sounds that come out as TH or SH.

For each word the aligner is offered the General American pronunciation and versions with one
sound swapped, and keeps the version that fits the audio best. This is the "extended
recognition network" idea from pronunciation teaching, with classic statistical sound
models and no neural network. It reports sounds. It never guesses where someone is from.
"""
from __future__ import annotations

import re

from . import settings as S
from .words import VOWELS, Aligner, alternates, clean

# group, expected sound, replacement (None = dropped), place, description
# Other swaps were tried and left out because US speakers triggered them too
# (UH/AH, final D/T, CH/SH, V/B, TH/S, short A/short E, EE/short I). R/L was dropped after
# it proved inaccurate on real speeches.
RULES = [
    ("accent", "TH", "T", "any", "TH said like T"), ("accent", "TH", "F", "any", "TH said like F"),
    ("accent", "DH", "D", "any", "TH said like D"), ("accent", "DH", "Z", "any", "TH said like Z"),
    ("accent", "V", "W", "any", "V said like W"), ("accent", "W", "V", "any", "W said like V"),
    ("accent", "ER", "AH", "any", "R dropped"), ("accent", "R", None, "after vowel", "R dropped"),
    ("accent", "JH", "Z", "any", "J said like Z"),
    ("accent", "IH", "IY", "any", "short I said like EE"), ("accent", "AE", "AA", "any", "short A said like AH"),
    ("accent", "OW", "AO", "any", "long O said like AW"), ("accent", "EY", "EH", "any", "long A said like short E"),
    ("accent", "UH", "UW", "any", "short OO said like long OO"),
    ("lisp", "S", "TH", "any", "S said like TH"), ("lisp", "Z", "DH", "any", "Z said like TH"),
    ("lisp", "S", "SH", "any", "S said like SH"),
]


def variants(phones: list[str]) -> dict[tuple, tuple]:
    """Every one-swap version of a word: {phones: (rule number, position)}."""
    out: dict[tuple, tuple] = {}
    for r, (_, a, b, place, _) in enumerate(RULES):
        for i, p in enumerate(phones):
            if p != a or (place == "end" and i != len(phones) - 1) or \
                    (place == "after vowel" and (i == 0 or phones[i - 1] not in VOWELS or
                                                 (i + 1 < len(phones) and phones[i + 1] in VOWELS))):
                continue
            v = tuple(phones[:i] + ([b] if b else []) + phones[i + 1:])
            if v and v != tuple(phones):
                out.setdefault(v, (r, i))
    return out


def listed(w: dict) -> list[tuple]:
    first = tuple(w["phones"])
    return [first] + [p for p in alternates().get(clean(w["text"]), []) if p != first]


def usable(w: dict) -> bool:
    from .sounds import WEAK
    # Numbers and symbols are left out: how they were read aloud is only a guess.
    return w["in_dictionary"] and not re.search(r"[\d$%]", w["text"]) and not w["filler"] and clean(w["text"]) not in WEAK and len(w["phones"]) > 1


def compare(al: Aligner, x16, words: list[dict], longest=4.0) -> list[dict]:
    """One entry per checkable sound group and word: which version fitted, and by how much."""
    groups, cur = [], []
    for i, w in enumerate(words):
        if cur and (w["end"] - words[cur[0]]["start"] > longest or w["start"] - words[cur[-1]]["end"] > 0.5):
            groups.append(cur)
            cur = []
        cur.append(i)
    if cur:
        groups.append(cur)
    found = []
    for g in groups:
        s, e = max(0, words[g[0]]["start"] - 0.05), words[g[-1]]["end"] + 0.05
        x = x16[int(s * 16000):int(e * 16000)]
        if len(x) < 4800:
            continue
        # Every pronunciation the dictionary lists counts as General American.
        plain = [listed(words[i]) for i in g]
        alts = [{v: r for v, r in variants(words[i]["phones"]).items() if v not in p}
                if usable(words[i]) else {} for i, p in zip(g, plain)]
        if not any(alts):
            continue
        base = al.fit(x, plain)
        best = al.fit(x, [p + list(a) for p, a in zip(plain, alts)])
        if base is None or best is None:
            continue
        for k, i in enumerate(g):
            if not alts[k]:
                continue
            chosen = best[k]["phones"]
            hit = alts[k].get(chosen)
            found.append({"word": i, "tried": sorted({r for r, _ in alts[k].values()}),
                          "rule": hit[0] if hit else None,
                          "margin": best[k]["score"] - base[k]["score"] if hit else 0.0,
                          "frames": base[k]["frames"]})
    return found


def _events(found, words, group):
    checked = [f for f in found if any(RULES[r][0] == group for r in f["tried"])]
    ev, least = [], S.ACCENT_MARGIN if group == "accent" else S.SWAP_MARGIN
    for f in checked:
        if f["rule"] is not None and RULES[f["rule"]][0] == group and f["margin"] > least:
            w = words[f["word"]]
            ev.append({"text": w["text"], "word": f["word"], "start": round(w["start"], 2), "end": round(w["end"], 2),
                       "what": RULES[f["rule"]][4], "margin": round(f["margin"])})
    return checked, sorted(ev, key=lambda v: v["start"])


def accent(found, words) -> dict:
    checked, ev = _events(found, words, "accent")
    if len(checked) < 20:
        return {"measurable": False, "reason": f"Only {len(checked)} checkable words; needs 20."}
    share = len(ev) / len(checked)
    kinds: dict[str, int] = {}
    for v in ev:
        kinds[v["what"]] = kinds.get(v["what"], 0) + 1
    return {"measurable": True, "reference": "General American", "checked_words": len(checked), "count": len(ev),
            "share": round(share, 3),
            "level": "strong" if share >= S.ACCENT_STRONG else "some" if share >= S.ACCENT_SOME else "little or no",
            "kinds": dict(sorted(kinds.items(), key=lambda k: -k[1])), "events": ev,
            "note": "Difference from one reference accent, not a fault. Four US test speakers scored 0-1%, "
                    "a Scottish one 2%, an Indian one 12%. Only clear cases are flagged."}


def confirmed(share, distance) -> float | None:
    """The share of flagged S words, counted only as far as a narrow S and SH gap backs it up.

    High voices get flags even when their S and SH are well apart, so those flags fade out."""
    if distance.get("difference_khz") is None:
        return None
    wide = (S.LISP_GAP_CLEAR_KHZ - distance["difference_khz"]) / (S.LISP_GAP_CLEAR_KHZ - S.LISP_GAP_NARROW_KHZ)
    return round(share * min(1, max(0, wide)), 4)


def lisp(found, words, distance) -> dict:
    checked, ev = _events(found, words, "lisp")
    if len(checked) < 15:
        return {"measurable": False, "reason": f"Only {len(checked)} words with S or Z; needs 15.", "distance": distance}
    share = len(ev) / len(checked)
    return {"measurable": True, "checked_words": len(checked), "count": len(ev), "share": round(share, 3),
            "confirmed_share": confirmed(round(share, 3), distance),
            "level": "strong" if share >= S.LISP_STRONG else "some" if share >= S.LISP_SOME else "little or no",
            "events": ev, "distance": distance,
            "note": "Tested on planted lisps only, never on a person who has one. Speakers without a planted "
                    "lisp scored 0-16%; with one, 27-71%. This is a sound measurement, not a diagnosis."}
