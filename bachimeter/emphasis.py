"""Which words did the speaker emphasize?

Emphasized words are louder, longer and higher in pitch than the words around them (Kochanski
et al. 2005; Breen et al. 2010). Four measurements are taken for every word, compared with the
four words on either side, scaled by how much this speaker usually varies, and added up:

  lift      how far above the speaker's running pitch the word goes, times how long it stays there
  length    time beyond what the word's own sounds usually take from this speaker
  range     distance between the word's highest and lowest pitch (counts half)
  loudness  its loudest part (counts half)

A word beside a more emphasized one needs a higher total, because the peak carries the
emphasis (Tamburini 2003 also keeps only local peaks). Lift and the weights are our own; they
were chosen on 11 speakers whose emphasis people had marked, and checked on 10 others.

Plain word length would mark long words whether or not they were stressed. Nothing here looks
at what a word means, so the result is the emphasis that was spoken, not where it ought to be.
"""
from __future__ import annotations

import numpy as np
from scipy.ndimage import gaussian_filter1d

from . import settings as S
from .audio import HOP, Audio, level_db
from .pitch import semitones

WEIGHTS = {"lift": 1.0, "length": 1.0, "range": 0.5, "loudness": 0.5}      # [calibrated]
NAMES = {"lift": "pitch", "range": "pitch", "length": "length", "loudness": "loudness"}


def against_neighbors(x, skip) -> np.ndarray:
    """Each word's value minus the mean of the words around it, in units of the overall spread."""
    x = np.where(skip, np.nan, x)
    out, sd, k = np.zeros(len(x)), np.nanstd(x) if np.isfinite(x).any() else 0, S.EMPHASIS_NEIGHBORS
    if not sd:
        return out
    for i in np.flatnonzero(np.isfinite(x)):
        near = np.r_[x[max(0, i - k):i], x[i + 1:i + k + 1]]
        near = near[np.isfinite(near)]
        if len(near):
            out[i] = (x[i] - near.mean()) / sd
    return out


def measure(a: Audio, f0, words, sounds, skip=()) -> dict[str, np.ndarray]:
    """The four measurements for every word. skip holds words that must not count or be compared with."""
    n = len(words)
    off = np.zeros(n, bool)
    off[list(skip)] = True
    db, st = level_db(a.x, a.sr, 0.05), semitones(f0, np.nanmedian(f0))
    usual, needs = {}, np.zeros(n)
    for p in sounds:
        usual.setdefault(p["phone"], []).append(p["end"] - p["start"])
    usual = {k: float(np.median(v)) for k, v in usual.items()}
    for p in sounds:
        needs[p["word"]] += usual[p["phone"]]
    # The speaker's running pitch: a slow average that skips unvoiced sounds.
    ok, slow = np.isfinite(st), S.EMPHASIS_PITCH_SMOOTH_S / HOP
    running = gaussian_filter1d(np.where(ok, st, 0), slow) / np.maximum(gaussian_filter1d(ok * 1.0, slow), 1e-3)
    lift, span, loud = (np.full(n, np.nan) for _ in range(3))
    for i, w in enumerate(words):
        s, e = int(w["start"] / HOP), int(w["end"] / HOP) + 1
        v = st[s:e][np.isfinite(st[s:e])]
        if len(v) >= 4:
            span[i] = np.ptp(np.quantile(v, [0.05, 0.95]))
            lift[i] = np.nansum(np.clip(st[s:e] - running[s:e], 0, None)) * HOP
        if len(db[s:e]):
            loud[i] = np.quantile(db[s:e], 0.95)
    took = np.array([w["end"] - w["start"] for w in words])
    extra = np.where(needs > 0, took - needs, np.nan)
    # Everyone stretches words, and shifts pitch and loudness, before a break. That is not emphasis.
    last = np.array([i + 1 == n or words[i + 1]["start"] - w["end"] > S.EMPHASIS_BREAK_S for i, w in enumerate(words)])
    for x in (lift, span, loud, extra):
        x[off] = np.nan
        if np.isfinite(x[last]).any() and np.isfinite(x[~last]).any():
            x[last] -= np.nanmedian(x[last]) - np.nanmedian(x[~last])
    return {k: against_neighbors(x, off) for k, x in
            (("lift", lift), ("length", extra), ("range", span), ("loudness", loud))}


def strength(cues, words) -> np.ndarray:
    """One number per word: the weighted sum, lowered beside a more emphasized word."""
    total = sum(w * cues[k] for k, w in WEIGHTS.items())
    out = total.copy()
    for i in range(len(total)):
        for a, b, j in ((i - 1, i, i - 1), (i, i + 1, i + 1)):
            if 0 <= a and b < len(total) and words[b]["start"] - words[a]["end"] < S.EMPHASIS_APART_S and total[j] > total[i]:
                out[i] = total[i] - S.EMPHASIS_BESIDE
    return out


def unusable(words, pauses, stammers) -> set[int]:
    """Fillers, stammered words and words with a pause inside: longer than normal, but not for emphasis."""
    out = {i for i, w in enumerate(words) if w.get("filler")}
    for v in stammers["events"]:
        out |= {i for i, w in enumerate(words) if min(w["end"], v["end"]) - max(w["start"], v["start"]) > 0.03}
        out.add(v["word"])
    for v in pauses["events"]:
        out |= {i for i, w in enumerate(words) if w["start"] + 0.08 < v["start"] and v["end"] < w["end"] - 0.08}
    return out


def detect(a: Audio, f0, words, sounds, skip=()) -> dict:
    if len(words) < 10 or not sounds:
        return {"measurable": False, "reason": "Needs at least ten words."}
    c = measure(a, f0, words, sounds, skip)
    total = strength(c, words)
    ev = []
    for i in np.flatnonzero(total >= S.EMPHASIS_MIN):
        w = words[i]
        by = [k for k in sorted(WEIGHTS, key=lambda k: -WEIGHTS[k] * c[k][i]) if c[k][i] >= S.EMPHASIS_CUE]
        ev.append({"start": w["start"], "end": w["end"], "word": int(i), "text": w["text"],
                   "strength": round(float(total[i]), 2),
                   **{k: round(float(c[k][i]), 2) for k in WEIGHTS},
                   "by": list(dict.fromkeys(NAMES[k] for k in by))})
    talk = sum(w["end"] - w["start"] for w in words)
    return {"measurable": True, "count": len(ev),
            "share_of_words": round(len(ev) / len(words), 3), "words": len(words),
            "per_minute_of_talk": round(60 * len(ev) / talk, 1),
            "strengths": [round(float(v), 2) for v in total], "events": ev}
