"""Fillers: um and uh. The pause, pace and stammer detectors use them too, or an "um" would
pass for a pause or a restarted word."""
from __future__ import annotations

import numpy as np

from . import settings as S
from .audio import HOP, runs
from .pitch import semitones
from .words import clean

CRUTCH = [("you", "know"), ("i", "mean"), ("kind", "of"), ("sort", "of"), ("like",), ("basically",),
          ("literally",), ("actually",), ("honestly",)]


def held_vowel(f0, fm, s, e) -> dict:
    """Is this stretch one level, unmoving voiced sound, as um and uh are?"""
    seg = f0[int(s / HOP):int(e / HOP)]
    v = seg[np.isfinite(seg)]
    if len(v) < 8:
        return {"ok": False}
    y = semitones(v, np.median(v))
    sd = float(np.std(y - np.polyval(np.polyfit(np.arange(len(y)), y, 1), np.arange(len(y)))))
    d = e - s
    q = fm.at(s + d * 0.2, e - d * 0.35, 8)
    if len(q) < 5:
        return {"ok": False}
    cv = float((q.std(axis=0) / q.mean(axis=0)).max())
    f1, f2 = np.median(q, axis=0)
    central = 400 <= f1 <= 850 and 900 <= f2 <= 1800
    return {"ok": len(v) / max(len(seg), 1) >= 0.6 and sd <= S.FILLER_MAX_PITCH_SD_ST
            and cv <= S.FILLER_MAX_FORMANT_CV and central}


def held_stretches(f0, fm):
    """Slide along voiced stretches and keep the level, unmoving parts."""
    out = []
    for s, e in runs(np.isfinite(f0)):
        t, e, hit = s * HOP, e * HOP, None
        while t + S.FILLER_MIN_S <= e + 1e-9:
            if held_vowel(f0, fm, t, t + S.FILLER_MIN_S)["ok"]:
                hit = [hit[0] if hit else t, t + S.FILLER_MIN_S]
            elif hit:
                out.append(hit)
                hit = None
            t += 0.03
        if hit:
            out.append(hit)
    return out


def detect(f0, fm, words, sounds) -> list[dict]:
    ev = []
    if words is not None:
        for w in words:
            if w["filler"]:
                ev.append({"start": w["start"], "end": w["end"], "text": clean(w["text"]),
                           "certainty": "transcribed", "counted": True})
        # Speech-to-text drops most fillers. A held vowel where no word was found is one.
        inside = np.zeros(len(f0) + 1, bool)
        for p in sounds:
            inside[int(p["start"] / HOP):int(p["end"] / HOP)] = True
        for s, e in held_stretches(f0, fm):
            if any(s < v["end"] and e > v["start"] for v in ev):
                continue
            outside = 1 - inside[int(s / HOP):int(e / HOP)].mean()
            if sounds and outside >= S.FILLER_MIN_OUTSIDE_WORDS:
                ev.append({"start": s, "end": e, "text": "uh/um", "certainty": "heard between words",
                           "counted": True})
    else:
        ev = [{"start": s, "end": e, "text": "held vowel", "certainty": "possible", "counted": False}
              for s, e in held_stretches(f0, fm)]
    ev.sort(key=lambda v: v["start"])
    for v in ev:
        v["start"], v["end"] = round(v["start"], 2), round(v["end"], 2)
    return ev


def report(ev, words, intervals) -> dict:
    """Counts and rates for the fillers that detect() found."""
    minutes = (intervals[-1][1] - intervals[0][0]) / 60
    c = [v for v in ev if v["counted"]]
    out = {"measurable": words is not None, "count": len(c), "per_minute": round(len(c) / minutes, 2),
           "total_s": round(sum(v["end"] - v["start"] for v in c), 2),
           "mean_s": round(float(np.mean([v["end"] - v["start"] for v in c])), 2) if c else None,
           "events": ev}
    if words is None:
        return {**out, "reason": "Needs the transcript. Held vowels are listed as possible fillers only."}
    t = [clean(w["text"]) for w in words]
    out["possible_crutch_words"] = [
        {"text": " ".join(c), "start": round(words[i]["start"], 2)}
        for i in range(len(t)) for c in CRUTCH if tuple(t[i:i + len(c)]) == c]
    return out
