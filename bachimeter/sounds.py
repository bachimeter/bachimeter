"""Enunciation (vowels, pronunciation match) and S/SH distance."""
from __future__ import annotations

import re
from collections import defaultdict

import numpy as np
import parselmouth
from scipy.signal.windows import hann

from . import settings as S
from .audio import Audio

CORNERS = ["IY", "AE", "AA", "UW"]
WEAK = {"the", "a", "an", "to", "of", "and", "in", "is", "it", "for", "that", "at", "on", "or", "as",
        "are", "was", "be", "but", "we", "you", "he", "she", "they", "i", "our", "your", "their", "with",
        "from", "this", "them", "were", "have", "has", "had", "can", "will", "do", "does", "not"}


class Formants:
    """Vowel resonances. The analysis ceiling depends on vocal tract length, so it is
    chosen from the speaker's own vowels when these are known."""

    def __init__(self, a: Audio, sounds=()):
        self.ceiling, self.f = 5250, None
        tokens = [p for p in sounds if p["phone"] in ("IY", "IH", "EH", "AE", "AA", "AH", "UW")
                  and p["end"] - p["start"] >= S.VOWEL_MIN_S]
        best = np.inf
        for c in S.FORMANT_CEILINGS_HZ if len(tokens) >= 30 else (self.ceiling,):
            f = parselmouth.Sound(a.x, a.sr).to_formant_burg(
                time_step=0.01, max_number_of_formants=5, maximum_formant=c)
            by = defaultdict(list)
            for p in tokens:
                t = (p["start"] + p["end"]) / 2
                v = [f.get_value_at_time(k, t) for k in (1, 2)]
                if np.isfinite(v).all():
                    by[p["phone"]].append(np.log(v))
            spread = np.concatenate([np.abs(np.array(v) - np.median(v, axis=0)) for v in by.values()
                                     if len(v) >= 3]).mean() if any(len(v) >= 3 for v in by.values()) else 0
            if spread < best:
                best, self.ceiling, self.f = spread, c, f

    def at(self, s, e, n=5):
        t = np.linspace(s, e, n)
        v = np.array([[self.f.get_value_at_time(k, x) for k in (1, 2)] for x in t])
        return v[np.isfinite(v).all(axis=1)]


def bark(hz):
    hz = np.asarray(hz, float)
    return 26.81 * hz / (1960 + hz) - 0.53


def enunciation(fm: Formants, sounds, words) -> dict:
    vowels = defaultdict(list)
    per_word = defaultdict(list)
    for p in sounds:
        w = words[p["word"]]
        d = p["end"] - p["start"]
        if not w["in_dictionary"] or w["filler"]:
            continue
        # Goodness of pronunciation (Witt & Young): how well the expected sound fits,
        # minus how well the best-fitting sound of any kind fits, per 10 ms.
        p["match"] = (p["score"] - p["free"]) / max(d * 100, 1) / 100
        per_word[p["word"]].append((p["match"], d))
        if p["phone"] in CORNERS and d >= S.VOWEL_MIN_S and w["text"].lower().strip(".,?!'") not in WEAK:
            v = fm.at(p["start"] + d / 3, p["end"] - d / 3)
            if len(v) >= 3:
                vowels[p["phone"]].append(np.median(v, axis=0))
    out = {"formant_ceiling_hz": fm.ceiling, "vowels": {}}
    for k, v in vowels.items():
        f1, f2 = np.median(v, axis=0)
        out["vowels"][k] = {"count": len(v), "f1_hz": round(float(f1)), "f2_hz": round(float(f2))}
    if all(len(vowels[k]) >= 3 for k in CORNERS):
        pts = np.array([bark(np.median(vowels[k], axis=0)) for k in CORNERS])
        x, y = pts[:, 1], pts[:, 0]
        out["vowel_space_bark2"] = round(float(abs(x @ np.roll(y, -1) - y @ np.roll(x, -1)) / 2), 2)
    else:
        out["vowel_space_bark2"] = None
    ws = []
    for i, v in per_word.items():
        d = sum(b for _, b in v)
        t = words[i]["text"].lower().strip(".,?!'")
        # "Because" is normally shortened, and how a number was read aloud is only a guess.
        if d >= 0.15 and t not in WEAK and t != "because" and not re.search(r"[\d$%]", t):
            ws.append((sum(m * b for m, b in v) / d, i))
    if ws:
        vals = np.array([m for m, _ in ws])
        out["sound_match_median"] = round(float(np.median(vals)), 2)
        low = float(np.median(vals)) - S.UNCLEAR_BELOW_USUAL
        out["unclear_words"] = [
            {"text": words[i]["text"], "word": i, "start": round(words[i]["start"], 2), "end": round(words[i]["end"], 2),
             "match": round(float(m), 2), "stt_confidence": words[i].get("stt_confidence")}
            for m, i in sorted(ws) if m <= low]
        out["checked_words"], out["count"] = len(ws), len(out["unclear_words"])
        out["share_of_words"] = round(out["count"] / len(ws), 4)
    out["measurable"] = bool(ws)
    out["note"] = ("Accent, room echo and mic affect these numbers. "
                   "They compare recordings of one speaker, not different speakers.")
    return out


def spectral_mean(x, sr, top) -> float:
    w = x * hann(len(x))
    n = 4096 if sr > 30000 else 2048
    p = np.abs(np.fft.rfft(w, n)) ** 2
    f = np.fft.rfftfreq(n, 1 / sr)
    m = (f >= S.SIBILANT_LOW_HZ) & (f <= top)
    return float((f[m] * p[m]).sum() / p[m].sum())


def sibilants(a: Audio, sounds) -> dict:
    top = a.quality["bandwidth_hz"]
    if top < S.SIBILANT_MIN_BANDWIDTH_HZ:
        return {"measurable": False, "reason": f"The recording holds no sound above {top/1000:.1f} kHz."}
    got = {"S": [], "SH": []}
    for p in sounds:
        d = p["end"] - p["start"]
        if p["phone"] in got and d >= S.SIBILANT_MIN_S:
            mid = (p["start"] + p["end"]) / 2
            h = min(d / 4, 0.03)
            x = a.x[int((mid - h) * a.sr):int((mid + h) * a.sr)]
            if len(x) > 256 and np.any(x):
                got[p["phone"]].append(spectral_mean(x, a.sr, top))
    n = {k: len(v) for k, v in got.items()}
    if min(n.values()) < S.SIBILANT_MIN_COUNT:
        return {"measurable": False, "counts": n,
                "reason": f"Too few clear sounds (S: {n['S']}, SH: {n['SH']}; needs {S.SIBILANT_MIN_COUNT} of each)."}
    s, sh = (float(np.median(got[k])) for k in ("S", "SH"))
    return {"measurable": True, "counts": n, "s_mean_hz": round(s), "sh_mean_hz": round(sh),
            "difference_khz": round((s - sh) / 1000, 2),
            "band_hz": [int(S.SIBILANT_LOW_HZ), int(top)],
            "note": "Echo and compressed audio shrink the difference."}
