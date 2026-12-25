"""Pitch variation and rising phrase endings (uptalk)."""
from __future__ import annotations

import numpy as np
import parselmouth
from scipy.ndimage import median_filter

from . import settings as S
from .audio import HOP, Audio, runs


def semitones(hz, ref):
    return 12 * np.log2(np.asarray(hz, dtype=float) / ref)


def track(a: Audio) -> np.ndarray:
    """F0 in Hz every 10 ms; NaN where unvoiced. Search range adapts to the speaker."""
    snd = parselmouth.Sound(a.x, a.sr)

    def run(lo, hi):
        p = snd.to_pitch_ac(time_step=HOP, pitch_floor=lo, pitch_ceiling=hi)
        f = p.selected_array["frequency"]
        t = p.xs()
        out = np.full(int(a.duration / HOP), np.nan)
        # Round once, not per frame: per-frame rounding of x.5 values leaves holes.
        i = int(round(t[0] / HOP)) + np.arange(len(t))
        ok = (f > 0) & (i < len(out))
        out[i[ok]] = f[ok]
        return out

    # Two passes, after Hirst: quartiles of a wide search set the final range.
    first = run(60, 500)
    v = first[np.isfinite(first)]
    if len(v) < 20:
        return first
    q1, q3 = np.quantile(v, [0.25, 0.75])
    f = run(max(50, 0.75 * q1), min(600, 2.5 * q3))

    # Remove very short islands and octave slips.
    for s, e in runs(np.isfinite(f)):
        if e - s < 4:
            f[s:e] = np.nan
            continue
        seg = semitones(f[s:e], 100)
        smooth = median_filter(seg, 7, mode="nearest")
        f[s:e][np.abs(seg - smooth) > 4] = np.nan
    v = f[np.isfinite(f)]
    if len(v):
        far = np.abs(semitones(np.where(np.isfinite(f), f, np.median(v)), np.median(v))) > 18
        f[far] = np.nan
    return f


def variation(f0: np.ndarray, spans) -> dict:
    v = f0[np.isfinite(f0)]
    if len(v) < 50:
        return {"measurable": False, "reason": "Too little voiced speech."}
    med = float(np.median(v))
    st = semitones(v, med)
    p10, p90 = np.quantile(st, [0.1, 0.9])
    windows = []
    for s, e in spans:
        w = f0[int(s / HOP):int(e / HOP)]
        w = w[np.isfinite(w)]
        if len(w) >= 150:
            windows.append({"start": s, "end": e, "sd_semitones": round(float(np.std(semitones(w, med))), 2)})
    return {"measurable": True, "median_hz": round(med, 1),
            "sd_semitones": round(float(np.std(st)), 2),
            "range_10_90_semitones": round(float(p90 - p10), 2),
            "sd_over_mean": round(float(np.std(v) / np.mean(v)), 3),
            "windows": windows,
            "flattest_window": min(windows, key=lambda w: w["sd_semitones"]) if windows else None}


def low_track(a: Audio, f0) -> np.ndarray:
    """Pitch that also follows very low endings. The main tracker's floor hides them, and it can
    then report double the true pitch. Two methods must agree, so doubtful frames stay empty."""
    q1, q3 = np.quantile(f0[np.isfinite(f0)], [0.25, 0.75])
    snd, found = parselmouth.Sound(a.x, a.sr), []
    for method in (snd.to_pitch_ac, snd.to_pitch_cc):
        p = method(time_step=HOP, pitch_floor=max(50, S.LOW_FLOOR_RATIO * q1), pitch_ceiling=min(600, 2.5 * q3),
                   voicing_threshold=0.35, silence_threshold=0.01)
        f, out = p.selected_array["frequency"], np.full(len(f0), np.nan)
        i = int(round(p.xs()[0] / HOP)) + np.arange(len(f))
        ok = (f > 0) & (i < len(out))
        out[i[ok]] = f[ok]
        found.append(out)
    with np.errstate(invalid="ignore"):
        return np.where(np.abs(semitones(found[0], found[1])) < 1.5, found[0], np.nan)


def corrected(f0, low) -> np.ndarray:
    """The main pitch track, with the low track wherever the two are far apart."""
    with np.errstate(invalid="ignore"):
        return np.where(np.abs(semitones(f0, low)) > 3, low, f0)


def phrase_endings(f0: np.ndarray, intervals) -> list[dict]:
    """Pitch change over the end of every stretch of speech that is followed by a pause."""
    out = []
    v = f0[np.isfinite(f0)]
    if len(v) < 50:
        return out
    for s, e in intervals:
        if e - s < 0.5:
            continue
        lo = max(int(s / HOP), int((e - S.UPTALK_LOOKBACK_S - S.UPTALK_MAX_END_GAP_S) / HOP))
        voiced = [r for r in runs(np.isfinite(f0[lo:int(e / HOP) + 1])) if r[1] - r[0] >= 5]
        if not voiced or e - (lo + voiced[-1][1]) * HOP > S.UPTALK_MAX_END_GAP_S:
            out.append({"time": round(e, 2), "phrase_start": round(s, 2), "change_semitones": None})
            continue
        stop = lo + voiced[-1][1]
        seg = f0[max(int(s / HOP), stop - int(S.UPTALK_LOOKBACK_S / HOP)):stop]
        st = semitones(seg, np.median(v))
        ok = np.flatnonzero(np.isfinite(st))
        y = st[ok]
        end = np.median(y[-3:])
        k = int(np.argmin(median_filter(y, 3, mode="nearest")))
        rise = end - np.median(y[max(0, k - 1):k + 2])
        fall = np.max(y) - end
        change = rise if rise >= fall else -fall
        out.append({"time": round(e, 2), "phrase_start": round(s, 2),
                    "change_semitones": round(float(change), 2),
                    "slope_semitones_per_s": round(float(np.polyfit(ok * HOP, y, 1)[0]), 1)
                    if len(y) >= 5 else None})
    return out


def uptalk(endings: list[dict], words: list[dict] | None) -> dict:
    rises = []
    measured = [p for p in endings if p["change_semitones"] is not None]
    for p in measured:
        if p["change_semitones"] < S.UPTALK_RISE_ST:
            continue
        kind, text = "unknown", None
        if words:
            near = [i for i, w in enumerate(words) if w["start"] < p["time"] - 0.02]
            if near:
                i = near[-1]
                # The recognizer puts the punctuation on the last word of the sentence.
                j = next((k for k in range(i, len(words)) if words[k]["text"][-1:] in ".?!"), None)
                question = j is not None and words[j]["text"].endswith("?")
                ends_here = words[i]["text"][-1:] in ".?!"
                kind = ("question" if question else "statement") if ends_here else "mid-sentence"
                text = " ".join(w["text"] for w in words[max(0, i - 4):i + 1])
        rises.append({**p, "kind": kind, "text": text})
    n = {k: sum(r["kind"] == k for r in rises) for k in ("statement", "mid-sentence", "question", "unknown")}
    count = n["statement"] + n["mid-sentence"] + n["unknown"]     # a question is meant to rise
    total = endings[-1]["time"] - endings[0]["phrase_start"] if endings else 0
    return {"measurable": bool(measured), "count": count, "per_minute": round(60 * count / total, 2) if total else None,
            "share_of_endings": round(count / len(measured), 3) if measured else None, "phrase_endings": len(endings),
            "phrase_endings_with_pitch": len(measured), "rises_by_kind": n, "rises": rises}
