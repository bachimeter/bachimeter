"""Pace and loudness."""
from __future__ import annotations

import numpy as np
import parselmouth
from scipy.signal import butter, find_peaks, sosfiltfilt

from . import settings as S
from .audio import HOP, Audio, level_db


def syllable_nuclei(a: Audio, f0: np.ndarray) -> np.ndarray:
    """Times of loudness peaks that are voiced: about one per syllable.

    Independent reimplementation of the idea in de Jong & Wempe (2009).
    It needs no transcript and tends to miss weak syllables. The 300-3300 Hz
    filter is their optional pre-processing step; it helps in echoing rooms.
    """
    x = sosfiltfilt(butter(4, [300, 3300], "band", fs=a.sr, output="sos"), a.x)
    it = parselmouth.Sound(x, a.sr).to_intensity(minimum_pitch=50, time_step=HOP)
    t, y = it.xs(), it.values[0]
    pk, _ = find_peaks(y, height=np.quantile(y, 0.99) - S.SILENCE_DB_BELOW_PEAK,
                       prominence=S.SYLLABLE_DIP_DB)
    keep = []
    for ti in t[pk]:
        i = int(round(ti / HOP))
        if np.isfinite(f0[max(0, i - 2):i + 3]).any():
            keep.append(ti)
    return np.array(keep)


def overlap(s, e, intervals) -> float:
    return sum(max(0.0, min(e, b) - max(s, a)) for a, b in intervals)


def pace(nuclei, intervals, spans, words, fillers) -> dict:
    total = intervals[-1][1] - intervals[0][0]
    talk = sum(e - s for s, e in intervals)
    filled = sum(f["end"] - f["start"] for f in fillers if f["counted"])
    if words:
        real = [w for w in words if not w["filler"]]
        times = np.array([(w["start"] + w["end"]) / 2 for w in real for _ in range(w["syllables"])])
        source = "transcript"
        talk_net = max(talk - filled, 0.1)
    else:
        times, source, talk_net = np.asarray(nuclei), "loudness peaks", talk
    win = []
    for s, e in spans:
        d = overlap(s, e, intervals)
        if d >= 3:
            win.append({"start": s, "end": e,
                        "syllables_per_s": round(float(((times >= s) & (times < e)).sum() / d), 2)})
    usual = np.median([w["syllables_per_s"] for w in win]) if win else 0
    rushed = []                                     # overlapping windows are joined
    for w in win:
        if w["syllables_per_s"] >= max(S.RUSH_RATIO * usual, S.RUSH_MIN_SYLLABLES):
            if rushed and w["start"] <= rushed[-1]["end"]:
                rushed[-1]["end"] = w["end"]
                rushed[-1]["syllables_per_s"] = max(rushed[-1]["syllables_per_s"], w["syllables_per_s"])
            else:
                rushed.append(dict(w))
    return {
        "measurable": True, "syllable_source": source,
        "rushed": rushed, "rushed_count": len(rushed),
        "rushed_share_of_time": round(sum(w["end"] - w["start"] for w in rushed) / total, 3),
        "syllables_per_s_without_pauses": round(len(times) / talk_net, 2),
        "syllables_per_s_with_pauses": round(len(times) / total, 2),
        "syllables_per_s_loudness_peaks": round(len(nuclei) / talk, 2),
        "words_per_minute": round(60 * len([w for w in words if not w["filler"]]) / total) if words else None,
        "windows": win,
    }


def loudness(a: Audio, intervals, spans) -> dict:
    db = level_db(a.x, a.sr, 0.05)
    mask = np.zeros(len(db), bool)
    for s, e in intervals:
        mask[int(s / HOP):int(e / HOP)] = True
    mask &= db > np.quantile(db, 0.99) - S.SILENCE_DB_BELOW_PEAK
    v = db[mask]
    win = []
    for s, e in spans:
        m = db[int(s / HOP):int(e / HOP)][mask[int(s / HOP):int(e / HOP)]]
        if len(m) >= 200:
            win.append({"start": s, "end": e, "mean_db": round(float(m.mean()), 1)})
    p10, p90 = np.quantile(v, [0.1, 0.9])
    return {"measurable": True, "mean_db_full_scale": round(float(v.mean()), 1),
            "sd_db": round(float(v.std()), 2), "range_10_90_db": round(float(p90 - p10), 1),
            "window_spread_db": round(float(np.ptp([w["mean_db"] for w in win])), 1) if win else None,
            "windows": win,
            "quiet_windows": [w for w in win if w["mean_db"] < np.mean([k["mean_db"] for k in win]) - S.QUIET_WINDOW_DB],
            "note": "The mean depends on mic distance and gain. Compare the spread, not the mean."}
