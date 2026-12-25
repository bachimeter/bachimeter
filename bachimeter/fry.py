"""Vocal fry: slow, separate, similar-looking voice pulses.

Follows the three tests of Ishi et al. (2008) as summarised in Drugman et al.
(2012): each pulse stands out in power, the signal around it does not repeat
quickly, and neighbouring pulses look alike. Plain signal processing.
"""
from __future__ import annotations

import numpy as np
from scipy.signal import butter, find_peaks, sosfiltfilt

from . import settings as S
from .audio import HOP, Audio, level_db


def detect(a: Audio, intervals) -> dict:
    sr = 16000
    x = sosfiltfilt(butter(4, [100, 1500], "band", fs=sr, output="sos"), a.x16)
    n, h = int(0.004 * sr), int(0.002 * sr)
    c = np.concatenate([[0.0], np.cumsum(x ** 2)])
    i = np.arange(0, len(x) - n, h)
    p = 10 * np.log10((c[i + n] - c[i]) / n + 1e-12)
    loud = level_db(a.x16, sr)
    floor = np.quantile(loud, 0.99) - S.SILENCE_DB_BELOW_PEAK - 8   # fry is quiet

    peaks, _ = find_peaks(p, prominence=S.FRY_POWER_PEAK_DB, wlen=int(0.06 / 0.002) | 1)
    pulses = []
    for k in peaks:
        mid = i[k] + n // 2
        j = min(int(mid / sr / HOP), len(loud) - 1)
        if loud[j] < floor or mid < 400 or mid + 400 > len(x):
            continue
        w = x[mid - 256:mid + 256]                     # 32 ms
        r = np.correlate(w, w, "full")[511:]
        lags = np.arange(len(r))
        r = r / (r[0] + 1e-12) * 512 / np.maximum(512 - lags, 1)
        lo, hi = int(0.002 * sr), int(0.0125 * sr)
        q, _ = find_peaks(r[lo:hi])
        if len(q) and _periodicity(r, q + lo, hi) > S.FRY_MAX_PERIODICITY:
            continue
        pulses.append(mid)

    groups, cur = [], []
    for m in pulses:
        if cur:
            gap = (m - cur[-1]) / sr
            if S.FRY_MIN_PULSE_GAP_S <= gap <= S.FRY_MAX_PULSE_GAP_S and \
                    _similar(x, cur[-1], m) >= S.FRY_MIN_PULSE_SIMILARITY:
                cur.append(m)
                continue
            groups.append(cur)
        cur = [m]
    if cur:
        groups.append(cur)
    ev = []
    for g in groups:
        if len(g) < S.FRY_MIN_PULSES:
            continue
        s, e = g[0] / sr, g[-1] / sr
        rate = (len(g) - 1) / (e - s)
        ev.append({"start": round(s, 2), "end": round(e, 2), "pulses_per_s": round(rate)})
    slow = [v for v in ev if v["pulses_per_s"] < S.FRY_MIN_RATE]
    ev = [v for v in ev if v["pulses_per_s"] >= S.FRY_MIN_RATE]
    talk = sum(b - a_ for a_, b in intervals)
    t = sum(v["end"] - v["start"] for v in ev)
    return {"measurable": True, "count": len(ev), "seconds": round(t, 2),
            "share_of_speech": round(t / talk, 4), "events": ev, "slower": slow}


def _periodicity(r, peaks, hi) -> float:
    """Weakest autocorrelation value over multiples of the strongest lag."""
    best = peaks[np.argmax(r[peaks])]
    vals = [r[max(0, k - 3):k + 4].max() for k in range(best, hi, best)]
    return float(min(vals))


def _similar(x, a, b) -> float:
    n = 80                                             # +-5 ms around each pulse
    u = x[a - n:a + n]
    best = 0.0
    for d in range(-40, 41):
        v = x[b - n + d:b + n + d]
        if len(v) == len(u):
            best = max(best, float(u @ v / (np.linalg.norm(u) * np.linalg.norm(v) + 1e-12)))
    return best
