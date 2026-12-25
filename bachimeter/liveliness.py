"""Where each stretch of the speech sits between monotone and over the top.

Every ten seconds the pitch spread is measured the way Hincks (2005) did it:
the standard deviation of pitch divided by its mean. Her listeners rated samples
below about 15% as monotone, so that is the lower line.

No study found gives an upper line. Wide pitch alone is not one either: a quiet,
expressive talker has it too. A stretch counts as over the top only when its
pitch spread is wider than nearly all of a set of TED talks AND the voice is
pushed at least as hard as in a typical one.
"""
from __future__ import annotations

import numpy as np
from scipy.signal import get_window

from . import settings as S
from .audio import HOP, Audio


def push(a: Audio) -> np.ndarray:
    """Energy at 1-5 kHz against 50 Hz-1 kHz, in dB, every 10 ms.

    A voice pushed harder gets brighter, not only louder, so this does not
    change with recording volume. It does change with the microphone's tone.
    """
    hop = int(HOP * 16000)
    # Same as scipy's stft, a few seconds at a time: stft itself can't take a whole speech in a browser.
    x, win, f = np.pad(a.x16, 256), get_window("hann", 512), np.fft.rfftfreq(512, 1 / 16000)
    x = np.pad(x, (0, -(len(x) - 512) % hop))
    first, high, low = np.arange(0, len(x) - 511, hop), [], []
    for i in range(0, len(first), 1000):
        p = np.abs(np.fft.rfft(x[first[i:i + 1000, None] + np.arange(512)] * win) / win.sum()) ** 2
        high.append(p[:, (f >= 1000) & (f < 5000)].sum(1))
        low.append(p[:, (f >= 50) & (f < 1000)].sum(1))
    high, low = np.concatenate(high), np.concatenate(low)
    return 10 * np.log10((high + 1e-15) / (low + 1e-15))


def measure(f0, bright) -> list[dict]:
    """Pitch spread and vocal push in overlapping windows with enough voiced speech."""
    n, size, step = min(len(f0), len(bright)), int(S.LIVELY_WINDOW_S / HOP), int(S.LIVELY_STEP_S / HOP)
    out = []
    for i in range(0, max(n - size, 0) + 1, step):
        w = f0[i:min(i + size, n)]
        ok = np.isfinite(w)
        if ok.sum() * HOP < S.LIVELY_MIN_VOICED_S:
            continue
        v = w[ok]
        out.append({"start": round(i * HOP, 2), "end": round(min(i + size, n) * HOP, 2),
                    "spread": round(float(v.std() / v.mean()), 3),
                    "push_db": round(float(bright[i:i + len(w)][ok].mean()), 1)})
    return out


def zone(w) -> str:
    if w["spread"] < S.MONOTONE_SPREAD:
        return "monotone"
    if w["spread"] <= S.OVER_SPREAD:
        return "between"
    return "over the top" if w["push_db"] >= S.OVER_PUSH_DB else "wide but not pushed"


def detect(a: Audio, f0) -> dict:
    win = measure(f0, push(a))
    if not win:
        return {"measurable": False, "reason": "Too little voiced speech."}
    for w in win:
        w["zone"] = zone(w)

    def stretches(name):
        ev = []
        for w in win:
            if w["zone"] != name:
                continue
            if ev and w["start"] <= ev[-1]["end"]:      # overlapping windows are one stretch
                ev[-1]["end"] = w["end"]
                ev[-1]["_"].append(w)
            else:
                ev.append({"start": w["start"], "end": w["end"], "_": [w]})
        for v in ev:
            k = v.pop("_")
            v["spread"] = round(float(np.mean([w["spread"] for w in k])), 3)
            v["push_db"] = round(float(np.mean([w["push_db"] for w in k])), 1)
        return {"count": len(ev), "share_of_windows": round(sum(w["zone"] == name for w in win) / len(win), 3),
                "events": ev}

    return {"measurable": True,
            "typical_spread": round(float(np.median([w["spread"] for w in win])), 3),
            "typical_push_db": round(float(np.median([w["push_db"] for w in win])), 1),
            "monotone": stretches("monotone"), "over_the_top": stretches("over the top"),
            "wide_not_pushed_share": round(sum(w["zone"] == "wide but not pushed" for w in win) / len(win), 3),
            "windows": win}
