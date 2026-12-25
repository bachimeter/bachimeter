"""Every pause: how long, and where in the sentence. No judgement of good or bad.

Silence alone is not a pause: the mouth closes for about 0.1 s inside words like "actor".
With a transcript, a silence counts only where the aligner found a break between two words,
or where it is too long to be a consonant.
"""
from __future__ import annotations

import numpy as np

from . import settings as S
from .audio import HOP, Audio, level_db, runs

BANDS = [(0, 0.25), (0.25, 0.5), (0.5, 1.0), (1.0, None)]


def silences(a: Audio) -> list[tuple[float, float]]:
    db = level_db(a.x, a.sr)
    return [(s * HOP, e * HOP) for s, e in runs(db < np.quantile(db, 0.99) - S.PAUSE_DB_BELOW_PEAK)]


def place(text: str) -> str:
    end = text.rstrip("\"')")[-1:]
    return "sentence end" if end in ".?!" else "comma or clause" if end in ",;:" else "inside a phrase"


def detect(a: Audio, intervals, words, fillers) -> dict:
    first, last = intervals[0][0], intervals[-1][1]
    quiet = [(s, e) for s, e in silences(a) if s > first and e < last and e - s >= 0.03]
    found = []
    if words:
        db = level_db(a.x, a.sr)
        used = set()
        for i, (p, n) in enumerate(zip(words, words[1:])):
            gap = n["start"] - p["end"]
            mid_p, mid_n = (p["start"] + p["end"]) / 2, (n["start"] + n["end"]) / 2
            near = []
            for k, (s, e) in enumerate(quiet):
                if k in used or e <= mid_p or s >= mid_n:
                    continue
                between = min(e, n["start"]) - max(s, p["end"])
                touches = s <= n["start"] + 0.05 and e >= p["end"] - 0.05
                if (gap >= 0.03 and between > 0) or (e - s >= S.PAUSE_SURE_S and touches):
                    near.append(k)
            # Room echo hides the start of a pause, so a break between words also counts
            # when the sound drops well below both neighbours without reaching silence.
            g0, g1 = int(p["end"] / HOP), int(n["start"] / HOP)
            heard = min(np.median(db[int(w["start"] / HOP):int(w["end"] / HOP) + 1]) for w in (p, n))
            drop = gap >= S.PAUSE_MIN_S - 1e-9 and db[g0:g1 + 1].min() < heard - S.PAUSE_LOCAL_DROP_DB \
                and not any(f["counted"] and f["start"] < n["start"] and f["end"] > p["end"] for f in fillers)
            if not near and not drop:
                continue
            used.update(near)
            if drop:
                s = min([p["end"]] + [quiet[k][0] for k in near])
                e = max([n["start"]] + [quiet[k][1] for k in near])
                found.append((s, e, i))
                continue
            # Breaths and clicks split a silence; join the parts unless a filler sits between.
            parts = [list(quiet[near[0]])]
            for k in near[1:]:
                s, e = quiet[k]
                if any(f["counted"] and f["start"] < s and f["end"] > parts[-1][1] for f in fillers):
                    parts.append([s, e])
                else:
                    parts[-1][1] = e
            found += [(s, e, i) for s, e in parts if e - s >= S.PAUSE_MIN_S - 1e-9]
        # A long silence is a pause even where the word timing is off.
        for k, (s, e) in enumerate(quiet):
            if k not in used and e - s >= S.MIN_PAUSE_S:
                i = max((j for j, w in enumerate(words) if (w["start"] + w["end"]) / 2 < (s + e) / 2), default=0)
                found.append((s, e, i))
        found.sort()
    else:
        found = [(s, e, None) for s, e in quiet if e - s >= max(S.PAUSE_MIN_S, S.PAUSE_SURE_S)]

    ev = [{"start": round(s, 2), "end": round(e, 2), "seconds": round(e - s, 2),
           "after_word": i, "place": place(words[i]["text"]) if i is not None else "unknown"} for s, e, i in found]
    d = np.array([v["seconds"] for v in ev])
    total = last - first
    where = [v["place"] for v in ev]
    return {
        "measurable": True, "count": len(ev), "per_minute": round(60 * len(ev) / total, 1),
        "total_s": round(float(d.sum()), 2), "share_of_time": round(float(d.sum()) / total, 3),
        "mean_s": round(float(d.mean()), 2) if len(d) else None,
        "median_s": round(float(np.median(d)), 2) if len(d) else None,
        "longest_s": round(float(d.max()), 2) if len(d) else None,
        "by_length": [{"from_s": lo, "to_s": hi, "count": int(((d >= lo) & (d < (hi or 1e9))).sum())} for lo, hi in BANDS],
        "by_place": {k: where.count(k) for k in ("sentence end", "comma or clause", "inside a phrase", "unknown") if k in where},
        "sentences": sum(place(w["text"]) == "sentence end" for w in words) if words else None,
        "shortest_counted_s": S.PAUSE_MIN_S if words else max(S.PAUSE_MIN_S, S.PAUSE_SURE_S), "events": ev}
