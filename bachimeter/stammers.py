"""Stammers and possible abrupt stops.

A stammer is a restart: the first sounds of a word said before the whole word, or a word or
phrase said again. Speech-to-text usually tidies these away, so the sound is lined up twice,
with every word said once and with restarts allowed, and the better fit is kept.

An abrupt stop is a pause inside a phrase that the voice did not prepare for. Before a planned
break speakers stretch the last syllable; a stop without that stretch, after a word that leads
into the next one ("the", "of"), in the middle of a word or beside a stammer is listed. Code
cannot know whether the speaker wanted it, so these are always called possible.
"""
from __future__ import annotations

import numpy as np

from . import settings as S
from . import words as W
from .audio import Audio
from .run import run

LEADS_ON = set("a an the of to and but or nor for in on at by with from into than as if because that which who "
               "whose my your his her its our their this these those i we he she they is are was were be".split())
STARTS_CLAUSE = set("and but or so because that which who whose where when while whilst if as than to for "
                    "with by from over under instead regardless whether although though until since".split())


def groups(words) -> list[tuple[int, int]]:
    """Cut the transcript at small breaks into pieces of about three to six seconds."""
    out, i = [], 0
    for j in range(len(words)):
        if j + 1 == len(words):
            out.append((i, j + 1))
            break
        long = words[j]["end"] - words[i]["start"]
        gap = words[j + 1]["start"] - words[j]["end"]
        if long > 6 or long > 3 and gap >= S.PAUSE_MIN_S or gap > 1.5:
            out.append((i, j + 1))
            i = j + 1
    return out


def check_piece(job):
    x16, ws = job
    al = W.Aligner()
    try:
        return al.restarts(x16, ws)
    finally:
        al.close()


def find(a: Audio, words, fillers, jobs=1) -> dict:
    return run(find_steps(a, words, fillers), jobs=jobs)


def find_steps(a: Audio, words, fillers):
    """A generator like analyze.steps(): hands out the pieces, returns the result."""
    todo = []
    for i, j in groups(words):
        s = max(words[i - 1]["end"] if i else 0, words[i]["start"] - 1.0)
        e = min(words[j]["start"] if j < len(words) else a.duration, words[j - 1]["end"] + 0.5)
        todo.append((i, s, (a.x16[int(s * 16000):int(e * 16000)], words[i:j])))
    done = yield "map", check_piece, [t[2] for t in todo]
    heard, unchecked = [], 0
    for (i, s, (_, ws)), r in zip(todo, done):
        unchecked += len(ws) if r is None else 0
        for v in r or []:
            if v["gain"] >= S.STAMMER_MIN_GAIN and v["end"] - v["start"] >= S.STAMMER_MIN_S:
                heard.append({"start": s + v["start"], "end": s + v["end"], "kind": v["kind"], "source": "heard",
                              "first": i + v["first"], "last": i + v["last"], "fit_gain": round(v["gain"])})
    # Restarts of one word count once, however many times its start was said, and so do overlapping ones.
    ev = []
    for v in sorted(heard, key=lambda v: v["start"]):
        if ev and (v["start"] < ev[-1]["end"] or v["first"] <= ev[-1]["last"] and v["start"] - ev[-1]["end"] < 0.3):
            ev[-1].update(end=max(v["end"], ev[-1]["end"]), last=max(v["last"], ev[-1]["last"]),
                          fit_gain=max(v["fit_gain"], ev[-1]["fit_gain"]))
        else:
            ev.append(v)
    ev = [v for v in ev if not any(f["counted"] and min(f["end"], v["end"]) - max(f["start"], v["start"])
                                   > 0.5 * (v["end"] - v["start"]) for f in fillers)]
    # Repeats that speech-to-text did write down. Over a sentence break they are not restarts.
    t = [W.clean(w["text"]) for w in words]
    i = 0
    while i < len(t):
        for n in (3, 2, 1):
            same = t[i:i + n] == t[i + n:i + 2 * n] and len(t[i + n:i + 2 * n]) == n
            if same and not any(w["filler"] or w["text"][-1] in ".?!,;:" for w in words[i:i + n]):
                ev.append({"start": words[i]["start"], "end": words[i + n - 1]["end"], "source": "transcribed",
                           "kind": "word repeated" if n == 1 else "words repeated", "first": i, "last": i + n - 1})
                i += n - 1
                break
        i += 1
    ev.sort(key=lambda v: v["start"])
    total = (words[-1]["end"] - words[0]["start"]) / 60
    for v in ev:
        v["text"] = " ".join(w["text"].strip(".,?!;:") for w in words[v.pop("first"):v["last"] + 1])
        v["word"] = v.pop("last")
        v["start"], v["end"] = round(v["start"], 2), round(v["end"], 2)
    return {"measurable": True, "count": len(ev), "per_minute": round(len(ev) / total, 2),
            "words_not_checked": unchecked, "events": ev}


def stretch(sounds) -> dict[int, float]:
    """Length of each word's last syllable ending, against this speaker's usual for those sounds."""
    usual, per = {}, {}
    for p in sounds:
        usual.setdefault(p["phone"], []).append(p["end"] - p["start"])
        per.setdefault(p["word"], []).append(p)
    usual = {k: float(np.median(v)) for k, v in usual.items()}
    out = {}
    for i, ph in per.items():
        v = [j for j, p in enumerate(ph) if p["phone"] in W.VOWELS]
        if v:
            r = ph[v[-1]:]
            out[i] = float(sum(p["end"] - p["start"] for p in r) / sum(usual[p["phone"]] for p in r))
    return out


def abrupt(words, sounds, pauses, stammers) -> dict:
    held, ev = stretch(sounds), []
    for p in pauses["events"]:
        i = p["after_word"]
        if p["seconds"] < S.ABRUPT_MIN_S or i is None or i + 1 >= len(words):
            continue
        this, after = W.clean(words[i]["text"]), W.clean(words[i + 1]["text"])
        inside = any(w["start"] + 0.08 < p["start"] and p["end"] < w["end"] - 0.08 for w in words[i:i + 2])
        why = []
        if inside:
            why.append("in the middle of a word")
        if any(v["start"] - 0.15 <= p["end"] and v["end"] + 0.15 >= p["start"] for v in stammers["events"]):
            why.append("beside a stammer")
        if p["place"] == "inside a phrase":
            if this in LEADS_ON:
                why.append(f"right after \"{words[i]['text'].strip('.,?!;:')}\"")
            elif held.get(i, 9) < S.ABRUPT_MAX_STRETCH and after not in STARTS_CLAUSE:
                why.append("the last word was not stretched as before a planned pause")
        if why:
            ev.append({"start": p["start"], "end": p["end"], "seconds": p["seconds"], "after_word": i,
                       "text": words[i]["text"].strip(".,?!;:"), "why": why,
                       "last_syllable_stretch": round(held[i], 2) if i in held else None})
    total = (words[-1]["end"] - words[0]["start"]) / 60
    return {"measurable": True, "count": len(ev), "per_minute": round(len(ev) / total, 2),
            "certainty": "possible", "events": ev}
