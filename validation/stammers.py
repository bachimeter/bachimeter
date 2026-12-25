"""Plant stammers and abrupt stops in fluent read speech, and count what is found.

    pip install pyarrow huggingface_hub && python validation/stammers.py

Each CMU ARCTIC speaker's sentences are joined into one recording. One copy is left alone, so
anything found there is a false alarm (or a real slip by the reader). In the other, a third of
the sentences get a stammer (the start of a word, or the whole word, said twice) and a third
get a stop of 0.65 to 0.9 s, either in the middle of a word or after a word such as "the".
"""
from __future__ import annotations

import random
import sys
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).parents[1]))
sys.path.insert(0, str(Path(__file__).parent))
import accents  # noqa: E402
from bachimeter import audio, pauses, stammers, words as W  # noqa: E402

CALIBRATED = ["bdl", "slt", "ksp", "awb"]          # the margin was chosen on these
SPEAKERS = ["clb", "rms", "jmk"]
SR = 16000


def join(items):
    x, ws, at = [], [], 0.0
    for y, w in items:
        ws += [{**v, "start": v["start"] + at, "end": v["end"] + at} for v in w]
        x += [y, np.random.default_rng(0).normal(0, 1e-4, int(0.4 * SR))]
        at += len(y) / SR + 0.4
    return audio.from_samples(np.concatenate(x), SR), ws


def measure(al, items):
    timed = []
    for y, w in items:                               # word times as the tool finds them
        r = al.align(y, w)
        if r:
            for i, s, e in r[0]:
                w[i]["start"], w[i]["end"] = s, e
        timed.append((y, w, r[1] if r else []))
    a, ws = join([t[:2] for t in timed])
    snd, at, n = [], 0.0, 0
    for y, w, p in timed:
        snd += [{**q, "start": q["start"] + at, "end": q["end"] + at, "word": q["word"] + n} for q in p]
        at += len(y) / SR + 0.4
        n += len(w)
    st = stammers.find(a, ws, [])
    p = pauses.detect(a, audio.speech_intervals(a), ws, [])
    return st["events"], stammers.abrupt(ws, snd, p, st)["events"], a.duration / 60


def plant(items, rng):
    out, marks, at = [], [], 0.0
    for n, (x, ws) in enumerate(items):
        ws = [dict(w) for w in ws]
        inner = [i for i in range(1, len(ws) - 1) if ws[i]["end"] - ws[i]["start"] > 0.25]
        y = x
        if n % 3 == 0 and inner:
            w = ws[rng.choice(inner)]
            whole = rng.random() < 0.5
            d = w["end"] - w["start"] if whole else rng.uniform(0.1, 0.18)
            s, e = int(w["start"] * SR), int((w["start"] + d) * SR)
            piece = x[s:e].copy()
            piece[:80] *= np.linspace(0, 1, 80)
            piece[-80:] *= np.linspace(1, 0, 80)
            gap = np.random.default_rng(0).normal(0, 1, int(rng.choice([0, .05, .12]) * SR)) * np.quantile(np.abs(x), .1)
            y = np.concatenate([x[:s], piece, gap, x[s:]])
            marks.append(("whole word twice" if whole else "word start twice", at + w["start"], at + w["start"] + 2 * d + .12))
        elif n % 3 == 1:
            lead = [i for i in range(1, len(ws) - 1) if W.clean(ws[i]["text"]) in stammers.LEADS_ON]
            middle = rng.random() < 0.5 or not lead
            pick = rng.choice(inner if middle and inner else lead or [1])
            w = ws[pick]
            t = (w["start"] + w["end"]) / 2 if middle else w["end"]
            c, d = int(t * SR), rng.uniform(0.65, 0.9)
            before = x[:c].copy()
            before[-80:] *= np.linspace(1, 0, 80)
            y = np.concatenate([before, np.random.default_rng(1).normal(0, 1, int(d * SR)) * np.quantile(np.abs(x), .05), x[c:]])
            marks.append(("stop inside a word" if middle else "stop after a leading word", at + t, at + t + d))
        out.append((y, ws))
        at += len(y) / SR + 0.4
    return out, marks


def one(k):
    al, items = W.Aligner(), []
    for text, x in accents.sentences(k):
        ws = W.prepare([{"text": t, "start": 0, "end": 0} for t in text.replace("--", " ").split() if W.clean(t)])
        r = al.align(x, ws)
        if r:
            for i, s, e in r[0]:
                ws[i]["start"], ws[i]["end"] = s, e
            items.append((x, ws))
    st, ab, minutes = measure(al, [(x, [dict(w) for w in ws]) for x, ws in items])
    changed, marks = plant(items, random.Random(k))
    st2, ab2, _ = measure(al, changed)
    hits = {}
    for kind, s, e in marks:
        ev = ab2 if kind.startswith("stop") else st2
        h = hits.setdefault(kind, [0, 0])
        h[1] += 1
        h[0] += any(v["start"] < e + .1 and v["end"] > s - .1 for v in ev)
    al.close()
    return k, minutes, st, ab, hits


def main():
    kinds = ["word start twice", "whole word twice", "stop inside a word", "stop after a leading word"]
    print(f"{'':6}{'minutes':>8}{'stammers':>10}{'stops':>7}  " + "".join(f"{k:>27}" for k in kinds))
    with ProcessPoolExecutor(4) as ex:
        for k, m, st, ab, hits in ex.map(one, SPEAKERS + CALIBRATED):
            print(f"{k:6}{m:8.1f}{len(st):10}{len(ab):7}  " + "".join(
                f"{'{} of {}'.format(*hits[q]) if q in hits else '-':>27}" for q in kinds), flush=True)
            for v in st:
                print("        ", v["text"], v["kind"], v.get("fit_gain"))


if __name__ == "__main__":
    main()
