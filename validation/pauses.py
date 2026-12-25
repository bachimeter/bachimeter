"""Plant pauses of known length between words that had none, and see which are found.

    python validation/pauses.py speech.wav --start 34 --end 100
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).parents[1]))
from bachimeter import analyze, audio  # noqa: E402

LENGTHS = [0.0, 0.1, 0.15, 0.2, 0.3, 0.5, 0.8]


def main():
    p = argparse.ArgumentParser()
    p.add_argument("recording")
    p.add_argument("--start", type=float, required=True)
    p.add_argument("--end", type=float, required=True)
    o = p.parse_args()
    a = audio.load(o.recording).cut(o.start, o.end)
    a.offset = 0.0
    r = analyze(a, start=0, jobs=4)
    w, sr = r["words"], a.sr
    taken = [e["start"] for e in r["features"]["pauses"]["events"]]
    ok = [i for i in range(1, len(w) - 1) if w[i + 1]["start"] - w[i]["end"] < 0.02
          and all(abs(t - w[i]["end"]) > 0.4 for t in taken)]
    spots = [ok[k] for k in range(0, len(ok), 3)]
    rng, x, out, last, planted, shift = np.random.default_rng(0), a.x, [], 0, [], 0.0
    floor = np.quantile(audio.level_db(x, sr), 0.02)
    for n, i in enumerate(spots):
        d = LENGTHS[n % len(LENGTHS)]
        c = int(w[i]["end"] * sr)
        m, before = int(d * sr), x[max(0, c - int(.05 * sr)):c]
        # The room keeps ringing: fade from the last sound to the background, 60 dB in 0.5 s.
        amp = np.sqrt(np.mean(before ** 2)) * 10 ** (-3 * np.arange(m) / sr / .5) + 10 ** (floor / 20)
        out += [x[last:c], rng.normal(0, 1, m) * amp]
        last = c
        planted.append((w[i]["end"] + shift, d, w[i]["text"]))
        shift += d
    y = np.concatenate(out + [x[last:]])
    got = analyze(audio.from_samples(y, sr), start=0, jobs=4)["features"]["pauses"]["events"]
    print(f"{'planted':>8}{'spots':>7}{'found':>7}   average length measured")
    for d in LENGTHS:
        hits, total = [], 0
        for t, k, _ in planted:
            if k == d:
                total += 1
                m = [e["seconds"] for e in got if e["start"] < t + d + .08 and e["end"] > t - .08]
                hits += m[:1]
        print(f"{d:>7}s{total:>7}{len(hits):>7}   {np.mean(hits) if hits else 0:.2f} s")


if __name__ == "__main__":
    main()
