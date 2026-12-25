"""Plant one known flaw at a time in a real recording and check the right number moves.

    python validation/planted.py speech.wav --start 90 --end 140

This is a machine version of step 1 of the validation plan. It does not replace
real debaters reading with deliberate flaws, and it says nothing about quality.
"""
from __future__ import annotations

import argparse
import sys
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
import parselmouth
from parselmouth.praat import call
from scipy.signal import fftconvolve

sys.path[:0] = [str(Path(__file__).parents[1]), str(Path(__file__).parents[1] / "tests")]
from synth import fade, voice  # noqa: E402

from bachimeter import analyze, audio, pitch  # noqa: E402


def manipulate(x, sr, f):
    s = parselmouth.Sound(x, sr)
    m = call(s, "To Manipulation", 0.01, 75, 500)
    f(m, s)
    return call(m, "Get resynthesis (overlap-add)").values[0]


def scale_pitch(k):
    def f(m, s):
        t = call(m, "Extract pitch tier")
        mean = call(t, "Get mean (points)", 0, 0)
        call(t, "Formula", f"{mean} * (self / {mean}) ^ {k}")
        call([m, t], "Replace pitch tier")
    return f


def faster(k):
    def f(m, s):
        d = call("Create DurationTier", "d", 0, s.duration)
        call(d, "Add point", 0.01, 1 / k)
        call([m, d], "Replace duration tier")
    return f


def raise_endings(ends, st):
    def f(m, s):
        t = call(m, "Extract pitch tier")
        for e in ends:
            p0 = call(t, "Get value at time", e - 0.35)
            call(t, "Remove points between", e - 0.35, e + 0.1)
            call(t, "Add point", e - 0.35, p0)
            call(t, "Add point", e, p0 * 2 ** (st / 12))
        call([m, t], "Replace pitch tier")
    return f


def variants(x, sr):
    a = audio.from_samples(x, sr)
    iv = audio.speech_intervals(a)
    f0 = pitch.track(a)
    med = float(np.nanmedian(f0))
    rms = np.sqrt(np.mean(x ** 2))
    gaps = [((p[1] + q[0]) / 2) for p, q in zip(iv, iv[1:])]
    voiced = np.flatnonzero(np.isfinite(f0)) * audio.HOP
    # Raise the endings that do not already rise, up to their last voiced moment.
    ends = [float(voiced[voiced <= p["time"]][-1]) for p in pitch.phrase_endings(f0, iv)[:-1]
            if p["change_semitones"] is not None and p["change_semitones"] < 1]

    def insert(sounds):
        out, last = [], 0
        for t, y in zip(gaps, sounds):
            k = int(t * sr)
            out += [x[last:k], np.zeros(int(.12 * sr)), y, np.zeros(int(.12 * sr))]
            last = k
        return np.concatenate(out + [x[last:]])

    def uh():
        n = int(0.42 * sr)
        y = fade(voice(np.linspace(med, med * .97, n), ((620, 80), (1200, 90), (2500, 150), (3400, 200)), sr), .04, sr)
        return y * rms * 1.3 / np.sqrt(np.mean(y ** 2))

    def creak():
        n = int(0.45 * sr)
        y = fade(voice(np.linspace(48, 34, n), ((620, 80), (1200, 90), (2500, 150), (3400, 200)), sr), .02, sr)
        return y * rms * 0.7 / np.sqrt(np.mean(y ** 2))

    rng = np.random.default_rng(0)
    tail = rng.normal(0, 1, int(.5 * sr)) * np.exp(-np.arange(int(.5 * sr)) / sr / .07)
    wet = fftconvolve(x, tail)[:len(x)]
    k = min(5, len(gaps))
    smooth = np.sqrt(np.convolve(x ** 2, np.ones(int(.1 * sr)) / int(.1 * sr), "same") + 1e-8)
    return {
        "original": (x, ""),
        "monotone (pitch movement cut to 30%)": (manipulate(x, sr, scale_pitch(.3)), "pitch"),
        "25% faster": (manipulate(x, sr, faster(1.25)), "pace"),
        f"{k} 'uh' sounds added": (insert([uh()] * k), "fillers"),
        f"{len(ends)} phrase endings raised 14 st": (manipulate(x, sr, raise_endings(ends, 14)), "rises"),
        f"{k} creaky stretches added": (insert([creak()] * k), "fry"),
        "loudness evened out": (x / smooth ** .7 * .05, "loud sd"),
        "20 dB quieter": (x * .1, "nothing"),
        "extra room echo": (x + wet * rms / np.sqrt(np.mean(wet ** 2)) * .4, "nothing"),
        "S muffled (above 5 kHz removed 20 dB)": (muffle(x, sr), "s-sh"),
    }


def muffle(x, sr):
    X = np.fft.rfft(x)
    f = np.fft.rfftfreq(len(x), 1 / sr)
    return np.fft.irfft(X * 10 ** (-np.clip((f - 4000) / 1000, 0, 1)), len(x))


def one(job):
    import os
    os.environ["OMP_NUM_THREADS"] = "1"
    name, x, sr, expect = job
    f = analyze(audio.from_samples(x, sr), start=0)["features"]
    u = f["uptalk"]["rises_by_kind"]
    return [name, expect, f["pitch_variation"]["sd_semitones"], f["pace"]["syllables_per_s_without_pauses"],
            f["pace"]["syllables_per_s_loudness_peaks"], f["fillers"]["count"], sum(u.values()),
            f["vocal_fry"]["count"], f["loudness"]["sd_db"], f["enunciation"].get("vowel_space_bark2"),
            f["enunciation"].get("sound_match_median"), f["lisp"].get("distance", {}).get("difference_khz")]


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("recording")
    p.add_argument("--start", type=float, default=0)
    p.add_argument("--end", type=float)
    p.add_argument("--jobs", type=int, default=4)
    o = p.parse_args()
    a = audio.load(o.recording)
    a = a.cut(o.start, min(o.end or a.duration, a.duration))
    jobs = [(n, x, a.sr, e) for n, (x, e) in variants(a.x, a.sr).items()]
    print(f"{'version':<40}{'should move':<12}" + "".join(
        f"{h:>9}" for h in ("pitch", "pace", "pace(dB)", "fillers", "rises", "fry", "loud sd", "vowels", "match", "s-sh")))
    with ProcessPoolExecutor(o.jobs) as ex:
        for r in ex.map(one, jobs):
            print(f"{r[0]:<40}{r[1]:<12}" + "".join(f"{str(v):>9}" for v in r[2:]), flush=True)
