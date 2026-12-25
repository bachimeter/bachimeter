"""Check the monotone to over-the-top range on TED talks, as they are and with pitch and push changed.

    pip install pyarrow huggingface_hub
    python validation/liveliness.py

Pitch movement is scaled around the speaker's own middle pitch, as in Traunmueller
& Eriksson (1995). Push is changed by tilting the sound's brightness, which leaves
the pitch alone. That is a stand-in for a pushed voice, not a recording of one.
"""
from __future__ import annotations

import io
import sys
from concurrent.futures import ProcessPoolExecutor
from math import gcd
from pathlib import Path

import numpy as np
import parselmouth
from parselmouth.praat import call
from scipy.signal import resample_poly

sys.path.insert(0, str(Path(__file__).parents[1]))
from bachimeter import audio, liveliness, pitch  # noqa: E402
from patterns import FILES  # noqa: E402

CHANGES = [(1, 0), (0.25, 0), (0.5, 0), (0.75, 0), (1.5, 0), (2, 0), (1, 6), (1.5, 6), (2, 6)]


def read(x, sr):
    a = audio.from_samples(x, sr)
    r = liveliness.detect(a, pitch.track(a))
    return r["typical_spread"], r["monotone"]["share_of_windows"], r["over_the_top"]["share_of_windows"]


def brighter(x, sr, db):
    """Raise everything above 1 kHz by db, with a smooth step from 700 to 1400 Hz."""
    f = np.fft.rfftfreq(len(x), 1 / sr)
    gain = db * np.clip(np.log2(np.maximum(f, 1) / 700), 0, 1)
    return np.fft.irfft(np.fft.rfft(x) * 10 ** (gain / 20), len(x))


def talk(job):
    import soundfile as sf
    name, group, raw = job
    y, sr = sf.read(io.BytesIO(raw))
    y = y if y.ndim == 1 else y.mean(1)
    if sr != 16000:
        g = gcd(sr, 16000)
        y, sr = resample_poly(y, 16000 // g, sr // g), 16000
    clips = [y[i * sr:(i + 180) * sr] for i in (60, 240, 420) if len(y) >= (i + 180) * sr]
    if not clips:
        return None
    plain = np.mean([read(c, sr) for c in clips], axis=0)
    x = clips[0][:90 * sr]
    snd = parselmouth.Sound(x, sr)
    m = call(snd, "To Manipulation", 0.01, 60, 500)
    tier = call(m, "Extract pitch tier")
    pts = [(call(tier, "Get time from index", i), call(tier, "Get value at index", i))
           for i in range(1, call(tier, "Get number of points") + 1)]
    mid = float(np.median([h for _, h in pts]))
    out = {}
    for scale, db in CHANGES:
        new = call("Create PitchTier", "p", 0, snd.duration)
        for t, h in pts:
            call(new, "Add point", t, float(np.clip(mid * (h / mid) ** scale, 50, 600)))
        call([m, new], "Replace pitch tier")
        out[scale, db] = read(brighter(call(m, "Get resynthesis (overlap-add)").values[0], sr, db), sr)
    return name, group, plain, out


if __name__ == "__main__":
    import pyarrow.parquet as pq
    from huggingface_hub import hf_hub_download
    jobs = []
    for group, f in FILES.items():
        for b in pq.ParquetFile(hf_hub_download("distil-whisper/tedlium-long-form", f, repo_type="dataset")).iter_batches(1):
            r = b.to_pylist()[0]
            jobs.append((r["speaker_id"], group, r["audio"]["bytes"]))
    with ProcessPoolExecutor(4) as ex:
        done = [d for d in ex.map(talk, jobs) if d]
    for group in FILES:
        p = np.array([d[2] for d in done if d[1] == group])
        print(f"TED, {group}: {len(p)} talks, monotone {p[:, 1].mean():.0%} ({p[:, 1].min():.0%}-{p[:, 1].max():.0%}), "
              f"over the top {p[:, 2].mean():.0%} ({p[:, 2].min():.0%}-{p[:, 2].max():.0%}) of windows")
    for c in CHANGES:
        v = np.array([d[3][c] for d in done if d[1] == "not used before"])
        print(f"pitch movement x{c[0]}, push {c[1]:+} dB: spread {np.median(v[:, 0]):.3f}, "
              f"monotone {v[:, 1].mean():.0%}, over the top {v[:, 2].mean():.0%}")
