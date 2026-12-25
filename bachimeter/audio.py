"""Load a recording, find where speech is, and pick the main speech."""
from __future__ import annotations

import os
from dataclasses import dataclass, field
from math import gcd

import numpy as np
import soundfile as sf
from scipy.signal import resample_poly, welch

from . import settings as S

HOP = 0.01


@dataclass
class Audio:
    x: np.ndarray          # mono, original sample rate
    sr: int
    x16: np.ndarray        # mono, 16 kHz (speech recognition, fry)
    offset: float = 0.0    # seconds cut from the front of the file
    quality: dict = field(default_factory=dict)

    @property
    def duration(self) -> float:
        return len(self.x) / self.sr

    def cut(self, start: float, end: float) -> "Audio":
        a, b = int(start * self.sr), int(end * self.sr)
        a16, b16 = int(start * 16000), int(end * 16000)
        return Audio(self.x[a:b], self.sr, self.x16[a16:b16], self.offset + start, self.quality)


def from_samples(x: np.ndarray, sr: int) -> Audio:
    x = np.asarray(x, dtype=np.float64)
    if x.ndim == 2:
        x = x.mean(axis=1)
    if sr < 8000:
        raise ValueError(f"Sample rate {sr} Hz is too low; record at 44100 Hz.")
    g = gcd(sr, 16000)
    x16 = resample_poly(x, 16000 // g, sr // g) if sr != 16000 else x.copy()
    return Audio(x, sr, x16)


def decode(path: str) -> tuple[np.ndarray, int]:
    """Any format FFmpeg knows, through PyAV, which carries its own copy of FFmpeg."""
    try:
        import av
    except ImportError:                             # the browser version has no PyAV
        raise ValueError("This file could not be read as audio.") from None
    try:
        with av.open(str(path)) as f:
            if not f.streams.audio:
                raise ValueError("This file has no sound in it.")
            to, parts = None, []
            for frame in f.decode(audio=0):         # the sound's own rate and channels are kept
                to = to or av.AudioResampler(format="fltp", layout=frame.layout.name, rate=frame.sample_rate)
                parts += [q.to_ndarray() for q in to.resample(frame)]
            if not parts:
                raise ValueError("This file has no sound in it.")
            parts += [q.to_ndarray() for q in to.resample(None)]
            return np.concatenate(parts, axis=1).T, to.rate
    except (av.FFmpegError, UnicodeDecodeError):
        raise ValueError("This file could not be read as audio.") from None


def load(path: str) -> Audio:
    if not os.path.exists(path):
        raise FileNotFoundError(path)
    try:
        x, sr = sf.read(path, always_2d=True)
    except sf.LibsndfileError:
        x, sr = decode(path)                        # m4a, aac, wma, phone and video files
    if len(x) < sr:
        raise ValueError("The recording is shorter than one second.")
    if not np.any(np.abs(x) > 1e-5):
        raise ValueError("The recording is silent.")
    return from_samples(x, sr)


def level_db(x: np.ndarray, sr: int, win: float = 0.03) -> np.ndarray:
    """RMS level every 10 ms, in dB relative to digital full scale."""
    n, h = int(win * sr), int(round(HOP * sr))
    c = np.concatenate([[0.0], np.cumsum(np.pad(x, (n // 2, n)) ** 2)])
    i = (np.arange(int(len(x) / sr / HOP)) * HOP * sr).astype(int)
    return 10 * np.log10(np.maximum((c[i + n] - c[i]) / n, 1e-12))


def runs(mask: np.ndarray) -> list[tuple[int, int]]:
    """[start, end) index pairs of the True stretches."""
    d = np.diff(np.concatenate([[0], np.asarray(mask, dtype=int), [0]]))
    return list(zip(np.flatnonzero(d == 1), np.flatnonzero(d == -1)))


def speech_intervals(a: Audio) -> list[tuple[float, float]]:
    """Stretches of speech separated by pauses of at least MIN_PAUSE_S."""
    db = level_db(a.x, a.sr)
    on = db > np.quantile(db, 0.99) - S.PAUSE_DB_BELOW_PEAK
    r = [(s, e) for s, e in runs(on) if (e - s) * HOP >= S.MIN_SPEECH_BLIP_S]
    out: list[list[int]] = []
    for s, e in r:
        if out and (s - out[-1][1]) * HOP < S.MIN_PAUSE_S:
            out[-1][1] = e
        else:
            out.append([s, e])
    return [(s * HOP, e * HOP) for s, e in out]


def sections(a: Audio) -> list[tuple[float, float]]:
    """Group speech into blocks divided by long silences (speech vs. questioning)."""
    out: list[list[float]] = []
    for s, e in speech_intervals(a):
        if out and s - out[-1][1] < S.SECTION_GAP_S:
            out[-1][1] = e
        else:
            out.append([s, e])
    return [(s, e) for s, e in out]


def measure_quality(a: Audio, speech: list[tuple[float, float]]) -> dict:
    f, p = welch(a.x, a.sr, nperseg=4096)
    step = 500
    bands = [(lo, 10 * np.log10(p[(f >= lo) & (f < lo + step)].mean() + 1e-20))
             for lo in range(0, a.sr // 2 - step + 1, step)]
    top = max(v for _, v in bands)
    bandwidth = max(lo + step for lo, v in bands if v > top - 65)
    db = level_db(a.x, a.sr)
    mask = np.zeros(len(db), bool)
    for s, e in speech:
        mask[int(s / HOP):int(e / HOP)] = True
    gap = float(np.median(db[mask]) - np.median(db[~mask])) if (~mask).sum() > 20 else None
    clipped = float(np.mean(np.abs(a.x) >= 0.999))
    warn = []
    if bandwidth < S.SIBILANT_MIN_BANDWIDTH_HZ:
        warn.append(f"The recording holds no sound above {bandwidth/1000:.1f} kHz, so S/SH is not measured.")
    if clipped > 1e-4:
        warn.append("The recording is clipped (too loud for the mic), which distorts most measurements.")
    if gap is not None and gap < 15:
        warn.append("Background noise is close to the speech level; treat all results with caution.")
    return {"sample_rate_hz": a.sr, "bandwidth_hz": int(bandwidth),
            "speech_above_background_db": None if gap is None else round(gap, 1),
            "clipped_fraction": clipped, "warnings": warn}
