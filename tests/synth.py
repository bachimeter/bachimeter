"""Artificial voices with known answers."""
import numpy as np
from scipy.signal import lfilter

SR = 44100


def resonate(x, formants, sr=SR):
    for f, bw in formants:
        r = np.exp(-np.pi * bw / sr)
        x = lfilter([1 - r], [1, -2 * r * np.cos(2 * np.pi * f / sr), r * r], x)
    return x


def voice(f0, formants=((600, 80), (1200, 100), (2500, 150), (3500, 200)), sr=SR):
    """f0: one value per sample. Pulses through resonances."""
    ph = np.cumsum(np.asarray(f0, float)) / sr
    src = np.diff(np.floor(ph), prepend=0)
    x = resonate(lfilter([1], [1, -0.95], src), formants, sr)
    return 0.3 * x / np.abs(x).max()


def fade(x, s=0.02, sr=SR):
    n = int(s * sr)
    w = np.ones(len(x))
    w[:n], w[-n:] = np.linspace(0, 1, n), np.linspace(1, 0, n)
    return x * w


def syllables(rate, seconds, f0, sr=SR):
    """A voice pulsing in loudness `rate` times a second."""
    n = int(seconds * sr)
    t = np.arange(n) / sr
    pitch = f0(t) if callable(f0) else np.full(n, float(f0))
    return voice(pitch, sr=sr) * (0.08 + 0.92 * np.sin(np.pi * rate * t) ** 2)


def silence(s, sr=SR):
    return np.random.default_rng(0).normal(0, 1e-5, int(s * sr))
