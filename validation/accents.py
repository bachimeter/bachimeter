"""Check the accent and lisp detectors on CMU ARCTIC speakers with documented accents.

    pip install pyarrow huggingface_hub && python validation/accents.py

Downloads about 20 sentences each. Lisps are planted: every clear S is overwritten with a
TH or SH taken from the same speaker.
"""
from __future__ import annotations

import io
import sys
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).parents[1]))
from bachimeter import accent, settings, words as W  # noqa: E402

SPEAKERS = {"bdl": "US", "slt": "US", "clb": "US", "rms": "US", "jmk": "Canadian", "awb": "Scottish", "ksp": "Indian"}
FIRST, LAST = 40, 60       # sentences 0-39 were used to choose the rules and margin


def sentences(k):
    import pyarrow.parquet as pq
    import soundfile as sf
    from huggingface_hub import HfFileSystem
    fs = HfFileSystem()
    f = next(f for f in fs.ls("datasets/MikhailT/cmu-arctic/data", detail=False) if f"/{k}-" in f)
    for r in pq.ParquetFile(fs.open(f)).read_row_group(0).slice(FIRST, LAST - FIRST).to_pylist():
        yield r["text"], sf.read(io.BytesIO(r["audio"]["bytes"]))[0]


def fit(y, n):
    """Stretch a hiss to n samples by overlapping copies."""
    out, h = np.zeros(n + len(y)), max(len(y) // 2, 1)
    w = np.hanning(len(y))
    for i in range(-h, n, h):
        a = max(i, 0)
        out[a:i + len(y)] += (y * w)[a - i:]
    return out[:n]


def rates(al, items):
    r = [f for x, ws in items for f in accent.compare(al, x, ws)]
    out = []
    for g in ("accent", "lisp"):
        c = [f for f in r if any(accent.RULES[t][0] == g for t in f["tried"])]
        h = [f for f in c if f["rule"] is not None and accent.RULES[f["rule"]][0] == g and f["margin"] > (settings.ACCENT_MARGIN if g == "accent" else settings.SWAP_MARGIN)]
        out.append(f"{len(h):3}/{len(c):<4}{len(h) / max(len(c), 1):5.0%}")
    return out


def one(k):
    al, items, bank, slots = W.Aligner(), [], {"TH": [], "SH": []}, []
    for text, x in sentences(k):
        ws = W.prepare([{"text": t, "start": 0, "end": 0} for t in text.lower().replace("--", " ").split() if W.clean(t)])
        r = al.align(x, ws)
        if not r:
            continue
        for i, s, e in r[0]:
            ws[i]["start"], ws[i]["end"] = s, e
        for p in r[1]:
            a, b = int(p["start"] * 16000), int(p["end"] * 16000)
            if b - a >= 800:
                if p["phone"] in bank:
                    bank[p["phone"]].append(x[a + 160:b - 160])
                elif p["phone"] == "S":
                    slots.append((len(items), a, b))
        items.append((x, ws))
    row = [k, SPEAKERS[k]] + rates(al, items)
    for ph in ("TH", "SH"):
        new = [(x.copy(), ws) for x, ws in items]
        for n, (i, a, b) in enumerate(slots):
            new[i][0][a:b] = fit(bank[ph][n % len(bank[ph])], b - a)
        row.append(rates(al, new)[1])
    return row


if __name__ == "__main__":
    print(f"{'speaker':<9}{'accent':<11}{'accent words':<16}{'S/Z flagged':<16}{'S made TH':<16}S made SH")
    with ProcessPoolExecutor(4) as ex:
        for r in ex.map(one, SPEAKERS):
            print(f"{r[0]:<9}{r[1]:<11}" + "".join(f"{c:<16}" for c in r[2:]), flush=True)
