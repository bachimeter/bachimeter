"""Compare the emphasized words with words that people marked.

    pip install pyarrow huggingface_hub
    python validation/emphasis.py

StressPresso (4 speakers): short sentences read with the stress on a chosen word.
Morrison et al. 2024 (LibriTTS audiobooks): at least eight listeners marked the words that
stood out. Downloads about 1.5 GB. Each speaker's sentences are joined into one recording.
StressPresso is licensed for non-commercial use, so it is used here only for checking.
"""
from __future__ import annotations

import io
import json
import sys
import urllib.request
from concurrent.futures import ProcessPoolExecutor, ThreadPoolExecutor
from math import gcd
from pathlib import Path

import numpy as np
from scipy.signal import resample_poly
from scipy.stats import rankdata

sys.path.insert(0, str(Path(__file__).parents[1]))
from bachimeter import audio, emphasis, pitch, settings as S, words as W  # noqa: E402

MARKS = "https://zenodo.org/api/records/10402793/files/libritts-emphasis-annotations.json/content"
CALIBRATED = {"ex01", "ex03", "1355", "3664", "40", "4397", "460", "5163", "6437", "696", "8123"}


def strengths(job):
    name, sr, items = job
    x, ws, snd, mark, sentence, t, al = [], [], [], [], [], 0.0, W.Aligner()
    g = gcd(sr, 16000)
    for k, (y, text, m) in enumerate(items):
        w = W.prepare([{"text": q} for q in text])
        r = al.align(resample_poly(np.asarray(y, float), 16000 // g, sr // g), w)
        if r is None:
            continue
        for i, s, e in r[0]:
            w[i]["start"], w[i]["end"] = t + s, t + e
        snd += [{**p, "start": t + p["start"], "end": t + p["end"], "word": len(ws) + p["word"]} for p in r[1]]
        ws, mark, sentence = ws + w, mark + list(m), sentence + [k] * len(w)
        x += [y, np.zeros(int(0.6 * sr))]
        t += len(y) / sr + int(0.6 * sr) / sr
    al.close()
    x = np.concatenate(x)
    a = audio.from_samples(x + np.random.default_rng(0).normal(0, 1e-5, len(x)), sr)
    c = emphasis.measure(a, pitch.track(a), ws, snd)
    return name, emphasis.strength(c, ws), np.array(mark), np.array(sentence)


def stresspresso():
    import pyarrow.parquet as pq
    from huggingface_hub import hf_hub_download
    out = {}
    f = hf_hub_download("slprl/StressPresso", "data/test-00000-of-00001.parquet", repo_type="dataset")
    for r in pq.read_table(f).to_pylist():
        out.setdefault(r["metadata"]["speaker_id"], []).append(
            (np.array(r["audio"]["array"], dtype="f4"), r["transcription"].split(), r["stress_pattern"]["binary"]))
    return [(k, 48000, v) for k, v in out.items()]


def libritts():
    import pyarrow.parquet as pq
    import soundfile as sf
    from huggingface_hub import HfFileSystem
    heard = {}
    for batch in json.load(urllib.request.urlopen(MARKS)).values():
        for u in batch["annotations"]:
            if len(u["score"]) == len(u["words"]):
                heard.setdefault(u["stem"], ([w[0] for w in u["words"]], []))[1].append(u["score"])
    heard = {k: v for k, v in heard.items() if len(v[1]) >= 8}
    fs, out = HfFileSystem(), {}

    def part(i):
        p = pq.ParquetFile(fs.open("datasets/mythicinfinity/libritts/data/train.clean.100/"
                                   f"train.clean.100-{i:05d}-of-00018.parquet", block_size=2 ** 22))
        return [r for g in range(p.num_row_groups)
                if any(k in heard for k in p.read_row_group(g, columns=["id"]).column(0).to_pylist())
                for r in p.read_row_group(g, columns=["id", "audio"]).to_pylist() if r["id"] in heard]

    with ThreadPoolExecutor(6) as ex:
        rows = sorted((r for l in ex.map(part, range(18)) for r in l), key=lambda r: r["id"])
    for r in rows:
        y, sr = sf.read(io.BytesIO(r["audio"]["bytes"]))
        text, marks = heard[r["id"]]
        out.setdefault((r["id"].split("_")[0], sr), []).append((y, text, np.mean(marks, axis=0)))
    return [(k, sr, v) for (k, sr), v in out.items()]


if __name__ == "__main__":
    for title, jobs in (("StressPresso", stresspresso()), ("Listeners' marks", libritts())):
        with ProcessPoolExecutor(4) as ex:
            done = list(ex.map(strengths, jobs))
        for group, part in (("used to set the cutoffs", [d for d in done if d[0] in CALIBRATED]),
                            ("not used before", [d for d in done if d[0] not in CALIBRATED])):
            s, y = np.concatenate([d[1] for d in part]), np.concatenate([d[2] for d in part])
            print(f"{title}, {group}: {len(part)} speakers, {len(s)} words")
            for cut in (S.EMPHASIS_MIN, S.EMPHASIS_STRONG):
                m = s >= cut
                if title == "StressPresso":
                    print(f"  strength {cut}+: {m.mean():.0%} of words marked, {(y[m] > 0).mean():.0%} of them right, "
                          f"{m[y > 0].mean():.0%} of stressed words found")
                else:
                    print(f"  strength {cut}+: {m.mean():.0%} of words marked; {y[m].mean():.0%} of listeners marked those, "
                          f"{y[~m].mean():.0%} the rest")
            if title == "StressPresso":
                p, r = y > 0, rankdata(s)
                top = [q[2][q[3] == k][np.argmax(q[1][q[3] == k])] > 0 for q in part for k in set(q[3])]
                print(f"  most emphasized word of the sentence is right {np.mean(top):.0%} of the time; "
                      f"AUC {(r[p].sum() - p.sum() * (p.sum() + 1) / 2) / (p.sum() * (~p).sum()):.2f}")
