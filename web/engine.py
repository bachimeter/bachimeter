"""The browser side of analyze.steps(): each slow part is handed to a web worker and awaited."""
import pickle
import re
import zlib

import js
import numpy as np
import soundfile as sf
from pyodide.ffi import to_js

from bachimeter.analyze import steps
from bachimeter import web
from bachimeter import words as W

SAMPLES = None


def segments(ws, length):
    """Whisper's words as sentences, without the ones that show it was looping."""
    out = [[]]
    for text, start, end in ws:
        start = 0.0 if start is None else start
        out[-1].append((text, start, min(length, start + 0.3 if end is None else end), None))
        if re.search(r"[.?!]$", text.strip()):
            out.append([])
    def loops(g):
        t = "".join(w[0] for w in g).encode()
        return len(t) > 0 and len(t) / len(zlib.compress(t)) > 2.4
    return [g for g in out if g and not loops(g)]


async def analyze(path, start, end, model):
    todo, answer = steps(path, start, end, log=lambda m: js.step(m), stt=model), None
    while True:
        try:
            what, *args = todo.send(answer)
        except StopIteration as done:
            return done.value
        if what == "transcribe":
            a, iv = args
            heard = []
            for s0, x in W.pieces(a, iv):
                ws = (await js.hear(to_js(x))).to_py()
                heard.append((s0, segments(ws, len(x) / 16000)))
            answer = W.collect(a, heard)
        else:
            fn, batch = args
            jobs = [pickle.dumps((fn, b)) for b in batch]
            answer = [pickle.loads(r.to_bytes()) for r in await js.share(to_js(jobs))]


def work(blob):
    fn, job = pickle.loads(blob.to_bytes())
    return to_js(pickle.dumps(fn(job)))


async def readable(path):
    """Have the browser decode what the Python side can't open."""
    try:
        sf.info(path)
    except sf.LibsndfileError:
        try:
            got = await js.decode()
        except Exception:
            raise ValueError("This file could not be read as audio.") from None
        x = np.stack([np.asarray(p.to_py()) for p in got.parts], axis=1)
        sf.write(path, x, got.rate, format="WAV", subtype="FLOAT")


async def report(path, name, start, end, model):
    await readable(path)
    r = await analyze(path, start, end, model)
    return web.page(r, name, path)
