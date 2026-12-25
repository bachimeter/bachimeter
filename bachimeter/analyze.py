"""Runs every detector on one recording and returns plain data (JSON-ready).

steps() does the work and stops wherever something slow can be handed out: speech-to-text, and
batches of sound checks. analyze() runs those with local processes; the browser version
(web/engine.py) runs them with web workers. Both get the same measurements from the same code.

The score comes from scoring.py and rubric.json. A website or app can call analyze() and
draw the "series" and "windows" values as graphs.
"""
from __future__ import annotations

import json

import numpy as np

from . import __version__, accent, emphasis, fillers, fry, liveliness, pauses, pitch, rhythm, scoring, settings, sounds, stammers
from . import words as W
from .audio import HOP, Audio, level_db, load, measure_quality, sections, speech_intervals
from .run import run


def analyze(path_or_audio, start: float | None = None, end: float | None = None,
            stt_model: str | None = "small.en", words: list[dict] | None = None, log=lambda m: None, jobs: int = 1) -> dict:
    """Measure one recording.

    start/end   seconds in the file; without them the longest block of speech is used
    stt_model   Whisper model name, or None to skip speech-to-text
    words       a ready transcript [{text, start, end}], timed in seconds of the file
    jobs        processes used for the sound checks. Above 1, call this from a script
                protected by  if __name__ == "__main__":
    """
    return run(steps(path_or_audio, start, end, words, log, stt_model if words is None else None), stt_model, jobs)


def steps(path_or_audio, start=None, end=None, words=None, log=lambda m: None, stt=None):
    """A generator. It yields ("transcribe", audio, speech intervals) and expects words back, or
    ("map", function, jobs) and expects one answer per job. Its return value is the result."""
    full = path_or_audio if isinstance(path_or_audio, Audio) else load(path_or_audio)
    if start is not None and start < 0 or start is not None and start >= full.duration:
        raise ValueError("--start is outside the recording.")
    if end is not None and end <= (start or 0):
        raise ValueError("--end must come after --start.")
    lo, hi = start or 0.0, min(end or full.duration, full.duration)
    region = full.cut(lo, hi)
    blocks = sections(region)
    if not blocks:
        raise ValueError("No speech found.")
    chosen = max(blocks, key=lambda b: b[1] - b[0])
    if start is not None or end is not None:
        chosen = (blocks[0][0], blocks[-1][1])
    a = region.cut(max(0, chosen[0] - 0.3), min(region.duration, chosen[1] + 0.3))
    iv = speech_intervals(a)
    if sum(e - s for s, e in iv) < 3:
        raise ValueError("Less than three seconds of speech found.")
    a.quality = measure_quality(a, iv)
    spans = windows(a.duration)

    log("Tracking pitch")
    f0 = pitch.track(a)
    creak = fry.detect(a, iv)
    for v in creak["events"] + creak.pop("slower"):                       # fry has no reliable pitch
        f0[int(v["start"] / HOP):int(v["end"] / HOP)] = np.nan
    voiced = f0[np.isfinite(f0)]
    if len(voiced) < 50:
        raise ValueError("Too little voiced speech to measure.")

    ws, snd, swaps = None, [], []
    if words is not None:
        ws = [{**w, "start": w["start"] - a.offset, "end": w["end"] - a.offset} for w in words]
        ws = [w for w in ws if 0 <= (w["start"] + w["end"]) / 2 <= a.duration]
    elif stt:
        log("Turning speech into text (the slow step)")
        ws = yield "transcribe", a, iv
    failed = 0.0
    if ws:
        log("Lining up words and sounds")
        ws = W.prepare(ws)
        snd, swaps, failed = yield from align_all(a, iv, ws)
    else:
        ws = None

    fm = sounds.Formants(a, snd)
    ends = pitch.phrase_endings(pitch.corrected(f0, pitch.low_track(a, f0)), iv)
    up = pitch.uptalk(ends, ws)
    fil = fillers.detect(f0, fm, ws, snd)
    none = {"measurable": False, "reason": "Needs the transcript."}
    gaps = pauses.detect(a, iv, ws, fil)
    stam, stops, emph = (dict(none) for _ in range(3))
    if snd:
        log("Listening for restarted words")
        stam = yield from stammers.find_steps(a, ws, fil)
        stops = stammers.abrupt(ws, snd, gaps, stam)
        emph = emphasis.detect(a, f0, ws, snd, emphasis.unusable(ws, gaps, stam))
    features = {
        "pitch_variation": pitch.variation(f0, spans),
        "liveliness": liveliness.detect(a, f0),
        "emphasis": emph,
        "pace": rhythm.pace(rhythm.syllable_nuclei(a, f0), iv, spans, ws, fil),
        "pauses": gaps,
        "abrupt_stops": stops,
        "fillers": fillers.report(fil, ws, iv),
        "stammers": stam,
        "loudness": rhythm.loudness(a, iv, spans),
        "uptalk": up,
        "enunciation": sounds.enunciation(fm, snd, ws) if snd else dict(none),
        "vocal_fry": creak,
        "accent": accent.accent(swaps, ws) if snd else dict(none),
        "lisp": accent.lisp(swaps, ws, sounds.sibilants(a, snd)) if snd else dict(none),
    }
    warn = list(a.quality.pop("warnings"))
    if failed:
        warn.append(f"{failed:.0f} s of speech could not be lined up with the transcript.")
    if len(blocks) > 1 and start is None and end is None:
        warn.append("The file has several blocks of speech; only the longest was measured. "
                    "Use --start and --end to choose another part.")
    out = {
        "bachimeter_version": __version__, "scored": True, "score": scoring.score(features, a.quality),
        "file_duration_s": round(full.duration, 2),
        "measured": {"start": round(a.offset, 2), "end": round(a.offset + a.duration, 2)},
        "blocks_found": [{"start": round(lo + s, 2), "end": round(lo + e, 2)} for s, e in blocks],
        "recording": a.quality, "warnings": warn, "features": features,
        "words": [{"text": w["text"], "start": round(w["start"], 2), "end": round(w["end"], 2),
                   "stt_confidence": w.get("stt_confidence")} for w in ws] if ws else None,
        "series": series(a, f0),
        "settings": {k: v for k, v in vars(settings).items() if k.isupper()},
        "stt_model": stt if words is None else "supplied transcript",
    }
    out = json.loads(json.dumps(out))               # no shared objects, so nothing shifts twice
    for k in ("features", "words"):
        shift(out[k], a.offset)
    return out


def windows(total):
    n = max(1, int((total - settings.WINDOW_S) / settings.WINDOW_STEP_S) + 1)
    return [(i * settings.WINDOW_STEP_S, min(total, i * settings.WINDOW_STEP_S + settings.WINDOW_S))
            for i in range(n)]


def align_piece(job):
    """Runs in a worker: time the words and sounds of one piece, then check for swapped sounds."""
    x16, ws = job
    al = W.Aligner()
    try:
        r = al.align(x16, ws)
        if r is None:
            return None
        for k, b, c in r[0]:
            ws[k]["start"], ws[k]["end"] = b, c
        return r[0], r[1], accent.compare(al, x16, ws)
    except RuntimeError:                            # the aligner could not reach the end
        return None
    finally:
        al.close()


def align_all(a: Audio, iv, ws):
    """Align in short pieces; words get precise times where it works."""
    todo = []
    pieces = W.chunks(iv, 12.0)
    # Speech-to-text can time a word inside a pause, so each word goes to the nearest piece.
    home = [min(range(len(pieces)), key=lambda k: max(pieces[k][0] - m, m - pieces[k][1], 0))
            for m in ((w["start"] + w["end"]) / 2 for w in ws)]
    for n, (s, e) in enumerate(pieces):
        idx = [i for i, h in enumerate(home) if h == n]
        if idx:
            s0, e0 = max(0, s - 0.1), min(a.duration, e + 0.1)
            todo.append((s0, e - s, idx, (a.x16[int(s0 * 16000):int(e0 * 16000)], [dict(ws[i]) for i in idx])))
    done = yield "map", align_piece, [t[3] for t in todo]
    snd, swaps, failed = [], [], 0.0
    for (s0, length, idx, _), r in zip(todo, done):
        if r is None:
            failed += length
            continue
        for k, b, c in r[0]:
            ws[idx[k]]["start"], ws[idx[k]]["end"] = s0 + b, s0 + c
        snd += [{**p, "start": s0 + p["start"], "end": s0 + p["end"], "word": idx[p["word"]]} for p in r[1]]
        swaps += [{**f, "word": idx[f["word"]]} for f in r[2]]
    return snd, swaps, failed


def series(a: Audio, f0) -> dict:
    """Pitch and loudness every 50 ms, for graphs."""
    db = level_db(a.x, a.sr, 0.05)[::5]
    f = f0[::5]
    n = min(len(db), len(f))
    return {"start": round(a.offset, 2), "step_s": 0.05,
            "pitch_hz": [round(float(v), 1) if np.isfinite(v) else None for v in f[:n]],
            "level_db": [round(float(v), 1) for v in db[:n]]}


def shift(obj, by):
    """Report every time in seconds of the original file."""
    if isinstance(obj, dict):
        for k, v in obj.items():
            if k in ("start", "end", "time", "phrase_start") and isinstance(v, (int, float)):
                obj[k] = round(v + by, 2)
            else:
                shift(v, by)
    elif isinstance(obj, list):
        for v in obj:
            shift(v, by)
