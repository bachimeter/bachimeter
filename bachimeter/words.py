"""Speech-to-text (local) and word/sound timing.

Whisper turns the audio into text and nothing else: it never judges the
speaker. PocketSphinx (classic statistical models, no neural network) then
lines up that text with the audio, so later steps know where each sound is.
"""
from __future__ import annotations

import functools
import os
import re
import tempfile

import numpy as np

from . import settings as S
from .audio import HOP, Audio, level_db

SPOKEN_FILLERS = {"um", "uh", "umm", "uhh", "uhm", "er", "erm", "hmm", "mm", "ah", "eh"}
VOWELS = {"AA", "AE", "AH", "AO", "AW", "AY", "EH", "ER", "EY", "IH", "IY", "OW", "OY", "UH", "UW"}


def chunks(intervals, longest=25.0):
    """Pack stretches of speech into pieces cut only at pauses."""
    out = []
    for s, e in intervals:
        if out and e - out[-1][0] <= longest:
            out[-1][1] = e
        else:
            out.append([s, e])
    return out


def pieces(a: Audio, intervals) -> list[tuple[float, np.ndarray]]:
    """The recording cut at pauses into pieces Whisper can take: [(start in seconds, 16 kHz samples)]."""
    return [(max(0, s - 0.15), a.x16[int(max(0, s - 0.15) * 16000):int((e + 0.15) * 16000)].astype(np.float32))
            for s, e in chunks(intervals)]


def transcribe(a: Audio, intervals, model: str = "small.en") -> list[dict]:
    from faster_whisper import WhisperModel

    m = _whisper(WhisperModel, model)
    heard = []
    for s0, x in pieces(a, intervals):
        # Whisper drops most um/uh. Prompting it to keep them made it invent some, and even
        # loop, so it runs unprompted and fillers.py looks for the missing ones in the audio.
        segs, _ = m.transcribe(x, language="en", beam_size=5, word_timestamps=True,
                               condition_on_previous_text=False)
        heard.append((s0, [[(w.word, w.start, w.end, w.probability) for w in g.words or []] for g in segs
                           if g.compression_ratio <= 2.4 and g.avg_logprob >= -1.0]))   # Whisper's own failure limits
    return collect(a, heard)


def collect(a: Audio, heard) -> list[dict]:
    """Words from what Whisper wrote: [(piece start, [[(text, start, end, probability)] per segment])]."""
    words = []
    db = level_db(a.x, a.sr)
    silent = np.quantile(db, 0.99) - S.PAUSE_DB_BELOW_PEAK
    for s0, segments in heard:
        for g in segments:
            if not g:
                continue
            span = db[int((s0 + g[0][1]) / HOP):int((s0 + g[-1][2]) / HOP) + 1]
            if invented(g) or (len(span) and np.quantile(span, 0.8) < silent):
                continue                                            # nobody was speaking there
            for text, start, end, p in g:
                t = text.strip()
                if words and not text.startswith(" ") and words[-1]["start"] >= s0:
                    # "U" + ".S." or "self" + "-explanatory": one word in two pieces
                    words[-1]["text"] += t
                    words[-1]["end"] = min(s0 + end, a.duration)
                elif clean(t):
                    words.append({"text": t, "start": s0 + start, "end": min(s0 + end, a.duration),
                                  "stt_confidence": None if p is None else round(float(p), 3)})
    return words


def invented(ws) -> bool:
    """Whisper sometimes ends with a sentence nobody said ("Thanks for watching"), squeezed
    into a fraction of a second. Nobody speaks 8 words a second."""
    return len(ws) >= 3 and len(ws) > 8 * (ws[-1][2] - ws[0][1])


@functools.lru_cache(maxsize=1)
def _whisper(cls, name):
    return cls(name, device="cpu", compute_type="int8")


def clean(t: str) -> str:
    return re.sub(r"[^A-Za-z0-9']", "", t).strip("'").lower()


@functools.lru_cache(maxsize=1)
def dictionary() -> dict[str, list[str]]:
    d: dict[str, list[str]] = {}
    with open(os.path.join(_model_dir(), "cmudict-en-us.dict"), encoding="utf-8") as f:
        for line in f:
            w, *ph = line.split()
            if "(" not in w:
                d[w] = ph
    return d


@functools.lru_cache(maxsize=1)
def alternates() -> dict[str, list[tuple]]:
    """Second and later pronunciations in the dictionary."""
    d: dict[str, list[tuple]] = {}
    with open(os.path.join(_model_dir(), "cmudict-en-us.dict"), encoding="utf-8") as f:
        for line in f:
            w, *ph = line.split()
            if "(" in w:
                d.setdefault(w.split("(")[0], []).append(tuple(ph))
    return d


def _model_dir():
    import pocketsphinx
    return os.path.join(os.path.dirname(pocketsphinx.__file__), "model", "en-us")


LETTER = dict(zip("abcdefghijklmnopqrstuvwxyz",
    "EY|B IY|S IY|D IY|IY|EH F|JH IY|EY CH|AY|JH EY|K EY|EH L|EH M|EH N|OW|P IY|K Y UW|AA R|EH S|T IY|Y UW|V IY|D AH B AH L Y UW|EH K S|W AY|Z IY".split("|")))
RULES = [("tion", "SH AH N"), ("sch", "S K"), ("igh", "AY"), ("ch", "CH"), ("sh", "SH"), ("th", "TH"),
         ("ph", "F"), ("ck", "K"), ("ng", "NG"), ("qu", "K W"), ("ee", "IY"), ("ea", "IY"), ("oo", "UW"),
         ("ou", "AW"), ("ow", "OW"), ("ai", "EY"), ("ay", "EY"), ("au", "AO"), ("oi", "OY"), ("er", "ER"),
         ("a", "AE"), ("b", "B"), ("c", "K"), ("d", "D"), ("e", "EH"), ("f", "F"), ("g", "G"), ("h", "HH"),
         ("i", "IH"), ("j", "JH"), ("k", "K"), ("l", "L"), ("m", "M"), ("n", "N"), ("o", "OW"), ("p", "P"),
         ("q", "K"), ("r", "R"), ("s", "S"), ("t", "T"), ("u", "AH"), ("v", "V"), ("w", "W"), ("x", "K S"),
         ("y", "IY"), ("z", "Z")]


def pronounce(raw: str) -> tuple[list[str], bool]:
    """Sounds in a word, and whether they came from the dictionary (True) or a rough guess."""
    from num2words import num2words
    d, w = dictionary(), clean(raw)
    if re.search(r"(?:[A-Za-z]\.){2,}", raw) or re.fullmatch(r"US|USA|UK|EU|UN", re.sub(r"\W", "", raw)):
        return [p for ch in w if ch in LETTER for p in LETTER[ch].split()], True
    if w in d:
        return d[w], True
    if re.sub(r"'?s$", "", w) in d and w.endswith("s"):
        return d[re.sub(r"'?s$", "", w)] + ["Z"], True
    parts = [q for q in re.split(r"[-\u2013\u2014/]", raw) if clean(q)]
    if len(parts) > 1:
        done = [pronounce(q) for q in parts]
        return [p for ph, _ in done for p in ph], all(ok for _, ok in done)
    out: list[str] = []
    known = True
    money = "$" in raw
    for part in re.findall(r"\d+(?:st|nd|rd|th)\b|\d+(?:s\b)?|[a-z']+", w):
        if part[0].isdigit():
            n = int(re.match(r"\d+", part).group())
            kind = "ordinal" if re.search(r"(st|nd|rd|th)$", part) else \
                "year" if 1100 <= n <= 2099 and not money and not re.search(r"\d,\d", raw) else "cardinal"
            for piece in re.findall(r"[a-z]+", num2words(n, to=kind).lower()):
                out += d.get(piece, [])
        elif part in d:
            out += d[part]
        elif re.sub(r"[^A-Za-z]", "", raw).isupper() and len(part) <= 5:
            out += [p for ch in part if ch in LETTER for p in LETTER[ch].split()]
        else:
            known, i = False, 0
            part = part.replace("'", "")
            while i < len(part):
                for k, v in RULES:
                    if part.startswith(k, i):
                        out += v.split()
                        i += len(k)
                        break
                else:
                    i += 1
    if money:
        out += d["dollars"]
    if "%" in raw:
        out += d["percent"]
    return out or ["AH"], known


def prepare(words: list[dict]) -> list[dict]:
    for w in words:
        w["phones"], w["in_dictionary"] = pronounce(w["text"])
        w["syllables"] = max(1, sum(p in VOWELS for p in w["phones"]))
        w["filler"] = clean(w["text"]) in SPOKEN_FILLERS
    return words


class Aligner:
    """Lines up known words with audio. Audio that fits no word is left as a gap."""

    def __init__(self):
        import pocketsphinx
        self.ps = pocketsphinx
        self.tmp = tempfile.TemporaryDirectory()
        hm = os.path.join(_model_dir(), "en-us")
        self.noise = os.path.join(self.tmp.name, "noise.dict")
        with open(self.noise, "w") as f:
            f.write("<s> SIL\n</s> SIL\n<sil> SIL\n[NOISE] +NSN+\n")
        self.common = dict(hmm=hm, samprate=16000, loglevel="FATAL", compallsen=True)
        # Unconstrained "which sound is this" pass, for goodness of pronunciation.
        self.free = pocketsphinx.Decoder(
            lm=None, allphone=os.path.join(_model_dir(), "en-us-phone.lm.bin"),
            lw=2.0, beam=1e-20, pbeam=1e-20, **self.common)

    def close(self):
        self.tmp.cleanup()

    @staticmethod
    def _pcm(x):
        x = x * (0.5 / max(np.max(np.abs(x)), 1e-6))
        return (x * 32767).astype("<i2").tobytes()

    def _run(self, dec, pcm):
        dec.start_utt()
        dec.process_raw(pcm, full_utt=True)
        dec.end_utt()

    def _lined_up(self, x16, options: list[list[tuple]]):
        """Every word, silence and noise in order as (name, [(sound, first frame, frames, score)])."""
        dpath = os.path.join(self.tmp.name, "v.dict")
        with open(dpath, "w") as f:
            for i, o in enumerate(options):
                for k, ph in enumerate(o):
                    f.write(f"w{i}{f'({k + 1})' if k else ''} {' '.join(ph)}\n")
        n = len(options)
        dec = self.ps.Decoder(lm=None, dict=dpath, fdict=self.noise, silprob=0.05, beam=1e-300, wbeam=1e-300,
                              pbeam=1e-300, maxhmmpf=-1, bestpath=False, **self.common)
        dec.add_fsg("a", dec.create_fsg("a", 0, n, [(i, i + 1, 1.0, f"w{i}") for i in range(n)]))
        dec.activate_search("a")
        pcm = self._pcm(x16)
        try:
            self._run(dec, pcm)
            if dec.hyp() is None:
                return None
            dec.set_alignment()
            self._run(dec, pcm)
            al = dec.get_alignment()
        except RuntimeError:
            return None
        out = [(w.name, [(p.name, p.start, p.duration, p.score) for p in w]) for w in al or ()]
        return out if sum(bool(re.match(r"w\d", name)) for name, _ in out) == n else None

    def fit(self, x16, options: list[list[tuple]]):
        """Best-fitting pronunciation of each word, out of the options given for it."""
        al = self._lined_up(x16, options)
        return al and [{"phones": tuple(p[0] for p in ph), "score": sum(p[3] for p in ph), "frames": sum(p[2] for p in ph)}
                       for name, ph in al if re.match(r"w\d", name)]

    def restarts(self, x16, words: list[dict], cost=1e-4):
        """Restarts in one stretch of speech: the first sounds of a word said before the whole
        word, or going back one or more words. Returns [{kind, first, last, start, end, gain}],
        or None if the words can't be lined up. gain says how much better the sounds fit with
        the restart than with every word said once; it is the evidence for the restart."""
        n = len(words)
        dpath = os.path.join(self.tmp.name, "r.dict")
        with open(dpath, "w") as f:
            for i, w in enumerate(words):
                f.write(f"w{i} {' '.join(w['phones'])}\n")
                for k in range(1, min(5, len(w["phones"]))):
                    f.write(f"r{i}{f'({k})' if k > 1 else ''} {' '.join(w['phones'][:k])}\n")
        dec = self.ps.Decoder(lm=None, dict=dpath, fdict=self.noise, silprob=0.05, beam=1e-300, wbeam=1e-300,
                              pbeam=1e-300, maxhmmpf=-1, bestpath=False, **self.common)
        dec.add_fsg("free", dec.create_fsg("free", 0, n, (
            [(i, i + 1, 1.0, f"w{i}") for i in range(n)]
            + [(i, i, cost, f"r{i}") for i in range(n) if len(words[i]["phones"]) > 1]
            + [(i, i - 1, cost) for i in range(1, n + 1)])))
        dec.activate_search("free")
        pcm = self._pcm(x16)
        try:
            self._run(dec, pcm)
        except RuntimeError:
            return None
        if dec.hyp() is None:
            return None
        seq = [(m.group(1), int(m.group(2)), int(m.group(3) or 1), g.start_frame / 100, (g.end_frame + 1) / 100)
               for g in dec.seg() if (m := re.match(r"([wr])(\d+)(?:\((\d)\))?$", g.word))]
        out, top = [], -1
        for j, (kind, i, _, s, e) in enumerate(seq):
            if kind == "r":
                out.append({"kind": "start of word repeated", "first": i, "last": i, "start": s, "end": e})
                continue
            if i <= top:
                # Went back to word i: what was said from word i on was the first attempt.
                q = max(q for q in range(j) if seq[q][0] == "w" and seq[q][1] == i)
                out.append({"kind": "words repeated" if top > i else "word repeated", "first": i, "last": top,
                            "start": seq[q][3], "end": seq[j - 1][4]})
            top = i
        if not out:
            return out
        said = [words[i]["phones"] if kind == "w" else words[i]["phones"][:k] for kind, i, k, _, _ in seq]
        free, once = self._fit_by_frame(x16, said), self._fit_by_frame(x16, [w["phones"] for w in words])
        if free is None or once is None:
            return None
        for r in out:
            r["gain"] = float((free - once)[max(0, int(r["start"] * 100) - 30):int(r["end"] * 100) + 50].sum())
        return out

    def _fit_by_frame(self, x16, said):
        """How well a fixed string of words fits, per 10 ms, with the pronunciation given."""
        al = self._lined_up(x16, [[p] for p in said])
        if al is None:
            return None
        out = np.zeros(len(x16) // 160 + 100)
        for _, sounds in al:
            for _, start, frames, score in sounds:
                out[start:start + frames] = score / max(1, frames)
        return out

    def align(self, x16: np.ndarray, words: list[dict]):
        """Returns (words, sounds) timed within x16, or None if they cannot be matched."""
        dpath = os.path.join(self.tmp.name, "w.dict")
        with open(dpath, "w") as f:
            for i, w in enumerate(words):
                f.write(f"w{i} {' '.join(w['phones'])}\n")
        dec = self.ps.Decoder(lm=None, dict=dpath, fdict=self.noise, silprob=0.05,
                              beam=0.0, wbeam=0.0, pbeam=0.0, maxhmmpf=-1, bestpath=False, **self.common)
        n = len(words)
        dec.add_fsg("a", dec.create_fsg("a", 0, n, [(i, i + 1, 1.0, f"w{i}") for i in range(n)]))
        dec.activate_search("a")
        pcm = self._pcm(x16)
        self._run(dec, pcm)
        hyp = dec.hyp()
        if hyp is None or len(re.findall(r"\bw\d+", hyp.hypstr)) != n:
            return None
        dec.set_alignment()
        self._run(dec, pcm)
        al = dec.get_alignment()
        if al is None:
            return None
        got, sounds = [], []
        for w in al:
            s, e = w.start / 100, (w.start + w.duration) / 100
            m = re.fullmatch(r"w(\d+)(?:\(\d+\))?", w.name)
            if m:
                k = int(m.group(1))
                got.append((k, s, e))
                for p in w:
                    sounds.append({"phone": p.name, "start": p.start / 100,
                                   "end": (p.start + p.duration) / 100, "word": k,
                                   "score": p.score})
        self._run(self.free, pcm)
        nf = len(x16) // 160 + 2
        free = np.zeros(nf)
        label = [""] * nf
        lb = np.log(self.free.config["logbase"])
        for g in self.free.seg():
            d = g.end_frame - g.start_frame + 1
            free[g.start_frame:g.end_frame + 1] = np.log(max(g.ascore, 1e-300)) / lb / d
            label[g.start_frame:g.end_frame + 1] = [g.word] * d
        for s in sounds:
            i, j = int(round(s["start"] * 100)), int(round(s["end"] * 100))
            s["free"], s["heard"] = float(free[i:j].sum()), label[(i + j) // 2] if (i + j) // 2 < nf else ""
        return got, sounds
