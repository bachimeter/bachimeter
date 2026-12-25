from __future__ import annotations

import argparse
import json
import os
import sys
from pathlib import Path

from . import __version__, analyze, scoring
from .report import labels, score_lines, summary
from .web import page, serve


def main(argv=None) -> int:
    p = argparse.ArgumentParser(prog="bachimeter", description="Measure delivery features in a recorded speech.")
    p.add_argument("recording", help="WAV, MP3, M4A, FLAC, OGG and most other audio or video files. "
                                     "Or the word  app  to open the app in your browser")
    p.add_argument("--rescore", action="store_true", help="score a saved NAME.bachimeter.json again after a change to rubric.json")
    p.add_argument("--start", type=float, help="first second of the speech in the file")
    p.add_argument("--end", type=float, help="last second of the speech in the file")
    p.add_argument("-o", "--out", type=Path, help="folder for the results (default: beside the recording)")
    p.add_argument("--stt-model", default="small.en", help="Whisper model: tiny.en, base.en, small.en, medium.en")
    p.add_argument("--no-stt", action="store_true", help="skip speech-to-text (fillers and enunciation are then not measured)")
    p.add_argument("--version", action="version", version=__version__)
    p.add_argument("--port", type=int, default=8765, help="port for the app")
    a = p.parse_args(argv)
    if a.recording == "app":
        serve(a.port, None if a.no_stt else a.stt_model)
        return 0
    if a.rescore:
        try:
            r = json.loads(Path(a.recording).read_text(encoding="utf-8"))
            print("\n".join(score_lines(scoring.score(r["features"], r["recording"]))))
        except (ValueError, KeyError, OSError) as e:
            print(f"bachimeter: {e}", file=sys.stderr)
            return 1
        return 0
    try:
        scoring.load()                              # find mistakes in the rubric before the slow part
        r = analyze(a.recording, a.start, a.end, None if a.no_stt else a.stt_model,
                    log=lambda m: print(m + "...", file=sys.stderr),
                    jobs=min(4, os.cpu_count() or 1))
    except (ValueError, OSError) as e:
        print(f"bachimeter: {e}", file=sys.stderr)
        return 1
    src = Path(a.recording)
    out = a.out or src.parent
    out.mkdir(parents=True, exist_ok=True)
    text = summary(r)
    for suffix, body in ((".bachimeter.json", json.dumps(r, indent=1)), (".summary.txt", text + "\n"),
                         (".report.html", page(r, src.stem, a.recording)),
                         (".labels.txt", labels(r))):
        (out / (src.stem + suffix)).write_text(body, encoding="utf-8")
    print(text)
    print(f"\nSaved to {out}/{src.stem}.*", file=sys.stderr)
    return 0


if __name__ == "__main__":
    sys.exit(main())
