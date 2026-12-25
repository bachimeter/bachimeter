"""Runs the slow parts that analyze.steps() hands out, on this computer."""
from __future__ import annotations

from concurrent.futures import ProcessPoolExecutor


def run(steps, stt_model: str | None = None, jobs: int = 1):
    answer = None
    while True:
        try:
            what, *args = steps.send(answer)
        except StopIteration as done:
            return done.value
        if what == "transcribe":
            from .words import transcribe
            answer = transcribe(*args, stt_model)
            continue
        fn, batch = args
        if jobs > 1 and len(batch) > 1:
            with ProcessPoolExecutor(min(jobs, len(batch))) as ex:
                answer = list(ex.map(fn, batch))
        else:
            answer = [fn(b) for b in batch]
