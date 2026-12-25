"""Turns the measurements into points, and the points into one score out of 100.

Every range and weight is in rubric.json, which is read again for each score. Change numbers
there, not here. For each row of the rubric:

  measure    where the amount is found in the result's "features"
  divide_by  optional: a second measurement to divide it by
  points     [amount, points out of 10] pairs, joined by straight lines and flat past both ends
  weight     how much the row counts. 0 shows the amount without scoring it

The weighted average of the points is spread out by "lowest" and "curve", because good speeches
all average 80 to 98: score = lowest + (100 - lowest) * (average / 10) ** curve. The order of
speeches stays the same. A row that could not be measured is
left out, and the others count for more. Plain arithmetic: nothing here is learned or trained.
"""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np

RUBRIC = Path(__file__).with_name("rubric.json")
# When a score is marked unreliable. Noise and echo hide pauses and break the pitch reading.
NOISY_DB = 15               # speech less than this far above the background
LOWEST_PITCH_HZ = 70        # a typical pitch under this is nearly always hum, not a voice
FEWEST_PAUSES = 5           # pauses a minute; nobody speaks with fewer


def load(path=RUBRIC) -> dict:
    try:
        rubric = json.loads(Path(path).read_text(encoding="utf-8"))
    except json.JSONDecodeError as e:
        raise ValueError(f"{path} is not valid JSON: {e}") from None
    for f in rubric["features"]:
        if f["weight"] < 0:
            raise ValueError(f"rubric.json, {f['name']}: the weight must be 0 or more.")
        if f["weight"] == 0 and not f.get("points"):
            continue
        x = [p[0] for p in f.get("points", [])]
        if not x or x != sorted(set(x)):
            raise ValueError(f"rubric.json, {f['name']}: the amounts in \"points\" must be listed, from low to high.")
        if any(not 0 <= p[1] <= 10 for p in f["points"]):
            raise ValueError(f"rubric.json, {f['name']}: points must be 0 to 10.")
    if not sum(f["weight"] for f in rubric["features"]) > 0:
        raise ValueError("rubric.json: at least one weight must be above 0.")
    return rubric


def find(features: dict, path: str) -> float | None:
    v = features
    for k in path.split("."):
        if not isinstance(v, dict) or v.get("measurable") is False:
            return None
        v = v.get(k)
    return None if v is None else float(v)


def amount(features: dict, row: dict) -> float | None:
    """The measured amount, or None when it was not measured."""
    v = find(features, row["measure"])
    if "divide_by" in row:
        d = find(features, row["divide_by"])
        v = v / d if v is not None and d else None
    return v


def doubt(features: dict, recording: dict) -> str | None:
    """Why the recording is too poor to trust its score, or None."""
    def under(value, limit):
        return value is not None and value < limit
    if under(recording.get("speech_above_background_db"), NOISY_DB):
        return "The background noise is close to the speech level."
    if under(find(features, "pitch_variation.median_hz"), LOWEST_PITCH_HZ):
        return "The pitch reading looks like room hum, not a voice."
    if under(find(features, "pauses.per_minute"), FEWEST_PAUSES):
        return "Almost no pauses could be heard, which usually means noise or echo is filling them."
    return None


def score(features: dict, recording: dict | None = None, rubric: dict | None = None) -> dict:
    """recording is the result's "recording" part, used to warn about background noise."""
    rubric = rubric or load()
    rows, got, weight = [], 0.0, 0.0
    whole = sum(f["weight"] for f in rubric["features"])
    for f in rubric["features"]:
        v, p = amount(features, f), None
        if v is not None and f["weight"]:
            p = float(np.interp(v, *zip(*f["points"])))
            got += f["weight"] * p
            weight += f["weight"]
        rows.append({**f, "amount": None if v is None else round(v, 4), "earned": None if p is None else round(p, 2)})
    low, curve = rubric.get("lowest", 0), rubric.get("curve", 1)
    enough = weight and weight >= rubric.get("least_weight_measured", 0.5) * whole
    return {"total": round(low + (100 - low) * (got / weight / 10) ** curve, 1) if enough else None,
            "unreliable": doubt(features, recording or {}),
            "share_of_weight_measured": round(weight / whole, 3), "about": rubric.get("about", ""), "features": rows}
