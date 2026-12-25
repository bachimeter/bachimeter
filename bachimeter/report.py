"""Plain-text summary and an Audacity label file."""
from __future__ import annotations


def clock(t: float) -> str:
    return f"{int(t // 60)}:{t % 60:04.1f}"


def score_lines(s: dict) -> list[str]:
    def show(f):
        if f["amount"] is None:
            return "not measured"
        return f"{100 * f['amount']:.1f}{f['unit']}" if f["unit"].startswith("%") else f"{f['amount']:.4g} {f['unit']}".strip()
    def points(f):
        return "not scored" if f["weight"] == 0 else "-" if f["earned"] is None else f"{f['earned']:4.1f} of 10"
    head = "No score: too few features could be measured" if s["total"] is None else f"SCORE {s['total']} out of 100"
    if s["unreliable"]:
        head += f"   UNRELIABLE: {s['unreliable']}"
    return [head] + [f"  {f['name']:<27}{points(f):<15}weight {f['weight']:<5g}{show(f)}"
                     for f in s["features"]]


def summary(r: dict) -> str:
    f, L = r["features"], []

    def row(name, value):
        L.append(f"{name:<18}{value}")

    def more(text):
        L.append(" " * 18 + text)

    def times(ev, key="start", n=8):
        s = ", ".join(clock(e[key]) for e in ev[:n])
        return s + (f" and {len(ev) - n} more" if len(ev) > n else "")

    m = r["measured"]
    L += [f"BACHIMETER {r['bachimeter_version']}",
          f"Measured {clock(m['start'])} to {clock(m['end'])} of the file", ""]

    L.extend(score_lines(r["score"]) + [""])
    p = f["pitch_variation"]
    if p["measurable"]:
        row("Pitch variation", f"{p['sd_semitones']} semitones spread (typical pitch {p['median_hz']:.0f} Hz)")
        w = p["flattest_window"]
        if w:
            more(f"flattest part {clock(w['start'])}-{clock(w['end'])} at {w['sd_semitones']}")
    p = f["liveliness"]
    if p["measurable"]:
        for k, name in (("monotone", "Monotone"), ("over_the_top", "Over the top")):
            q = p[k]
            row(name, f"{q['share_of_windows']:.0%} of ten-second windows"
                + ("; " + ", ".join(f"{clock(e['start'])}-{clock(e['end'])}" for e in q["events"]) if q["events"] else ""))
        more(f"typical pitch spread {p['typical_spread']:.0%} of the average pitch, vocal push {p['typical_push_db']} dB")
        if p["wide_not_pushed_share"]:
            more(f"{p['wide_not_pushed_share']:.0%} of windows had very wide pitch without a pushed voice, so not marked")
    p = f["emphasis"]
    if p["measurable"]:
        row("Emphasized words", f"{p['count']} of {p['words']} ({p['share_of_words']:.0%})")
        if p["events"]:
            more(", ".join(f"\"{e['text'].strip('.,?!')}\" {clock(e['start'])}" for e in p["events"][:12])
                 + (f" and {len(p['events']) - 12} more" if len(p["events"]) > 12 else ""))
    else:
        row("Emphasized words", f"not measured: {p['reason']}")
    p = f["pace"]
    row("Pace", f"{p['syllables_per_s_without_pauses']} syllables/s while talking"
        + (f", {p['words_per_minute']} words/min overall" if p["words_per_minute"] else "")
        + f" (from {p['syllable_source']})")
    for e in p["rushed"]:
        more(f"rushed {clock(e['start'])}-{clock(e['end'])}: {e['syllables_per_s']} syllables/s")
    q = f["pauses"]
    row("Pauses", f"{q['count']} of {q['shortest_counted_s']} s or more ({q['per_minute']} per minute, {q['share_of_time']:.0%} of the time)")
    if q["count"]:
        more(f"typical {q['median_s']} s, longest {q['longest_s']} s; " + ", ".join(f"{n} at {k}" if k != "inside a phrase" else f"{n} {k}" for k, n in q["by_place"].items()))
    for k, name in (("stammers", "Stammers"), ("abrupt_stops", "Abrupt stops")):
        p = f[k]
        if p["measurable"]:
            row(name, f"{p['count']}{' possible' if k == 'abrupt_stops' else ''} ({p['per_minute']} per minute)")
            for e in p["events"][:12]:
                more(f"{clock(e['start'])} \"{e['text']}\" " + (e["kind"] if k == "stammers"
                                                              else f"{e['seconds']} s, " + "; ".join(e["why"])))
            if p["count"] > 12:
                more(f"and {p['count'] - 12} more")
        else:
            row(name, f"not measured: {p['reason']}")
    p = f["fillers"]
    if p["measurable"]:
        row("Fillers", f"{p['count']} ({p['per_minute']} per minute)" + (f" at {times(p['events'])}" if p["events"] else ""))
        if p["possible_crutch_words"]:
            more("possible crutch words, not counted: "
                 + ", ".join(f"\"{e['text']}\" {clock(e['start'])}" for e in p["possible_crutch_words"][:6]))
    else:
        row("Fillers", f"not counted: {p['reason']} {len(p['events'])} possible.")
    p = f["loudness"]
    row("Loudness", f"{p['sd_db']} dB spread, average {p['mean_db_full_scale']} dB (depends on the mic)")
    p = f["uptalk"]
    if p["measurable"]:
        row("Uptalk", f"{p['count']} rising ending{'' if p['count'] == 1 else 's'}, questions left out; {p['phrase_endings_with_pitch']} of {p['phrase_endings']} phrase endings had measurable pitch")
        if p["rises"]:
            more("all rises: " + ", ".join(f"{clock(e['time'])} ({e['kind']}, +{e['change_semitones']})" for e in p["rises"][:8]))
    p = f["enunciation"]
    if p["measurable"]:
        row("Enunciation", f"vowel space {p['vowel_space_bark2']} Bark\u00b2, sound match {p['sound_match_median']}")
        more(f"{p['count']} unclear word{'' if p['count'] == 1 else 's'}" + (": " + ", ".join(f"\"{w['text'].strip('.,?!')}\" {clock(w['start'])}" for w in p["unclear_words"][:8]) if p["count"] else ""))
    else:
        row("Enunciation", f"not measured: {p.get('reason', 'too few clear words.')}")
    p = f["accent"]
    if p["measurable"]:
        row("Accent", f"{p['level']} difference from {p['reference']}: {p['count']} of {p['checked_words']} words ({p['share']:.0%})")
        if p["events"]:
            more(", ".join(f"\"{e['text'].strip('.,?!')}\" {clock(e['start'])} ({e['what']})" for e in p["events"][:6]))
    else:
        row("Accent", f"not measured: {p['reason']}")
    p = f["lisp"]
    if p["measurable"]:
        share = p["share"] if p.get("confirmed_share") is None else p["confirmed_share"]
        row("Lisp", f"{share:.1%} of S and Z words")
        if share and p["events"]:
            more(", ".join(f"\"{e['text'].strip('.,?!')}\" {clock(e['start'])} ({e['what']})" for e in p["events"][:6]))
    else:
        row("Lisp", f"not measured: {p['reason']}")
    p = f["vocal_fry"]
    row("Vocal fry", f"{p['seconds']} s in {p['count']} places ({p['share_of_speech']:.1%} of speech)"
        + (f" at {times(p['events'])}" if p["events"] else ""))
    if r["warnings"]:
        L += ["", "Warnings"] + [f"- {w}" for w in r["warnings"]]
    return "\n".join(L)


def labels(r: dict) -> str:
    """Tab-separated start, end, label: opens in Audacity via File > Import > Labels."""
    f, rows = r["features"], []
    for e in f["fillers"]["events"]:
        rows.append((e["start"], e["end"], f"filler {e['text']} ({e['certainty']})"))
    for e in f["stammers"].get("events", []):
        rows.append((e["start"], e["end"], f"stammer: {e['text']}, {e['kind']}"))
    for e in f["abrupt_stops"].get("events", []):
        rows.append((e["start"], e["end"], f"possible abrupt stop: {'; '.join(e['why'])}"))
    for e in f["uptalk"]["rises"]:
        rows.append((e["time"] - 0.35, e["time"], f"rise {e['kind']} +{e['change_semitones']} st"))
    for e in f["vocal_fry"]["events"]:
        rows.append((e["start"], e["end"], "fry"))
    for k, name in (("monotone", "monotone"), ("over_the_top", "over the top")):
        for e in f["liveliness"].get(k, {}).get("events", []):
            rows.append((e["start"], e["end"], f"{name}: pitch spread {e['spread']:.0%}"))
    for e in f["emphasis"].get("events", []):
        rows.append((e["start"], e["end"], f"emphasis: {e['text']}" + (f" ({', '.join(e['by'])})" if e["by"] else "")))
    for k in ("accent", "lisp"):
        for e in f[k].get("events", []) if f[k].get("confirmed_share") != 0 else []:
            rows.append((e["start"], e["end"], f"{k}: {e['text']}, {e['what']}"))
    for e in f["pauses"]["events"]:
        rows.append((e["start"], e["end"], f"pause {e['seconds']} s, {e['place']}"))
    for e in f["enunciation"].get("unclear_words", []):
        rows.append((e["start"], e["end"], f"unclear: {e['text']}"))
    return "".join(f"{s:.2f}\t{e:.2f}\t{t}\n" for s, e, t in sorted(rows))
