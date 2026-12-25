import json
import sys
from pathlib import Path

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).parent))
from synth import SR, fade, silence, syllables, voice  # noqa: E402

from bachimeter import analyze, audio, emphasis, fry, liveliness, pitch, rhythm, sounds, stammers, words  # noqa: E402
from bachimeter import scoring, settings as S  # noqa: E402
from bachimeter.__main__ import main  # noqa: E402


def rec(*parts):
    return audio.from_samples(np.concatenate(parts), SR)


def test_pitch_is_tracked_without_holes_for_any_length():
    # Regression: frame times ending in .5 used to round into gaps on long recordings.
    for extra in (0, 0.0037, 0.005):
        a = rec(syllables(4, 40 + extra, lambda t: 150 + 0 * t))
        f = pitch.track(a)
        assert np.isfinite(f[100:-100]).mean() > 0.95
        assert np.nanmedian(f) == pytest.approx(150, rel=0.01)


@pytest.mark.parametrize("base", [100, 210])
@pytest.mark.parametrize("depth", [0.3, 2, 4])
def test_pitch_spread_matches_known_value(base, depth):
    a = rec(syllables(4, 20, lambda t: base * 2 ** (depth * np.sin(2 * np.pi * 0.4 * t) / 12)))
    v = pitch.variation(pitch.track(a), [(0, 10), (10, 20)])
    assert v["sd_semitones"] == pytest.approx(depth / np.sqrt(2), abs=0.25)


@pytest.mark.parametrize("rate", [3, 4.5, 6])
def test_syllable_rate(rate):
    a = rec(syllables(rate, 10, 130))
    assert len(rhythm.syllable_nuclei(a, pitch.track(a))) == pytest.approx(rate * 10, abs=2)


def test_pauses_and_sections():
    s = fade(syllables(4, 3, 130))
    a = rec(silence(1), s, silence(0.6), s, silence(0.15), s, silence(6), s, silence(1))
    assert len(audio.speech_intervals(a)) == 3          # 0.15 s is not a pause
    assert len(audio.sections(a)) == 2                  # 6 s starts a new block


def phrase(end_st, base=130):
    t = np.arange(int(1.5 * SR)) / SR
    return fade(voice(base * 2 ** (np.clip((t - 1.2) / 0.3, 0, 1) * end_st / 12)))


def test_uptalk_counts_rises_only():
    parts = []
    for st in (12, -4, 0, 12, -3, 5, 12):            # 5 semitones is under the bar
        parts += [phrase(st), silence(0.6)]
    a = rec(*parts)
    ends = pitch.phrase_endings(pitch.track(a), audio.speech_intervals(a))
    u = pitch.uptalk(ends, None)
    assert u["phrase_endings"] == 7 and len(u["rises"]) == 3


def test_uptalk_kind_uses_punctuation():
    e = [{"time": t, "phrase_start": t - 1, "change_semitones": 10.0} for t in (1, 2, 3)]
    w = [{"text": x, "start": s, "end": s + .4} for x, s in (("done.", .5), ("but", 1.5), ("why?", 2.5))]
    assert [r["kind"] for r in pitch.uptalk(e, w)["rises"]] == ["statement", "mid-sentence", "question"]
    assert pitch.uptalk(e, w)["count"] == 2            # a question is meant to rise


def test_fry_found_and_ordinary_voice_ignored():
    n = int(0.4 * SR)
    fr = fade(voice(np.full(n, 40.0)) * 0.5)
    for f0 in (85, 110, 200):
        v = fade(voice(np.full(2 * n, float(f0))))
        a = rec(v, v, silence(.4), v)
        assert fry.detect(a, [(0, a.duration)])["count"] == 0, f0
    v = fade(voice(np.full(2 * n, 120.0)))
    a = rec(v, fr, silence(.4), v, fr)
    d = fry.detect(a, [(0, a.duration)])
    assert d["count"] == 2 and d["seconds"] == pytest.approx(0.8, abs=0.2)


def test_noise_is_not_fry():
    x = np.random.default_rng(1).normal(0, 0.05, SR * 5)
    assert fry.detect(rec(x), [(0, 5)])["count"] == 0


def test_spectral_mean():
    from scipy.signal import butter, sosfiltfilt
    x = np.random.default_rng(1).normal(0, 0.1, SR)
    for lo, hi in ((2500, 5500), (5000, 9000)):
        y = sosfiltfilt(butter(6, [lo, hi], "band", fs=SR, output="sos"), x)
        assert sounds.spectral_mean(y[:2500], SR, 16000) == pytest.approx((lo + hi) / 2, rel=0.05)


def test_results_do_not_depend_on_volume():
    parts = [phrase(4), silence(.6), phrase(-4), silence(.6)] * 3
    a, b = (analyze(rec(*[g * p for p in parts]), stt_model=None)["features"] for g in (1, 0.1))
    assert a["pitch_variation"]["sd_semitones"] == pytest.approx(b["pitch_variation"]["sd_semitones"], abs=.05)
    assert a["pauses"]["count"] == b["pauses"]["count"] == 5
    assert a["loudness"]["sd_db"] == pytest.approx(b["loudness"]["sd_db"], abs=.1)
    assert a["loudness"]["mean_db_full_scale"] - b["loudness"]["mean_db_full_scale"] == pytest.approx(20, abs=.2)


def test_times_are_in_file_seconds():
    a = rec(silence(5), phrase(12), silence(.6), phrase(-4), silence(6), phrase(5))
    r = analyze(a, stt_model=None)
    assert r["features"]["uptalk"]["rises"][0]["time"] == pytest.approx(6.5, abs=.05)
    assert r["features"]["pauses"]["events"][0]["start"] == pytest.approx(6.5, abs=.05)
    assert len(r["blocks_found"]) == 2 and any("several blocks" in w for w in r["warnings"])


def test_low_bandwidth_is_reported():
    a = audio.from_samples(syllables(4, 5, 130, sr=16000), 16000)
    assert analyze(a, stt_model=None)["warnings"]


@pytest.mark.parametrize("raw,phones", [
    ("$5", "F AY V D AA L ER Z"), ("50%", "F IH F T IY P ER S EH N T"), ("U.S.", "Y UW EH S"),
    ("1943,", "N AY N T IY N F AO R T IY TH R IY")])
def test_spoken_form_of_symbols(raw, phones):
    assert " ".join(words.pronounce(raw)[0]) == phones


def test_unknown_word_is_marked_as_a_guess():
    assert words.pronounce("decommodify")[1] is False
    assert words.pronounce("self-explanatory")[1] is True


def test_command_line(tmp_path, capsys):
    import soundfile as sf
    f = tmp_path / "x.wav"
    sf.write(f, np.concatenate([phrase(5), silence(.6), phrase(-4)] * 2), SR)
    assert main([str(f), "--no-stt"]) == 0
    assert "SCORE" in capsys.readouterr().out.upper()
    assert json.loads((tmp_path / "x.bachimeter.json").read_text())["scored"] is True
    assert "/*SCORE*/" not in (tmp_path / "x.report.html").read_text()
    assert main([str(tmp_path / "x.bachimeter.json"), "--rescore"]) == 0
    assert main([str(tmp_path / "missing.wav")]) == 1
    sf.write(f, np.zeros(SR * 3), SR)
    assert main([str(f), "--no-stt"]) == 1
    assert "silent" in capsys.readouterr().err


def test_held_vowel_outside_words_is_a_filler_and_inside_a_word_is_not():
    from bachimeter import fillers
    n = int(0.45 * SR)
    uh = fade(voice(np.full(n, 130.0), ((620, 80), (1200, 90), (2500, 150), (3400, 200))))
    a = rec(silence(.5), uh, silence(.5), uh, silence(.5), phrase(8))
    f0, fm = pitch.track(a), sounds.Formants(a)
    word = {"text": "ah-word", "start": .5, "end": .95, "filler": False}
    snd = [{"start": .5, "end": .95, "phone": "AH", "word": 0}, {"start": 1.9, "end": 3.4, "phone": "AH", "word": 0}]
    ev = fillers.detect(f0, fm, [word], snd)
    assert len(ev) == 1 and ev[0]["start"] == pytest.approx(1.45, abs=.06)
    r = fillers.report(ev, [word, {**word, "text": "you"}, {**word, "text": "know,"}], [(0, 30.0)])
    assert r["per_minute"] == 2 and [c["text"] for c in r["possible_crutch_words"]] == ["you know"]


def test_vowel_resonances_match_known_values():
    vowels = {"IY": (300, 2300), "AE": (700, 1700), "AA": (750, 1100), "UW": (320, 1000)}
    parts, snd, words_, t = [], [], [], 0.0
    rng = np.random.default_rng(3)
    for _ in range(10):
        for k, (f1, f2) in vowels.items():
            j = rng.normal(1, .02, 5)                   # real repeats are never identical
            fs = np.array([f1, f2, 2900, 3700, 4600]) * j
            v = fade(voice(np.full(int(.2 * SR), rng.uniform(105, 140)), tuple(zip(fs, (60, 90, 150, 200, 250)))))
            snd.append({"phone": k, "start": t, "end": t + .2, "word": len(words_), "score": 0, "free": 0})
            words_.append({"text": "testing", "start": t, "end": t + .2, "in_dictionary": True, "filler": False})
            parts += [v, silence(.05)]
            t += .25
    a = rec(*parts)
    r = sounds.enunciation(sounds.Formants(a, snd), snd, words_)
    for k, (f1, f2) in vowels.items():
        assert r["vowels"][k]["f1_hz"] == pytest.approx(f1, abs=60), k
        assert r["vowels"][k]["f2_hz"] == pytest.approx(f2, rel=.08), k


def test_enunciation_drops_when_the_sounds_do_not_fit():
    snd = [{"phone": "T", "start": 0, "end": .2, "word": 0, "score": -4000, "free": -400}]
    w = [{"text": "testing", "start": 0, "end": .2, "in_dictionary": True, "filler": False}]
    a = rec(phrase(0))
    bad = sounds.enunciation(sounds.Formants(a), [dict(snd[0])], w)["sound_match_median"]
    good = sounds.enunciation(sounds.Formants(a), [{**snd[0], "score": -400}], w)["sound_match_median"]
    assert bad < good == 0


def test_accent_versions_of_a_word():
    from bachimeter import accent
    what = {accent.RULES[r][4] for r, _ in accent.variants(["TH", "R", "IY"]).values()}
    assert "TH said like T" in what and "R said like L" not in what and "R dropped" not in what   # R before a vowel stays
    assert ("K", "AA") in accent.variants(["K", "AA", "R"])
    assert ("TH", "IY") in accent.variants(["S", "IY"])


def test_accent_and_lisp_levels():
    from bachimeter import accent
    ws = [{"text": "see", "start": i, "end": i + .3} for i in range(40)]
    t = next(i for i, r in enumerate(accent.RULES) if r[4] == "S said like TH")
    a = next(i for i, r in enumerate(accent.RULES) if r[4] == "V said like W")

    def found(rule, hits, margin=500):
        return [{"word": i, "tried": [t, a], "rule": rule if i < hits else None, "margin": margin} for i in range(40)]
    assert accent.lisp(found(t, 12), ws, {})["level"] == "strong"
    assert accent.accent(found(t, 12), ws)["count"] == 0
    assert accent.accent(found(a, 1), ws)["level"] == "little or no"
    assert accent.lisp(found(t, 12, margin=5), ws, {})["count"] == 0
    assert accent.lisp(found(t, 12)[:5], ws, {})["measurable"] is False


def test_report_page_is_self_contained_and_escapes_names(tmp_path):
    import soundfile as sf
    from bachimeter.web import page
    f = tmp_path / "x.wav"
    sf.write(f, np.concatenate([phrase(5), silence(.6), phrase(-4)]), SR)
    h = page(analyze(str(f), stt_model=None), "</script><script>bad()", str(f))
    assert "</script><script>bad" not in h and "data:audio/mpeg;base64," in h
    h = h.replace("xmlns='http://www.w3.org/2000/svg'", "")     # a name, never fetched
    assert "http://" not in h and "https://" not in h


def test_sentence_squeezed_into_an_instant_is_dropped():
    fast = [("a", 19.38 + i * .04, 19.42 + i * .04, 1.0) for i in range(11)]
    normal = [("a", i * .25, i * .25 + .2, 1.0) for i in range(11)]
    assert words.invented(fast) and not words.invented(normal)


def test_every_pause_is_found_but_consonant_closures_are_not():
    from bachimeter import pauses
    v = fade(voice(np.full(int(.5 * SR), 130.0)))
    # word, 0.12 s pause, word with a 0.1 s closure inside, 0.3 s pause, word, 0.7 s pause, word
    a = rec(silence(.2), v, silence(.12), v, silence(.1), v, silence(.3), v, silence(.7), v, silence(.2))
    t = [(.2, .7, "one"), (.82, 1.92, "actor,"), (2.22, 2.72, "two."), (3.42, 3.92, "three.")]
    ws = [{"start": s, "end": e, "text": x} for s, e, x in t]
    r = pauses.detect(a, audio.speech_intervals(a), ws, [])
    assert [e["seconds"] for e in r["events"]] == pytest.approx([.12, .3, .7], abs=.05)
    assert [e["place"] for e in r["events"]] == ["inside a phrase", "comma or clause", "sentence end"]
    assert sum(b["count"] for b in r["by_length"]) == r["count"] == 3


def test_filler_splits_a_pause():
    from bachimeter import pauses
    v = fade(voice(np.full(int(.4 * SR), 130.0)))
    a = rec(v, silence(.4), v, silence(.4), v)
    ws = [{"start": 0, "end": .4, "text": "so"}, {"start": 1.6, "end": 2.0, "text": "we"}]
    f = [{"start": .8, "end": 1.2, "counted": True}]
    assert pauses.detect(a, [(0, 2)], ws, f)["count"] == 2


def said(text, times):
    ws = words.prepare([{"text": t, "start": s, "end": e} for t, (s, e) in zip(text.split(), times)])
    return ws


def test_restart_is_heard_and_fluent_words_are_not(monkeypatch):
    ws = said("we need the housing now", [(0, .3), (.3, .6), (.6, .8), (1.2, 1.7), (1.7, 2)])
    found = [{"kind": "start of word repeated", "first": 3, "last": 3, "start": .9, "end": 1.1, "gain": g}
             for g in (1500,)]
    a = rec(voice(np.full(2 * SR, 130)))
    monkeypatch.setattr(stammers, "check_piece", lambda job: found)
    r = stammers.find(a, ws, [])
    assert [(e["text"], e["word"]) for e in r["events"]] == [("housing", 3)]
    found.append({**found[0], "kind": "word repeated", "first": 4, "last": 4, "start": 1.0, "end": 1.15})
    assert stammers.find(a, ws, [])["count"] == 1          # overlapping restarts are one stammer
    del found[1]
    found[0]["gain"] = 900
    assert stammers.find(a, ws, [])["count"] == 0


def test_transcribed_repeats_count_except_across_punctuation(monkeypatch):
    a = rec(voice(np.full(3 * SR, 130)))
    monkeypatch.setattr(stammers, "check_piece", lambda job: [])
    t = [(i * .3, i * .3 + .3) for i in range(8)]
    r = stammers.find(a, said("we we need to need to go now", t), [])
    assert [e["kind"] for e in r["events"]] == ["word repeated", "words repeated"]
    assert stammers.find(a, said("no, no we will not go", t), [])["count"] == 0


def test_abrupt_stop_needs_a_reason():
    ws = said("cut the housing budget now", [(0, .3), (.3, .5), (.9, 1.4), (1.8, 2.2), (2.6, 3)])
    gap = lambda i, d=.7: {"start": ws[i]["end"], "end": ws[i + 1]["start"], "seconds": d, "after_word": i,
                     "place": "inside a phrase"}
    snd = [{"phone": "IH", "start": 0, "end": d, "word": w} for w, d in ((0, .1), (1, .1), (2, .1), (3, .2))]
    r = stammers.abrupt(ws, snd, {"events": [gap(1), gap(2), gap(3)]}, {"events": []})
    # after "the"; an unstretched "housing"; "budget" was stretched, so it reads as planned
    assert [e["after_word"] for e in r["events"]] == [1, 2]
    assert stammers.abrupt(ws, snd, {"events": [gap(1, .59)]}, {"events": []})["count"] == 0


def test_word_timed_inside_a_pause_is_still_lined_up(monkeypatch):
    # Regression: such a word belonged to no piece and kept its rough time.
    analysis = sys.modules["bachimeter.analyze"]
    seen = []
    monkeypatch.setattr(analysis, "align_piece", lambda job: seen.append([w["text"] for w in job[1]]))
    a = rec(voice(np.full(30 * SR, 130)))
    ws = said("one because two", [(1, 2), (11.7, 12.1), (14, 15)])
    analysis.run(analysis.align_all(a, [(0, 11), (13, 24)], ws))
    assert sum(seen, []) == ["one", "because", "two"]


def test_monotone_to_over_the_top_needs_push_as_well_as_wide_pitch():
    rng = np.random.default_rng(0)
    n = 4000
    for spread, push, zone in ((0.08, -10, "monotone"), (0.20, -10, "between"),
                               (0.35, -10, "over the top"), (0.35, -18, "wide but not pushed")):
        f0 = 150 * (1 + spread * rng.normal(size=n).clip(-2.5, 2.5))
        win = liveliness.measure(f0, np.full(n, float(push)))
        assert {liveliness.zone(w) for w in win} == {zone}
    assert liveliness.measure(np.full(n, np.nan), np.zeros(n)) == []


def test_vocal_push_ignores_volume():
    a = rec(syllables(4, 12, 150))
    b = audio.from_samples(a.x * 0.1, SR)
    assert np.allclose(np.median(liveliness.push(a)), np.median(liveliness.push(b)), atol=0.1)


def spoken(change=None, at=10, n=20):
    """n equal words; one of them can be louder, longer or higher."""
    parts, ws, snd, t = [], [], [], 0.0
    for i in range(n):
        k = change if i == at else None
        d = 0.45 if k == "length" else 0.3
        hump = np.sin(np.linspace(0, np.pi, int(d * SR)))      # pitch rises and falls in every word
        y = fade(voice(130 * 2 ** (hump * (8 if k == "pitch" else 1 + 0.3 * (i % 3)) / 12)), 0.02)
        y = y / y.std() * (0.2 if k == "loudness" else 0.06 + 0.003 * (i % 4))
        ws.append({"text": f"w{i}", "start": t, "end": t + d})
        snd.append({"phone": "AA", "start": t, "end": t + d, "word": i})
        parts += [y, silence(0.05)]
        t += len(y) / SR + 0.05
    return rec(*parts), ws, snd


@pytest.mark.parametrize("cue", ["length", "pitch"])
def test_emphasis_is_put_on_the_word_that_stands_out(cue):
    a, ws, snd = spoken(cue)
    r = emphasis.detect(a, pitch.track(a), ws, snd)
    top = max(r["events"], key=lambda e: e["strength"])
    assert top["word"] == 10 and top["by"][0] == cue
    # A word left out (a stammer, say) is never called emphasized.
    r = emphasis.detect(a, pitch.track(a), ws, snd, {10})
    assert all(e["word"] != 10 for e in r["events"])


def test_louder_word_has_the_highest_loudness_cue():
    a, ws, snd = spoken("loudness")                  # counts half, so it rarely marks a word by itself
    assert np.argmax(emphasis.measure(a, pitch.track(a), ws, snd)["loudness"]) == 10


def test_word_beside_a_more_emphasized_one_is_lowered():
    ws = [{"start": t, "end": t + 0.3} for t in (0.0, 0.35, 2.0)]
    c = {k: np.array([1.0, 2.0, 1.0]) for k in emphasis.WEIGHTS}
    assert np.allclose(emphasis.strength(c, ws), [3 - S.EMPHASIS_BESIDE, 6, 3])


def test_long_words_are_not_emphasized_for_being_long():
    a, ws, snd = spoken("length")
    w = ws[10]                                       # same length, but it has more sounds to say
    mid = w["start"] + 0.15
    snd[10:11] = [{"phone": "AA", "start": w["start"], "end": mid, "word": 10},
                  {"phone": "S", "start": mid, "end": w["end"], "word": 10}]
    c = emphasis.measure(a, pitch.track(a), ws, snd)
    assert c["length"][10] <= 0.1


def test_low_track_follows_an_ending_far_below_the_usual_pitch():
    # Regression: the main tracker's floor hid low endings or doubled them, which faked rises.
    f = np.full(5 * SR, 190.0)
    f[4 * SR:] = 95
    a = rec(voice(f), silence(.5))
    f0 = pitch.track(a)
    assert np.nanmedian(pitch.low_track(a, f0)[430:490]) == pytest.approx(95, rel=.03)


def test_rushed_needs_a_clear_jump_and_a_fast_voice():
    def run(slow, fast):
        """60 s at one pace with 15 s of another in the middle."""
        t, ws = 0.0, []
        while t < 60:
            d = 1 / (fast if 25 <= t < 40 else slow)
            ws.append({"start": t, "end": t + d, "filler": False, "syllables": 1})
            t += d
        spans = [(s, s + 10) for s in range(0, 51, 5)]
        return rhythm.pace([], [(0, 60)], spans, ws, [])
    assert run(5, 7.5)["rushed_count"] == 1
    assert run(5, 6)["rushed_count"] == 0            # a little faster
    assert run(4, 6)["rushed_count"] == 0            # much faster, but only from slow to normal


def test_only_a_word_far_below_the_usual_match_is_unclear():
    ws = [{"text": t, "start": i, "end": i + .2, "in_dictionary": True, "filler": False}
          for i, t in enumerate(["plain"] * 8 + ["mumbled", "because", "2024"])]
    snd = [{"phone": "T", "start": i, "end": i + .2, "word": i, "free": 0, "score": -2400 if i > 7 else -100 * i}
           for i in range(11)]
    r = sounds.enunciation(sounds.Formants(rec(phrase(0))), snd, ws)
    assert [w["text"] for w in r["unclear_words"]] == ["mumbled"]


def rubric(*rows, **more):
    out = []
    for k, m, w, p in rows:
        a, _, b = m.partition(" / ")
        out.append({"key": k, "name": k, "measure": a, "unit": "", "weight": w, "points": p} | ({"divide_by": b} if b else {}))
    return {"features": out, **more}


def test_score_is_the_weighted_average_of_the_points():
    f = {"a": {"x": 5}, "b": {"y": 3, "z": 4}}
    r = scoring.score(f, rubric=rubric(("a", "a.x", 3, [[0, 0], [10, 10]]), ("b", "b.y / b.z", 1, [[.5, 10], [1, 0]])))
    assert [q["earned"] for q in r["features"]] == [5, 5]
    assert r["total"] == 50


def test_points_are_flat_outside_the_range():
    r = rubric(("a", "a", 1, [[1, 2], [2, 8]]))
    assert [scoring.score({"a": v}, rubric=r)["total"] for v in (-5, 1, 1.5, 2, 99)] == [20, 20, 50, 80, 80]


def test_unmeasured_features_are_left_out_and_the_rest_count_for_more():
    row = [[0, 0], [10, 10]]
    r = rubric(("a", "a.x", 2, row), ("b", "b.x", 1, row), ("c", "c.x / c.n", 1, row))
    f = {"a": {"x": 7}, "b": {"measurable": False, "x": 1}, "c": {"x": 1, "n": 0}}
    got = scoring.score(f, rubric=r)
    assert got["total"] == 70 and [q["earned"] for q in got["features"]] == [7, None, None]
    assert scoring.score({"b": {"x": 7}}, rubric=r)["total"] is None        # too little measured to score


def test_mistakes_in_the_rubric_are_named(tmp_path):
    for bad, word in (('{"features": [', "JSON"), (json.dumps(rubric(("Pace", "a", 1, [[5, 1], [2, 3]]))), "Pace"),
                      (json.dumps(rubric(("Pace", "a", 1, [[1, 1], [2, 30]]))), "Pace")):
        (tmp_path / "r.json").write_text(bad)
        with pytest.raises(ValueError, match=word):
            scoring.load(tmp_path / "r.json")


def test_every_row_of_the_shipped_rubric_finds_its_measurement():
    """Catches a renamed measurement: the first part of each path must exist without a transcript."""
    a = audio.from_samples(np.concatenate([phrase(5), silence(.6), phrase(-4)] * 2), SR)
    f = analyze(a, stt_model=None)["features"]
    for row in scoring.load()["features"]:
        assert all(row[k].split(".")[0] in f for k in ("measure", "divide_by") if k in row), row["name"]


def test_a_weight_of_zero_shows_the_amount_without_scoring_it():
    r = rubric(("a", "a", 1, [[0, 0], [10, 10]]), ("b", "b", 0, []))
    got = scoring.score({"a": 5, "b": 3}, rubric=r)
    assert got["total"] == 50 and got["features"][1]["amount"] == 3 and got["features"][1]["earned"] is None


def test_noisy_recording_is_scored_but_marked_unreliable():
    r = rubric(("a", "a", 1, [[0, 0], [10, 10]]))
    assert scoring.score({"a": 5}, {"speech_above_background_db": 9.0}, r)["unreliable"]
    assert not scoring.score({"a": 5}, {"speech_above_background_db": 30.0}, r)["unreliable"]
    assert "hum" in scoring.score({"a": 5, "pitch_variation": {"median_hz": 61}}, {}, r)["unreliable"]
    assert "pauses" in scoring.score({"a": 5, "pauses": {"per_minute": 2}}, {}, r)["unreliable"]


def test_flagged_s_words_count_only_when_s_and_sh_are_close():
    from bachimeter.accent import confirmed
    assert [confirmed(.2, {"difference_khz": k}) for k in (1.5, 2.0, 2.25, 2.5, 3.5)] == [.2, .2, .1, 0, 0]
    assert confirmed(.2, {"measurable": False}) is None


@pytest.mark.parametrize("ext, codec", [("m4a", "aac"), ("mp3", "mp3"), ("webm", "libopus"), ("aiff", "pcm_s16be"),
                                        ("wma", "wmav2"), ("mov", "aac")])
def test_common_formats_load(tmp_path, ext, codec):
    import av
    x = voice(np.full(2 * 48000, 130.0), sr=48000) * .3
    path = tmp_path / f"a.{ext}"
    with av.open(str(path), "w", format="asf" if ext == "wma" else None) as f:
        st = f.add_stream(codec, rate=48000, layout="mono", bit_rate=96000)
        fr = av.AudioFrame.from_ndarray((x * 32767).astype(np.int16)[None], format="s16", layout="mono")
        fr.sample_rate = 48000
        to = av.AudioResampler(format=st.codec_context.format, layout="mono", rate=48000, frame_size=st.codec_context.frame_size or None)
        for q in [*to.resample(fr), *to.resample(None)]:
            f.mux(st.encode(q))
        f.mux(st.encode(None))
    a = audio.load(str(path))
    assert a.sr == 48000 and a.duration == pytest.approx(2, abs=.1)
    assert np.sqrt(np.mean(a.x ** 2)) == pytest.approx(np.sqrt(np.mean(x ** 2)), rel=.1)


def test_a_file_that_is_not_audio_gives_a_clear_message(tmp_path):
    p = tmp_path / "a.m4a"
    p.write_bytes(b"not audio at all" * 100)
    with pytest.raises(ValueError, match="could not be read"):
        audio.load(str(p))
