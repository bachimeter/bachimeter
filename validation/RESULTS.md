# What has and hasn't been checked (version 0.16.0)

## Artificial voices
The automatic tests pass. They cover pitch spread, syllable rate, pauses, rising endings, fry
(and ordinary low voices not being called fry), vowel resonances, S-like noise, and volume.

## One flaw planted at a time
A 43 s clip (1:29-2:12) of one male speaker in an echoing room:

| Planted | Reading before | Reading after |
|---|---|---|
| Pitch movement cut to 30% | 3.15 semitones | 1.10 |
| 25% faster | 4.65 syllables/s | 5.86 |
| 5 phrase endings raised 14 semitones | 0 rises | 1 |
| 5 "uh" sounds in pauses | 0 fillers | 5 |
| 5 creaky stretches | 0 fry | 5 |
| Loudness evened out | 6.13 dB spread | 4.88 |
| 20 dB quieter | | no reading changed |
| Extra echo | | pace -5%, one false fry event |

**Uptalk now misses most planted rises.** The bar is 8 measured semitones (7.5 before 0.16.0, when the test below was run), and only the voiced part of
the last 0.35 s is measured, so the five 14-semitone rises read as 3 to 12. The bar was set from
the numbers the tool shows, so it is on this same scale.

On the full speech (0:30-3:39):

| Planted | Reading before | Reading after |
|---|---|---|
| S muffled | S and SH 1.84 kHz apart | 0.85 |
| Transcript words shuffled, so sounds no longer fit | sound match 0.01 | -0.57 |

**Fillers** were tested only with planted "uh" sounds, never with natural ones marked by a person. In
one speech a borderline held vowel (8:24) was counted or not depending on where the recording was cut.

## Pauses
Pauses of known length were planted between words that had none, in two clips of about 65 s
(two speakers, both in echoing rooms, with a fading echo added to each pause).

| Planted | Found | Average length measured |
|---|---|---|
| none (control) | 0 of 12 | |
| 0.1 s | 3 of 12 | 0.21 s |
| 0.15 s | 4 of 12 | 0.17 s |
| 0.2 s | 11 of 11 | 0.25 s |
| 0.3 s | 10 of 10 | 0.29 s |
| 0.5 s | 10 of 10 | 0.55 s |
| 0.8 s | 10 of 10 | 0.83 s |

The two pause settings (0.2 s and 10 dB) were adjusted on these same clips.

## Monotone to overdramatic
The monotone line (15%) is from Hincks 2005: 18 Swedish students, 8 raters. No paper found gives
an upper line. Ours was set on 7 TED speakers and then left alone.
The tables below used the 15% line. Since 0.16.0 the tool uses 17%, because a listener found that small
variation passed too easily, so it now marks more than they show.

| TED talks as they are | Monotone | Overdramatic |
|---|---|---|
| 7 speakers used to set the upper line | 13% of windows (0-37%) | 3% (0-10%) |
| 10 other speakers | 11% (0-63%) | 5% (0-25%) |

Pitch alone would have marked 19% of the other speakers' windows, including nearly half of
two quiet talkers, which is why a pushed voice is also required.

90 s clips of the 10 other speakers, changed by a known amount:

| Pitch movement | Vocal push | Monotone | Overdramatic |
|---|---|---|---|
| x0.25 | unchanged | 100% | 0% |
| x0.5 | unchanged | 95% | 0% |
| x0.75 | unchanged | 38% | 0% |
| unchanged | unchanged | 12% | 6% |
| unchanged | +6 dB | 13% | 10% |
| x1.5 | unchanged | 3% | 28% |
| x1.5 | +6 dB | 4% | 62% |
| x2 | +6 dB | 1% | 82% |

The push was imitated by brightening the sound, which is easier than a real pushed voice. It also
shows the weakness: a bright microphone has the same effect. No listener has rated any of this.
Stretches near the upper line come and go with small changes to it.

## Emphasized words
Compared with recordings in which people had already marked the emphasis. The method, weights and
cutoffs were chosen on 11 speakers; the numbers here are from the 10 others.

**Short sentences read with the stress on a chosen word** (StressPresso, 2 speakers, 757 words):

| | Words marked | Marks that were right | Stressed words found |
|---|---|---|---|
| Version 0.6.1 | 16% | 80% | 84% |
| **Version 0.7.0** | 14% | 96% | 86% |

**Methods compared**, each marking the same 14% of the words. The last column is how closely the
strength follows the share of listeners who marked a word in audiobooks (Morrison et al. 2024,
8 speakers, 3,598 words, at least 8 listeners each), after taking out plain word length:

| Method | Marks that were right | Stressed words found | Agreement with listeners |
|---|---|---|---|
| Version 0.7.0 | 95% | 87% | 0.47 |
| Version 0.6 | 86% | 78% | 0.42 |
| Wavelets on pitch, energy and length (after Suni et al. 2017) | 70% | 64% | 0.44 |
| Rule on energy, length and pitch movement (after Tamburini 2003) | 66% | 60% | 0.39 |

The gain over 0.6 is 9 points (95% interval 4 to 14) and 0.05 (0.04 to 0.07). The last two are our
own shortened versions of the published methods, not the authors' code, and were not adjusted.

In the audiobooks 51% of listeners also marked a word the tool marked, against 19% for the other
words. When one listener marked a word, 41% of the others did, against 16%.

Listeners mostly marked long, meaningful words. Word length alone, with no sound at all, predicted
their marks (correlation 0.54), so the tool deliberately ignores it and measures only extra length.

Not checked: debate speeches, echoing rooms, or transcripts with mistakes.

## Stumbles
Seven CMU ARCTIC readers, about 1.2 minutes each. "Planted" means a piece of the reader's own word
was said twice. The bar was raised in 0.12.0, from a fit gain of 300 to 1100,
because a listener judged about 70% of the marks in debate speeches to be wrong.

| Planted | Found at 300 | Found at 1100 |
|---|---|---|
| Start of a word said twice (0.10-0.18 s) | 17 of 22 | 9 of 22 |
| Whole word said twice | 27 of 27 | 27 of 27 |

With nothing planted, 8 minutes of fluent reading gave 5 stumbles at 300 and none at 1100.
In 26 Senate speeches a bar of 1100 kept about 3 in 10 of the old marks. All four stammers the listener
confirmed by ear still pass. **Short repeats of a word's first sounds are now often missed**, which is
the price of fewer false marks. The bar was then lowered slightly, to
1000, after listening found no false marks but some small misses. That brought some
false marks back, so 0.16.0 uses 1050. Neither 1000 nor 1050 was tested on planted repeats.

These are clean studio recordings, and a planted copy is an easier target than a natural
stammer. No full debate speech has been checked against marks made by a person.

## Accent and lisp
CMU ARCTIC read sentences, 16 kHz studio audio. Rules and margin were chosen on sentences 1-40
of these same speakers; the numbers are from sentences 41-60, which were not used before.
"Planted" means every clear S was overwritten with that speaker's own TH or SH.

| Speaker | Accent | Words flagged as accented | S/Z words flagged | after planting TH | after planting SH |
|---|---|---|---|---|---|
| bdl | US | 0% | 2% | 40% | 47% |
| slt | US | 1% | 0% | 53% | 36% |
| clb | US | 0% | 2% | 47% | 71% |
| rms | US | 0% | 16% | 27% | 71% |
| jmk | Canadian | 1% | 0% | 53% | 69% |
| awb | Scottish | 2% | 7% | 49% | 67% |
| ksp | Indian | 12% | 2% | 47% | 51% |

So a strong accent stands out and a lighter one barely does. One US speaker (rms) reached 16%
on the lisp test without having a planted lisp, so "some sign" is weak evidence.
On the sample speech: accent 1 word of 210 or so, lisp 2%. The accent bar was raised in 0.9.1 (R/L swaps dropped too), so a
strong accent shows about half as many words as before.

## Known gaps
- The accent test rests on one speaker each for Scottish, Indian and Canadian English.
- No recording of a person with a lisp has been tested.
- No natural uptalk, fry or mumbling has been checked against marks made by a person.
- One recording and one voice. Nothing is known yet about other voices or accents.
- A few settings, such as the pause level and the loudness-peak filter, were
  chosen while looking at this recording. That was to make detection work, not to rate the
  speaker, but it means this recording cannot serve as an independent test.
- Speeding up the audio produced 2 false fry events, so treat short fry events with doubt.

## Score
The ranges in `rubric.json` come from 90 speeches by 43 finalists in three rounds, together with
published studies. Two of the three rooms were noisy and echoing, so readings that noise changes use
only the clean 2025 Senate recording. The app gives the same score and the same points as the scoring
script on its three example speeches.

Stumbles, fillers and vocal fry earn full points only at zero. The detectors make a few mistakes, so a
clean speech can still lose a little there.

The app does not clean noise or echo, so a poor recording scores lower than it should.

Not checked: whether the score agrees with judges, or how weaker speakers score.
