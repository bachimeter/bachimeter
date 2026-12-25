# Bachimeter

Measures how a recorded speech is delivered: pitch, pace, pauses, stammers, abrupt stops, fillers, loudness, uptalk, emphasized words, monotone and
over-the-top stretches, enunciation, accent, lisp and vocal fry. It shows graphs and a transcript in which every word
that triggered something is highlighted in that feature's color.

Each speech gets a score from 0 to 100, with the amount of every feature and the points it earned.
It says how close the delivery is to 43 finalists from three rounds: the 2025 Senate final and the
2025 and 2026 Tournament of Champions finals. **The score is a draft.** All of them are strong, so it
can't say who would win, and it has not been compared with judges' rankings or weaker speakers yet.

The score is marked unreliable when the background noise is close to the speech, or when the pitch or
the pauses can't be read. Lighter noise and echo still lower it without a warning.

## Use it in the browser

Open **https://bachimeter.github.io/bachimeter/**, press Record or Upload audio, and wait. Nothing to install.
The recording stays on your computer: the page downloads the program and runs it there. The first visit
downloads about 400 MB, so use Wi-Fi. How it works and how to change it: [web/README.md](web/README.md).

## Install and run on your own computer

You need Python 3.10 or newer. In this folder:

    python -m venv .venv
    .venv/bin/pip install -e .         # Windows: .venv\Scripts\pip install -e .
    .venv/bin/bachimeter app           # Windows: .venv\Scripts\bachimeter app

That opens the app in your browser. Press Record to use the microphone, or Upload audio for a file
(wav, mp3, m4a, aac, flac, ogg, wma, aiff, amr, webm, mp4 and similar), then wait a minute or two. The recorder
saves uncompressed WAV with noise removal and automatic volume switched off where the browser allows it.
To work from
the command line instead, run `bachimeter speech.wav`.

The first run downloads the speech-to-text model (about 500 MB). After that everything runs
on your computer and no audio leaves it.

If the file also holds questioning or a chair talking, the longest block of speech is used.
Choose the part yourself with `--start 30 --end 215` (seconds). Record as WAV at 44.1 kHz
with noise suppression off; compressed or phone audio weakens the S/SH and enunciation numbers.

On the command line, four files appear beside the recording:

| File | Use |
|---|---|
| `NAME.report.html` | The score, graphs, transcript and audio in one file. Opens in any browser and can be sent to someone |
| `NAME.summary.txt` | Readable summary |
| `NAME.labels.txt` | Every event with its time. In Audacity: open the recording, then File > Import > Labels, and listen to each one |
| `NAME.bachimeter.json` | Everything, including pitch and loudness over time for graphs |

## Changing the score

Every range and weight is in `bachimeter/rubric.json`. Open it in a text editor. A few lines per row:

    {"key": "stammers", "name": "Stammers", "measure": "stammers.per_minute", "unit": "per minute",
     "weight": 8, "points": [[0, 10], [8, 0]], "why": "..."}

- `points` are pairs of an amount and the points it earns, out of 10. Here no stammers earn
  10, 8 a minute or more earn 0, and 4 earn 5. Amounts must go from low to high. An amount
  written as a share runs from 0 to 1, so 0.15 is 15%.
- `divide_by`, on some rows, is a second measurement that the first is divided by.
- `finalists`, where given, is the middle half of the finalists (25%, 50%, 75%), shown for comparison.
- `weight` is how much the row counts against the others. 0 shows it without scoring it.

The score is the weighted average of the points, times 10. A feature that could not be measured is
left out and the rest count for more. Below half the total weight there is no score.

Save the file and reload the report in the app: the score changes at once, with no new analysis.
For a saved result, run `bachimeter NAME.bachimeter.json --rescore`. What counts as an event in
the first place, such as how long a pause must be, is in `bachimeter/settings.py`.

## Where AI is and isn't used

Whisper, a neural speech-to-text model, writes down the words. That is all it does; it never
rates the speaker. `--no-stt` turns it off, at the cost of stammers, abrupt stops, fillers, emphasis, enunciation, accent and lisp.
PocketSphinx (older statistical models, no neural network) then finds where each word and
sound sits in the audio. Every measurement is ordinary signal processing you can read below, and the score is plain arithmetic.

## How each feature is measured

| Feature | Method | Weak spots |
|---|---|---|
| Pitch variation | Spread of pitch in semitones around the speaker's own median (Praat), overall and per 10 s | Heavy echo or music |
| Monotone to over the top | Every 10 s: pitch spread (standard deviation divided by average pitch) and vocal push (energy at 1-5 kHz against below 1 kHz). Under 15% spread is monotone (Hincks 2005). Over the top needs a spread above 26.5% and a pushed voice | No study gives the upper line; ours comes from 7 TED speakers. Push depends on the microphone's tone. Loudness spread is left out because it did not track listener ratings in Niebuhr & Skarnitzl's 2021 study |
| Emphasized words | Four measurements of each word against the four words on either side: how far and how long its pitch stays above the speaker's running pitch, time beyond what its own sounds usually take, pitch range (half weight) and loudness (half weight). A word beside a stronger one needs more. The cues follow Kochanski et al. 2005 and Breen et al. 2010, and keeping local peaks follows Tamburini 2003; the first measurement and the weights are ours | Compares a speaker with themself, so a flat speech still gets some. Misses emphasis made with a pause, a whisper or loudness alone. Listeners themselves agree only loosely |
| Pace | Dictionary syllables per second, minus pauses, and words per minute. A stretch of about 10 s is called rushed when it is at least 30% faster than the speaker's own usual pace and at least 6.5 syllables a second | Bars are a guess. A short burst inside 10 s can be averaged away |
| Pauses | Every break between words of 0.1 s or more, with its length and whether it falls at a sentence end, a comma or inside a phrase. Change `PAUSE_MIN_S` in `settings.py` to use another minimum | Reliable from about 0.3 s. Many under 0.2 s are missed in echoing rooms. Placement relies on Whisper's punctuation |
| Stammers | The audio is lined up with the transcript twice: once with every word said once, and once allowing a word's first sounds, a word or a phrase to be said again. The restart is kept only when it fits far better, so stammers that speech-to-text tidied away still show | The bar is high to avoid false marks, so short repeats of a word's first sounds are often missed |
| Abrupt stops | A pause of 0.6 s or more that the voice did not prepare for: inside a phrase with the last syllable not stretched, right after a word like "the", in the middle of a word, or beside a stammer | Always "possible". Code can't tell a slip from a deliberate stop, and depends on Whisper's punctuation |
| Fillers | "Um" and "uh" in the transcript, plus held, level vowels where no word was found | Fillers run into the next word ("and-uh") can be missed. "Like" and "you know" are listed but not counted |
| Loudness | Average and spread in dB | The average depends on the mic; use the spread |
| Uptalk | Pitch rise of 7.5 semitones or more over the last 0.35 s before a pause, sorted into statement, mid-sentence or question from the transcript's punctuation. Questions are shown but not counted | Only the voiced part of the rise is measured, so the true rise is often larger than the number |
| Enunciation | (1) Area between the vowels EE, A, AH, OO. (2) How well each sound fits what it should be, against the best-fitting sound (after Witt & Young's goodness of pronunciation). A word is marked only when it fits far worse than the speaker's usual word | Accent, echo and mic shift both. Numbers and "because" are never marked |
| Vocal fry | Slow, separate, similar-looking voice pulses (after Ishi et al.), at 25 to 80 pulses a second | Very short events may be glottal stops rather than fry. Slower creaks are left out |
| Accent | Each word is tested against General American and against versions with one sound swapped (such as TH as T, V as W, a dropped R). A word counts only when a swapped version fits much better. R and L are not compared, and numbers are skipped | Reports sounds, never origin. Misses melody and rhythm, and accents close to American, such as Scottish |
| Lisp | The same test, with a lower bar, with S or Z swapped for TH, or S for SH. The result is one number: those words count in full when S and SH are within 2 kHz of each other, and fade out by 2.5 kHz | Tested on planted lisps only, never on a person who has one |

An accent is a difference from one reference, not a fault. The lisp result is a sound
measurement, not a diagnosis.

Every threshold is in `bachimeter/settings.py`, marked `[published]`, `[calibrated]`, `[by ear]` or `[guess]`.

## Checking it

    pip install ".[dev]" && pytest                # artificial voices with known answers
    python validation/planted.py speech.wav --start 89 --end 132   # one planted flaw at a time
    python validation/pauses.py speech.wav --start 34 --end 100    # pauses of known length
    python validation/stammers.py                 # planted stammers and stops (needs pyarrow)
    python validation/emphasis.py                 # words that listeners marked (needs pyarrow)
    python validation/liveliness.py               # flattened and exaggerated TED talks (needs pyarrow)
    python validation/accents.py                  # speakers with known accents (needs pyarrow)

Results and known gaps: [validation/RESULTS.md](validation/RESULTS.md).

## Using it from other code

    from bachimeter import analyze
    result = analyze("speech.wav")      # a plain dictionary, ready for a website or graphs

## License

GPL-3.0-or-later, because Parselmouth (Praat) is GPL. Anyone given a copy of the program must
also be able to get its source.
