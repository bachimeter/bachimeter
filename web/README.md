# The browser version

The website runs the same Python code as the desktop app, inside the visitor's browser. The recording
never leaves their computer: there is no server, only files to download.

| File | Job |
|---|---|
| `app.js` | Starts the workers and passes work between them. The page itself is `bachimeter/upload.html` |
| `py-worker.js`, `engine.py` | Run the `bachimeter` package with Pyodide (Python compiled for browsers). Several run at once to share the sound checks |
| `whisper-worker.js` | Speech-to-text with Whisper small.en: on the graphics chip through WebGPU where there is one, otherwise on the processor |
| `sw.js` | Lets the browser use several processor cores, and keeps the newest report in the browser so it can be reloaded |
| `lib/` | The libraries, ready to serve |
| `patches/`, `build_libs.sh` | How the two compiled libraries in `lib/wheels/` were made |
| `bundle/` | How the Whisper-only build of Transformers.js in `lib/` was made: `npm i @huggingface/transformers@4.3.2 esbuild`, then `node bundle.mjs ../lib` |
| `build_site.py` | Puts everything together in one folder |

To try it on your own computer:

    python web/build_site.py site
    python -m http.server --bind 127.0.0.1 -d site 8000

then open http://127.0.0.1:8000. To publish, put the contents of `site` on the `gh-pages` branch.

The first visit downloads about 60 MB from the website (90 MB with WebGPU) and the speech-to-text model,
about 300 MB, from huggingface.co. The browser keeps the model for later visits.

## Differences from the desktop app

- Speech-to-text uses the same Whisper model in another file format and without beam search, so a
  few words differ, and with them the counts that depend on the transcript.
- Praat adds numbers up in 64 bits instead of 80, as it already does on Macs with Apple chips.
- Files Python can't open (m4a, video) are decoded by the browser at 48 kHz.
- `rubric.json` can't be edited on the website.

## What has been checked

One 189-second speech, same recording in both (version 0.15.0, December 2026):

| | Python app | Browser (Chrome on Linux) |
|---|---|---|
| Score | 93.3 | 92.6 |
| Words written down | 505 | 505, one different |
| Time on a slow 4-core server without a graphics chip | 1 min 50 s | 5 min 33 s |

Given the same transcript, both give 93.3. The rest of the gap comes from punctuation and word timing.
A 45-second clip scored 87.7 in Chrome and in WebKitGTK, which shares Safari's engine, both on Linux.
Safari itself, Firefox, phones and a real graphics chip have not been tested. When the graphics chip fails or
takes over a minute for one piece, the processor takes over; that switch was tested.
`build_libs.sh` lists the steps that were used, but has not been run from start to finish as one script.

## Libraries in lib/

| Library | Version | License | Source |
|---|---|---|---|
| Parselmouth (Praat) | 0.4.7, patched | GPL-3.0-or-later | https://pypi.org/project/praat-parselmouth/0.4.7/ and `patches/` |
| PocketSphinx | 5.1.1, patched, large language model left out | BSD-2-Clause | https://pypi.org/project/pocketsphinx/5.1.1/ and `patches/` |
| Pyodide, with NumPy, SciPy, soundfile, cffi, pycparser | 314.0.8 | MPL-2.0; packages BSD, MIT and LGPL (libsndfile) | https://github.com/pyodide/pyodide |
| Transformers.js | 4.3.2 | Apache-2.0 | https://github.com/huggingface/transformers.js |
| ONNX Runtime Web | 1.31.0-dev.20260914-8d85527a0 | MIT | https://github.com/microsoft/onnxruntime |
| num2words | 0.5.14 | LGPL-2.1 | https://pypi.org/project/num2words/ |
