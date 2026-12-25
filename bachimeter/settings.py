"""Every adjustable number in one place.

NOTHING HERE HAS BEEN TUNED ON DEBATE SPEECHES. Each value is marked:
  [published]  taken from a cited method
  [by ear]     set by listening to the results
  [guess]      a starting point to be replaced once ranked recordings are used
These decide what counts as an *event*. The score ranges and weights are in rubric.json.
"""

# --- finding speech -----------------------------------------------------
SILENCE_DB_BELOW_PEAK = 25.0   # [published] de Jong & Wempe syllable nuclei v3 default
PAUSE_DB_BELOW_PEAK = 20.0     # [guess] stricter than the published 25, because room echo
                               #         fills pauses and hid most of them at 25
MIN_PAUSE_S = 0.30             # [published] same. Splits speech into phrases for uptalk and pace
SECTION_GAP_S = 4.0            # [guess] a longer silence splits speech / questioning
MIN_SPEECH_BLIP_S = 0.08       # [guess] shorter sounds are ignored as clicks

# --- pauses (the list of every pause) -----------------------------------
PAUSE_MIN_S = 0.10             # [guess] shortest pause listed. Change this one to match a study
PAUSE_SURE_S = 0.20            # [guess] a silence this long at a word edge is a pause even if
                               #         the aligner saw no break; shorter may be a consonant
PAUSE_LOCAL_DROP_DB = 10.0     # [guess] at a break found by the aligner, how far the sound must
                               #         drop below the words on both sides

# --- syllables ----------------------------------------------------------
SYLLABLE_DIP_DB = 2.0          # [published] de Jong & Wempe v3 default

# --- windows used for "how does this change over the speech" ------------
WINDOW_S = 10.0                # [guess]
WINDOW_STEP_S = 5.0            # [guess]

# --- stretches that stand out from the rest of the same speech ----------
RUSH_RATIO = 1.3               # [guess] a rushed stretch is this many times the speaker's own usual pace
RUSH_MIN_SYLLABLES = 6.5       # [guess] ... and at least this many syllables a second, so a slow
                               #         speaker returning to a normal pace is not called rushed
QUIET_WINDOW_DB = 3.0          # [guess] this far below the speaker's own average loudness

# --- monotone to over the top -------------------------------------------
LIVELY_WINDOW_S = 10.0         # [published] Hincks 2005 measured ten-second samples
LIVELY_STEP_S = 2.5            # [guess]
LIVELY_MIN_VOICED_S = 2.0      # [guess] voiced speech needed in a window
MONOTONE_SPREAD = 0.15         # [published] Hincks 2005: samples below about this were mostly rated
                               #         monotone (18 Swedish students, 8 raters)
OVER_SPREAD = 0.265            # [guess] no paper gives this. Wider than 95% of the windows of
                               #         7 TED speakers. Never adjusted to a debate speech
OVER_PUSH_DB = -13.4           # [guess] vocal push of a typical window of the same 7 speakers

# --- uptalk -------------------------------------------------------------
UPTALK_RISE_ST = 7.5           # [by ear] rise over the end of a phrase, in semitones
UPTALK_LOOKBACK_S = 0.35       # [guess] how much of the phrase ending is inspected
UPTALK_MAX_END_GAP_S = 0.25    # [guess] pitch must run close to the end of the phrase

# --- um and uh (not reported; keeps them from passing as pauses or stammers) ------------------------------------------------------------
FILLER_MIN_S = 0.28            # [guess] shortest um/uh accepted without STT support
FILLER_MIN_OUTSIDE_WORDS = 0.6 # [guess] share of it that must fall where no word was found
FILLER_MAX_PITCH_SD_ST = 1.0   # [guess] fillers are held at a nearly level pitch
FILLER_MAX_FORMANT_CV = 0.12   # [guess] ... and with a nearly unmoving mouth

# --- emphasized words ---------------------------------------------------
EMPHASIS_NEIGHBORS = 4         # [calibrated] words on each side that a word is compared with
EMPHASIS_BREAK_S = 0.15        # [guess] a gap this long after a word means it came before a break
EMPHASIS_PITCH_SMOOTH_S = 0.75 # [calibrated] how slowly the running pitch follows the voice
EMPHASIS_APART_S = 0.5         # [guess] words further apart than this don't compete
EMPHASIS_BESIDE = 1.5          # [calibrated] taken off a word beside a more emphasized one
EMPHASIS_MIN = 3.0             # [calibrated] total needed. Raise it to highlight fewer words
EMPHASIS_CUE = 0.7             # [guess] a cue this far above the neighbors is named as a reason

# --- stammers and abrupt stops -------------------------------------------
STAMMER_MIN_GAIN = 1000        # [by ear] how much better the sound must fit with a restart than with
                               # every word said once. Raised from 300 because about 70% of marks
                               # sounded wrong, then lowered slightly from 1100
STAMMER_MIN_S = 0.06           # [guess] shortest repeated piece
ABRUPT_MIN_S = 0.60            # [by ear] shortest pause that can be an abrupt stop
ABRUPT_MAX_STRETCH = 1.15      # [guess] last syllable no longer than this times the usual length;
                               #         1.0 is typical where the speaker does not pause at all

# --- low voices ---------------------------------------------------------
LOW_FLOOR_RATIO = 0.4          # [guess] lowest pitch searched, against the speaker's lower quartile.
                               #         The main tracker stops at 0.75, above many phrase endings

# --- vocal fry (after Ishi et al. 2008, values as listed in Drugman 2012) ----
FRY_POWER_PEAK_DB = 7.0        # [published] PwP
FRY_MAX_PERIODICITY = 0.5      # [published] IFP
FRY_MIN_PULSE_SIMILARITY = 0.5 # [published] IPS
FRY_MAX_PULSE_GAP_S = 0.100    # [published]
FRY_MIN_PULSE_GAP_S = 0.0125   # [guess] = 80 pulses/s; faster is ordinary low voice
FRY_MIN_PULSES = 4             # [guess]
FRY_MIN_RATE = 25              # [by ear] pulses a second; slower ones are not listed

# --- S / SH -------------------------------------------------------------
SIBILANT_MIN_S = 0.05          # [guess]
SIBILANT_LOW_HZ = 500.0        # [guess] removes voicing and rumble
SIBILANT_MIN_BANDWIDTH_HZ = 10000.0  # [guess] below this S is cut off by the recording
SIBILANT_MIN_COUNT = 5         # [guess] tokens needed of each sound

# --- enunciation --------------------------------------------------------
VOWEL_MIN_S = 0.06             # [guess]
UNCLEAR_BELOW_USUAL = 0.6      # [guess] a word is flagged when its sounds fit this much worse than the
                               #         speaker's usual word. Chosen so that a flag is rare: 0 to 2 a speech
FORMANT_CEILINGS_HZ = (4500, 4750, 5000, 5250, 5500, 5750, 6000)
                               # [published idea] Escudero et al. 2009: keep the ceiling that
                               # makes repeats of the same vowel agree best. Range is a [guess].

# --- accent and lisp ----------------------------------------------------
SWAP_MARGIN = 100              # [calibrated] how much better the swapped sound must fit. Set on
                               # 5 US/Canadian speakers of CMU ARCTIC, not on debate speeches
LISP_SOME = 0.08               # [guess] share of S/Z words that sound like TH or SH
LISP_STRONG = 0.20             # [guess]
LISP_GAP_NARROW_KHZ = 2.0      # [calibrated] flagged S words count fully when S and SH are this close
LISP_GAP_CLEAR_KHZ = 2.5       # [calibrated] ... and not at all from here up (2025 Senate finalists)
ACCENT_MARGIN = 400            # [guess] the same for accent, set higher so that only clear cases are flagged
ACCENT_SOME = 0.03             # [guess] share of checked words; US speakers show about 0-1%
ACCENT_STRONG = 0.08           # [guess]
