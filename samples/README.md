# Sample files

Synthetic files for a quick try of the app and the command line, made by `scripts/make_samples.py`. They are
not real animals: WHOI's terms do not allow reposting Watkins audio (see [DATA.md](../DATA.md)).

| File | What it is | What the app and `src.predict` do |
| --- | --- | --- |
| `synthetic_upsweeps.wav` | 12 s, 22.05 kHz: tonal upsweeps (150 → 600 Hz) every 3 s in noise | runs the whole pipeline (resampling, three 5.12 s windows) and shows a low-confidence warning; the species it names mean nothing |
| `silence.wav` | 2 s of zeros | error: silent |
| `too_short.wav` | a 0.1 s tone | error: too short (at least 0.2 s) |
| `empty.wav` | 0 bytes | error: cannot be read as audio |
| `not_audio.wav` | a text file with a .wav name | error: cannot be read as audio |

`tests/test_samples.py` checks these errors.
