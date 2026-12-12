"""Write the small files in samples/ for a quick try of the app and the command line.

They are synthetic: WHOI's terms do not allow reposting Watkins audio (DATA.md). One file is a sound that
goes through the whole pipeline (resampling, three 5.12 s windows); the others are broken inputs that must
give an error message instead of a guess.

Usage:
    python scripts/make_samples.py
"""
from pathlib import Path

import numpy as np
import soundfile as sf

OUT = Path(__file__).resolve().parent.parent / "samples"


def upsweeps(seconds: float = 12.0, sr: int = 22050, seed: int = 0) -> np.ndarray:
    """Tonal upsweeps (150 -> 600 Hz in 1 s, with two harmonics) every 3 s, in background noise."""
    rng = np.random.default_rng(seed)
    t = np.arange(int(seconds * sr)) / sr
    x = 0.02 * rng.standard_normal(len(t))
    for start in np.arange(0.5, seconds - 1, 3.0):
        m = (t >= start) & (t < start + 1.0)
        tau = t[m] - start
        phase = 2 * np.pi * (150 * tau + 225 * tau ** 2)  # frequency 150 + 450 * tau Hz
        env = np.sin(np.pi * tau) ** 2
        x[m] += env * (0.5 * np.sin(phase) + 0.2 * np.sin(2 * phase) + 0.1 * np.sin(3 * phase))
    return (x / np.abs(x).max() * 0.8).astype(np.float32)


def main():
    OUT.mkdir(exist_ok=True)
    sf.write(OUT / "synthetic_upsweeps.wav", upsweeps(), 22050, subtype="PCM_16")
    sf.write(OUT / "silence.wav", np.zeros(2 * 16000, dtype=np.float32), 16000, subtype="PCM_16")
    tone = 0.5 * np.sin(2 * np.pi * 440 * np.arange(1600) / 16000)
    sf.write(OUT / "too_short.wav", tone.astype(np.float32), 16000, subtype="PCM_16")  # 0.1 s
    (OUT / "empty.wav").write_bytes(b"")
    (OUT / "not_audio.wav").write_text("This is a text file with a .wav name, not audio.\n")
    print(f"written to {OUT}")


if __name__ == "__main__":
    main()
