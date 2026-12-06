"""Audio loading, checks and windowing, shared by training, evaluation and the app."""
from fractions import Fraction
from pathlib import Path

import numpy as np
import soundfile as sf
from scipy.signal import resample_poly

from src import config


class AudioError(ValueError):
    """Input audio that cannot be classified; the message is shown to the user."""


def resample(x: np.ndarray, sr: int, target_sr: int = config.SAMPLE_RATE) -> np.ndarray:
    """Polyphase resampling (with anti-aliasing filter) to target_sr."""
    if sr == target_sr:
        return x.astype(np.float32)
    frac = Fraction(target_sr, sr).limit_denominator(1000)
    return resample_poly(x, frac.numerator, frac.denominator).astype(np.float32)


def load_audio(source, max_seconds: float | None = None) -> np.ndarray:
    """Read a WAV/FLAC/OGG file (path or file-like object) and return mono float32 audio at 16 kHz.

    max_seconds: read only the start of the file (training uses the first 5.12 s of each clip).
    Raises AudioError for empty, unreadable, too short or silent input.
    """
    if isinstance(source, (str, Path)) and not Path(source).exists():
        raise AudioError(f"File not found: {source}")
    try:
        with sf.SoundFile(source) as f:
            sr = f.samplerate
            frames = f.frames
            n = frames if max_seconds is None else min(frames, int(max_seconds * sr) + 1)
            x = f.read(n, dtype="float32", always_2d=True)
    except AudioError:
        raise
    except Exception as e:  # soundfile raises several types for broken / non-audio files
        raise AudioError(f"Could not read the file as audio ({type(e).__name__}). "
                         "Use WAV, FLAC or OGG.") from e
    if x.size == 0 or sr <= 0:
        raise AudioError("The file contains no audio.")
    x = x.mean(axis=1)  # mono
    duration = len(x) / sr
    if duration < config.MIN_SECONDS:
        raise AudioError(f"The audio is too short ({duration:.2f} s); at least {config.MIN_SECONDS} s is needed.")
    if not np.isfinite(x).all():
        raise AudioError("The audio contains invalid values (NaN or infinity).")
    if np.max(np.abs(x)) < 1e-6:
        raise AudioError("The audio is silent (all samples are zero).")
    return resample(x, sr)


def windows(x: np.ndarray, seconds: float = config.WINDOW_SECONDS, sr: int = config.SAMPLE_RATE,
            hop_seconds: float | None = None) -> list[tuple[float, np.ndarray]]:
    """Cut audio into windows of `seconds` (start time, samples). The last partial window is kept
    if it is at least MIN_SECONDS long; a clip shorter than one window gives one (short) window."""
    size = int(seconds * sr)
    hop = int((hop_seconds or seconds) * sr)
    if len(x) <= size:
        return [(0.0, x)]
    out = []
    for start in range(0, len(x), hop):
        chunk = x[start:start + size]
        if len(chunk) < config.MIN_SECONDS * sr:
            break
        out.append((start / sr, chunk))
        if start + size >= len(x):
            break
    return out
