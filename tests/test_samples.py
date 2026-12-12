"""The files in samples/ (made by scripts/make_samples.py) behave as samples/README.md says."""
from pathlib import Path

import pytest

from src import config
from src.audio import AudioError, load_audio, windows

SAMPLES = Path(__file__).resolve().parent.parent / "samples"


def test_sound_sample_gives_three_windows():
    x = load_audio(SAMPLES / "synthetic_upsweeps.wav")
    assert abs(len(x) / config.SAMPLE_RATE - 12.0) < 0.01
    assert len(windows(x)) == 3


@pytest.mark.parametrize("name, message", [
    ("silence.wav", "silent"),
    ("too_short.wav", "too short"),
    ("empty.wav", "Could not read"),
    ("not_audio.wav", "Could not read"),
])
def test_broken_samples_are_rejected(name, message):
    with pytest.raises(AudioError, match=message):
        load_audio(SAMPLES / name)
