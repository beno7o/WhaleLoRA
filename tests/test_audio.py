import numpy as np
import pytest
import soundfile as sf

from src import config
from src.audio import AudioError, load_audio, windows


def test_load_resamples_to_16k(tone_wav):
    x = load_audio(tone_wav)
    assert x.dtype == np.float32
    assert abs(len(x) - 2 * config.SAMPLE_RATE) <= 2


def test_load_reads_only_the_start(tone_wav):
    x = load_audio(tone_wav, max_seconds=1.0)
    assert abs(len(x) - config.SAMPLE_RATE) <= 2


def test_stereo_becomes_mono(tmp_path):
    p = tmp_path / "stereo.wav"
    sf.write(p, np.random.default_rng(0).normal(0, 0.1, (16_000, 2)), 16_000)
    assert load_audio(p).ndim == 1


@pytest.mark.parametrize("make, message", [
    (lambda p: p.write_bytes(b""), "read"),
    (lambda p: p.write_text("this is not audio"), "read"),
    (lambda p: sf.write(p, np.zeros(16_000), 16_000), "silent"),
    (lambda p: sf.write(p, 0.1 * np.ones(800), 16_000), "too short"),
])
def test_bad_input_raises_audio_error(tmp_path, make, message):
    p = tmp_path / "bad.wav"
    make(p)
    with pytest.raises(AudioError, match=message):
        load_audio(p)


def test_missing_file(tmp_path):
    with pytest.raises(AudioError, match="not found"):
        load_audio(tmp_path / "nope.wav")


def test_windows():
    sr = config.SAMPLE_RATE
    assert len(windows(np.zeros(sr))) == 1                      # shorter than one window
    w = windows(np.zeros(int(12 * sr)))                         # 12 s -> 0, 5.12, 10.24 (last 1.76 s)
    assert [round(s, 2) for s, _ in w] == [0.0, 5.12, 10.24]
    assert len(windows(np.zeros(int(10.3 * sr)))) == 2          # 0.06 s leftover is dropped
