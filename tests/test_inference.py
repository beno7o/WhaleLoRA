import numpy as np
import pytest
import soundfile as sf

from src import config
from src.audio import AudioError
from src.inference import Classifier, ModelNotFoundError
from src.predict import main as predict_main
from tests.conftest import CLASSES, tiny_ast


def test_predict_file(tiny_model_dir, tone_wav):
    clf = Classifier(tiny_model_dir, device="cpu", model=tiny_ast())
    p = clf.predict_file(tone_wav)
    assert np.isclose(p.probs.sum(), 1.0, atol=1e-4)
    top = p.top(3)
    assert [c for c, _ in top] != [] and set(c for c, _ in top) <= set(CLASSES)
    assert top[0][1] >= top[1][1] >= top[2][1]
    assert len(p.window_starts) == 1


def test_long_file_is_windowed(tiny_model_dir, tmp_path):
    path = tmp_path / "long.wav"
    sf.write(path, np.random.default_rng(1).normal(0, 0.1, 12 * config.SAMPLE_RATE), config.SAMPLE_RATE)
    p = Classifier(tiny_model_dir, device="cpu", model=tiny_ast()).predict_file(path)
    assert p.window_probs.shape == (3, len(CLASSES))


def test_untrained_model_is_flagged_low_confidence(tiny_model_dir, tone_wav):
    # a random 3-class model is close to uniform (~0.33), below the 0.5 default threshold
    p = Classifier(tiny_model_dir, device="cpu", model=tiny_ast()).predict_file(tone_wav)
    assert p.low_confidence


def test_bad_file_raises(tiny_model_dir, tmp_path):
    bad = tmp_path / "bad.wav"
    bad.write_bytes(b"")
    with pytest.raises(AudioError):
        Classifier(tiny_model_dir, device="cpu", model=tiny_ast()).predict_file(bad)


def test_missing_model(tmp_path):
    with pytest.raises(ModelNotFoundError):
        Classifier(tmp_path / "no_model")


def test_cli_reports_missing_model(tmp_path, tone_wav, capsys):
    assert predict_main([str(tone_wav), "--model", str(tmp_path / "no_model")]) == 2
    assert "No trained model" in capsys.readouterr().err
