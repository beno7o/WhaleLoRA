"""Shared fixtures. Tests use a tiny randomly initialised AST, so they need no download, data or GPU."""
import json

import numpy as np
import pytest
import soundfile as sf
import torch
from transformers import ASTConfig, ASTForAudioClassification

from src import config
from src.model import shorten_input

CLASSES = ["FinBackWhale", "KillerWhale", "SpermWhale"]


@pytest.fixture
def tone_wav(tmp_path):
    """2 s of a 1 kHz tone at 44.1 kHz, like a typical Watkins clip."""
    sr = 44_100
    t = np.arange(int(2 * sr)) / sr
    path = tmp_path / "tone.wav"
    sf.write(path, 0.3 * np.sin(2 * np.pi * 1000 * t), sr)
    return path


def tiny_ast(n_classes: int = len(CLASSES)) -> ASTForAudioClassification:
    cfg = ASTConfig(hidden_size=32, num_hidden_layers=2, num_attention_heads=2, intermediate_size=64,
                    max_length=1024, num_mel_bins=128, num_labels=n_classes)
    torch.manual_seed(0)
    return shorten_input(ASTForAudioClassification(cfg))


@pytest.fixture
def tiny_model_dir(tmp_path):
    """A model folder with labels.json, as written by src.train (weights are passed in directly)."""
    d = tmp_path / "model"
    d.mkdir()
    (d / "labels.json").write_text(json.dumps({"kind": "full", "classes": CLASSES, "split": "grouped",
                                               "base_model": config.BASE_MODEL}))
    return d
