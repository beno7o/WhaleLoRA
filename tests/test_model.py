import numpy as np
import torch
from transformers import ASTConfig, ASTForAudioClassification

from src import config
from src.model import add_lora, count_parameters, feature_extractor, patch_grid, shorten_input
from tests.conftest import tiny_ast


def test_feature_shape():
    x = np.random.default_rng(0).normal(0, 0.1, 3 * config.SAMPLE_RATE).astype(np.float32)
    f = feature_extractor()(x, sampling_rate=config.SAMPLE_RATE, return_tensors="np")["input_values"]
    assert f.shape == (1, config.MAX_FRAMES, 128)


def test_shorten_keeps_the_first_time_columns():
    cfg = ASTConfig(hidden_size=32, num_hidden_layers=1, num_attention_heads=2, intermediate_size=64,
                    max_length=1024, num_mel_bins=128)
    model = ASTForAudioClassification(cfg)
    before = model.audio_spectrogram_transformer.embeddings.position_embeddings.data.clone()
    f, t_old = patch_grid(cfg, 1024)
    shorten_input(model, 512)
    after = model.audio_spectrogram_transformer.embeddings.position_embeddings.data
    _, t_new = patch_grid(model.config, 512)
    assert (f, t_old, t_new) == (12, 101, 50)
    assert after.shape[1] == 2 + f * t_new
    assert torch.equal(after[:, :2], before[:, :2])
    # patch (freq 3, time 7) keeps its embedding
    assert torch.equal(after[0, 2 + 3 * t_new + 7], before[0, 2 + 3 * t_old + 7])


def test_forward_with_512_frames():
    model = tiny_ast().eval()
    with torch.no_grad():
        logits = model(input_values=torch.randn(2, config.MAX_FRAMES, 128)).logits
    assert logits.shape == (2, 3)


def test_lora_trains_few_parameters():
    full_trainable, total = count_parameters(tiny_ast())
    lora = add_lora(tiny_ast(), rank=4, alpha=8)
    trainable, _ = count_parameters(lora)
    assert 0 < trainable < full_trainable
    names = [n for n, p in lora.named_parameters() if p.requires_grad]
    assert any("lora_A" in n for n in names) and any("classifier" in n for n in names)
    assert not any("attention.q_proj.base_layer" in n for n in names)
