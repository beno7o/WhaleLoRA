"""The Audio Spectrogram Transformer (AST) and its three variants.

- frozen: pre-trained AST as a fixed feature extractor + logistic regression (baseline)
- lora:   AST with LoRA adapters on the attention query/value projections + new head (PEFT, main model)
- full:   every AST weight fine-tuned + new head (ablation: what LoRA saves)

AST's pre-trained input is 1024 frames (10.24 s). Watkins clips are short (median 1.8 s), so the
input is shortened to 512 frames (5.12 s): the patch grid becomes 12 x 50 instead of 12 x 101, and
the first 50 time columns of the pre-trained position embeddings are kept (as the original AST code
does for shorter inputs). This halves the sequence length and the training cost.
"""
from functools import lru_cache

import torch
from torch import nn
from transformers import ASTConfig, ASTFeatureExtractor, ASTForAudioClassification

from src import config

LORA_TARGETS = ["q_proj", "v_proj"]  # attention query and value projections


@lru_cache(maxsize=1)
def feature_extractor() -> ASTFeatureExtractor:
    """AST's log-mel filterbank (128 bins, 10 ms hop) with AudioSet normalisation, 512 frames.
    Built from constants, so no download is needed."""
    return ASTFeatureExtractor(feature_size=1, sampling_rate=config.SAMPLE_RATE, num_mel_bins=128,
                               max_length=config.MAX_FRAMES, do_normalize=True,
                               mean=-4.2677393, std=4.5689974, return_attention_mask=False)


def patch_grid(cfg: ASTConfig, frames: int) -> tuple[int, int]:
    f = (cfg.num_mel_bins - cfg.patch_size) // cfg.frequency_stride + 1
    t = (frames - cfg.patch_size) // cfg.time_stride + 1
    return f, t


def shorten_input(model: ASTForAudioClassification, frames: int = config.MAX_FRAMES) -> ASTForAudioClassification:
    """Cut the position embeddings to `frames` input frames (keeps the 2 special tokens)."""
    cfg = model.config
    if cfg.max_length == frames:
        return model
    emb = model.audio_spectrogram_transformer.embeddings
    f_old, t_old = patch_grid(cfg, cfg.max_length)
    f_new, t_new = patch_grid(cfg, frames)
    if t_new > t_old:
        raise ValueError("Only shortening is supported.")
    pos = emb.position_embeddings.data  # [1, 2 + f*t, hidden], patches in frequency-major order
    special, patches = pos[:, :2], pos[:, 2:]
    patches = patches.reshape(1, f_old, t_old, -1)[:, :f_new, :t_new].reshape(1, f_new * t_new, -1)
    emb.position_embeddings = nn.Parameter(torch.cat([special, patches], dim=1).contiguous())
    cfg.max_length = frames
    return model


def build_ast(classes: list[str], base: str = config.BASE_MODEL) -> ASTForAudioClassification:
    """Pre-trained AST with a new, randomly initialised head for `classes`, input 5.12 s."""
    from transformers.utils import logging as hf_logging
    level = hf_logging.get_verbosity()
    hf_logging.set_verbosity_error()  # the head's size mismatch is intended: hide the load report about it
    try:
        model = ASTForAudioClassification.from_pretrained(
            base, num_labels=len(classes), id2label=dict(enumerate(classes)),
            label2id={c: i for i, c in enumerate(classes)}, ignore_mismatched_sizes=True)
    finally:
        hf_logging.set_verbosity(level)
    return shorten_input(model)


def add_lora(model: ASTForAudioClassification, rank: int = 8, alpha: int = 16, dropout: float = 0.1):
    from peft import LoraConfig, get_peft_model
    cfg = LoraConfig(r=rank, lora_alpha=alpha, lora_dropout=dropout, target_modules=LORA_TARGETS,
                     modules_to_save=["classifier"], bias="none")
    return get_peft_model(model, cfg)


def count_parameters(model: nn.Module) -> tuple[int, int]:
    total = sum(p.numel() for p in model.parameters())
    trainable = sum(p.numel() for p in model.parameters() if p.requires_grad)
    return trainable, total


@torch.no_grad()
def embed(backbone: ASTForAudioClassification, x: torch.Tensor) -> torch.Tensor:
    """Pooled AST embedding (mean of the two special tokens after the final layer norm), [B, 768]."""
    out = backbone.audio_spectrogram_transformer(input_values=x)
    return out.pooler_output
