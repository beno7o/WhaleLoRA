"""Check that shortening AST's input from 10.24 s to 5.12 s keeps its pre-trained behaviour.

Runs the original AudioSet AST twice on real Watkins test clips: with its original 1024-frame input
(the first 10.24 s of the clip) and with the 512-frame input used in this project (the first 5.12 s,
position embeddings cut by src.model.shorten_input). Compares the 527 AudioSet scores of each clip.
Writes results/short_input_check.json.

Usage (needs the Watkins audio, see DATA.md):
    python scripts/check_short_input.py [--clips 200]
"""
import argparse
import copy
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from transformers import ASTFeatureExtractor, ASTForAudioClassification

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from src import config  # noqa: E402
from src.audio import load_audio  # noqa: E402
from src.model import feature_extractor, shorten_input  # noqa: E402

ORIGINAL_FRAMES = 1024


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--clips", type=int, default=200)
    a = ap.parse_args()
    device = config.resolve_device()
    clips = pd.read_csv(config.SPLITS_DIR / "grouped" / "test.csv").sample(a.clips, random_state=0)
    original = ASTForAudioClassification.from_pretrained(config.BASE_MODEL).eval().to(device)
    short = shorten_input(copy.deepcopy(original)).eval()
    fe = feature_extractor()
    fe_original = ASTFeatureExtractor(feature_size=1, sampling_rate=config.SAMPLE_RATE, num_mel_bins=128,
                                      max_length=ORIGINAL_FRAMES, do_normalize=True, mean=fe.mean, std=fe.std,
                                      return_attention_mask=False)
    rows = []
    with torch.no_grad():
        for r in clips.itertuples():
            x = load_audio(config.RAW_DIR / r.path, max_seconds=ORIGINAL_FRAMES / 100)
            x_short = x[: int(config.WINDOW_SECONDS * config.SAMPLE_RATE)]
            f_orig = fe_original(x, sampling_rate=config.SAMPLE_RATE, return_tensors="pt")["input_values"]
            f_short = fe(x_short, sampling_rate=config.SAMPLE_RATE, return_tensors="pt")["input_values"]
            lo = original(input_values=f_orig.to(device)).logits[0].float().cpu().numpy()
            ls = short(input_values=f_short.to(device)).logits[0].float().cpu().numpy()
            rows.append({"filename": r.filename, "duration_sec": r.duration_sec,
                         "pearson": float(np.corrcoef(lo, ls)[0, 1]), "top1_same": bool(lo.argmax() == ls.argmax()),
                         "top5_overlap": len(set(np.argsort(-lo)[:5]) & set(np.argsort(-ls)[:5])) / 5})
    df = pd.DataFrame(rows)
    longer = df.duration_sec > config.WINDOW_SECONDS
    out = {"clips": len(df), "mean_pearson": df.pearson.mean(), "median_pearson": df.pearson.median(),
           "top1_agreement": df.top1_same.mean(), "mean_top5_overlap": df.top5_overlap.mean(),
           "clips_longer_than_5_12_s": int(longer.sum()),
           "mean_pearson_longer_clips": df.pearson[longer].mean() if longer.any() else None}
    out = {k: round(float(v), 4) if isinstance(v, float) else v for k, v in out.items()}
    path = config.RESULTS_DIR / "short_input_check.json"
    path.write_text(json.dumps(out, indent=2))
    print(json.dumps(out, indent=2), f"\nwritten to {path}")


if __name__ == "__main__":
    main()
