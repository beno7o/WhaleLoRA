"""Does the model use the recording's frequency limit as a cue? (failure case 4 in EVALUATION.md)

The only gray whale training tape was digitised at 640 Hz and 2 kHz, so its audio stops at 320 Hz or
1 kHz. This script takes the test clips of the gray whale and four other baleen whales (whose calls are
low and survive the cut), removes everything above 1 kHz or 320 Hz (resampling to 2 kHz or 640 Hz and
back to 16 kHz), and counts how often the model then says "gray whale". Writes
results/band_limit_check.csv.

Usage (needs the Watkins audio, see DATA.md):
    python scripts/check_band_limit.py [--model models/lora_grouped_s42]
"""
import argparse
import sys
from pathlib import Path

import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from src import config  # noqa: E402
from src.audio import load_audio, resample  # noqa: E402
from src.inference import Classifier  # noqa: E402

SPECIES = ["GrayWhale", "HumpbackWhale", "Fin_FinbackWhale", "NorthernRightWhale", "BowheadWhale"]
LIMITS = {"original": None, "up to 1 kHz": 2000, "up to 320 Hz": 640}  # name -> intermediate sample rate


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default=str(config.MODELS_DIR / "lora_grouped_s42"))
    a = ap.parse_args()
    clf = Classifier(a.model)
    split = clf.meta.get("split", "grouped")
    test = pd.read_csv(config.SPLITS_DIR / split / "test.csv")
    test = test[test.category.isin(SPECIES)]
    rows = []
    for r in test.itertuples():
        x = load_audio(config.RAW_DIR / r.path, max_seconds=config.WINDOW_SECONDS)
        for name, sr in LIMITS.items():
            xb = x if sr is None else resample(resample(x, config.SAMPLE_RATE, sr), sr, config.SAMPLE_RATE)
            rows.append({"filename": r.filename, "species": r.category, "limit": name,
                         "predicted": clf.predict_audio(xb).top(1)[0][0]})
    df = pd.DataFrame(rows)
    out = (df.assign(says_gray_whale=df.predicted == "GrayWhale", correct=df.predicted == df.species)
           .groupby(["species", "limit"], sort=False)
           .agg(clips=("filename", "size"), says_gray_whale=("says_gray_whale", "mean"), correct=("correct", "mean"))
           .round(3).reset_index())
    path = config.RESULTS_DIR / "band_limit_check.csv"
    out.to_csv(path, index=False)
    print(out.to_string(index=False), f"\nwritten to {path}")
    saved = pd.read_csv(Path(config.RESULTS_DIR) / Path(a.model).name / "predictions.csv")
    orig = df[df.limit == "original"].merge(saved[["filename", "y_pred"]], on="filename")
    print(f"check: 'original' matches the saved test predictions for {(orig.predicted == orig.y_pred).mean():.1%} of clips")


if __name__ == "__main__":
    main()
