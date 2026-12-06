"""Command-line entry point: classify one or more audio files.

Usage:
    python -m src.predict recording.wav [more.wav ...] [--model models/lora_grouped_s42] [--top 3]
"""
import argparse
import sys

from src import config
from src.audio import AudioError
from src.inference import Classifier, ModelNotFoundError


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description="Marine mammal species from a recording (AST + LoRA).")
    ap.add_argument("files", nargs="+")
    ap.add_argument("--model", default=str(config.APP_MODEL_DIR))
    ap.add_argument("--top", type=int, default=3)
    a = ap.parse_args(argv)
    try:
        clf = Classifier(a.model)
    except ModelNotFoundError as e:
        print(f"error: {e}", file=sys.stderr)
        return 2
    status = 0
    for f in a.files:
        try:
            p = clf.predict_file(f)
        except AudioError as e:
            print(f"{f}: error: {e}", file=sys.stderr)
            status = 1
            continue
        flag = "  (low confidence: maybe noise or a species the model does not know)" if p.low_confidence else ""
        print(f"{f}  [{p.duration:.1f} s, {len(p.window_starts)} window(s)]{flag}")
        for name, prob in p.top(a.top):
            print(f"  {prob:6.1%}  {name}")
    return status


if __name__ == "__main__":
    sys.exit(main())
