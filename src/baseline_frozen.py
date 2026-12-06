"""Baseline: frozen pre-trained AST embeddings + logistic regression.

Same backbone and input as the LoRA model, but no AST weight is trained: this shows what the
adaptation adds. Protocol (same as the Perch 2.0 linear probe in the önlab project): standardise
with training statistics, balanced class weights, C chosen on validation macro-F1.

Usage:
    python -m src.baseline_frozen --split grouped
Writes models/frozen_<split>/ (probe.joblib, labels.json) and logs the run to MLflow.
"""
import argparse
import json
import time

import joblib
import numpy as np
import torch
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import f1_score
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from torch.utils.data import DataLoader

from src import config
from src.data import ClipDataset, FeatureCache, split_classes
from src.model import build_ast, embed
from src.tracking import Tracker

C_GRID = [0.001, 0.003, 0.01, 0.03, 0.1, 0.3, 1.0, 3.0, 10.0]


def embed_all(backbone, ds, device) -> np.ndarray:
    out = []
    for x, _ in DataLoader(ds, batch_size=64):
        with torch.autocast(device_type="cuda", dtype=torch.bfloat16, enabled=device == "cuda"):
            out.append(embed(backbone, x.to(device)).float().cpu().numpy())
    return np.concatenate(out)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--split", default="grouped", choices=config.SPLITS)
    a = ap.parse_args()
    run = f"frozen_{a.split}"
    out_dir = config.MODELS_DIR / run
    out_dir.mkdir(parents=True, exist_ok=True)
    device = config.resolve_device()
    classes = split_classes(a.split)
    cache = FeatureCache()
    backbone = build_ast(classes).to(device).eval()

    t0 = time.time()
    tr = ClipDataset(a.split, "train", classes, cache)
    va = ClipDataset(a.split, "val", classes, cache)
    x_tr, x_va = embed_all(backbone, tr, device), embed_all(backbone, va, device)
    y_tr, y_va = tr.labels.numpy(), va.labels.numpy()
    print(f"embedded train {x_tr.shape} val {x_va.shape} in {time.time() - t0:.0f} s")

    tracker = Tracker(run, dict(split=a.split, method="frozen", base_model=config.BASE_MODEL,
                                max_frames=config.MAX_FRAMES, n_classes=len(classes), trainable_params=0))
    best = (-1.0, None, None)
    for c in C_GRID:
        clf = make_pipeline(StandardScaler(), LogisticRegression(C=c, class_weight="balanced", max_iter=3000))
        clf.fit(x_tr, y_tr)
        f1 = f1_score(y_va, clf.predict(x_va), average="macro", zero_division=0)
        print(f"C={c:<6} val macro-F1 {f1:.3f}")
        tracker.log_metrics({"val_f1_macro_C": f1}, step=C_GRID.index(c))
        if f1 > best[0]:
            best = (f1, c, clf)
    f1, c, clf = best
    joblib.dump(clf, out_dir / "probe.joblib")
    meta = dict(kind="frozen", classes=classes, split=a.split, base_model=config.BASE_MODEL,
                max_frames=config.MAX_FRAMES, best_C=c, best_val_f1_macro=f1, trainable_params=0,
                probe_params=int(clf[-1].coef_.size + clf[-1].intercept_.size),
                train_minutes=(time.time() - t0) / 60)
    (out_dir / "labels.json").write_text(json.dumps(meta, indent=2))
    tracker.log_metrics({"best_val_f1_macro": f1, "best_C": c, "train_minutes": meta["train_minutes"]})
    tracker.log_artifacts([out_dir / "labels.json"])
    tracker.end()
    print(json.dumps(meta | {"classes": f"{len(classes)} classes"}, indent=2))


if __name__ == "__main__":
    main()
