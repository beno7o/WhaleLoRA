"""Evaluate trained models once on the test set of their split, and measure latency.

Usage:
    python -m src.evaluate models/frozen_grouped models/lora_grouped_s42 [--latency 200] [--cpu-latency 50]
Writes results/<run>/{metrics.json, predictions.csv, report.csv, confusion.csv} and updates results/summary.csv.

Latency = end-to-end time per test clip as the app sees it: read file, resample to 16 kHz,
filterbank features, model. Measured on the first --latency test clips after 5 warm-up clips.
"""
import argparse
import json
import time

import numpy as np
import pandas as pd
import torch
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix, f1_score, precision_score, \
    recall_score

from src import config
from src.data import FeatureCache, read_split
from src.inference import Classifier


def latency(clf: Classifier, paths: list, n: int) -> dict:
    paths = paths[:n + 5]
    for p in paths[:5]:  # warm-up (CUDA kernels, caches)
        clf.predict_file(config.RAW_DIR / p)
    times, parts = [], []
    for p in paths[5:]:
        t0 = time.perf_counter()
        pred = clf.predict_file(config.RAW_DIR / p)
        times.append(time.perf_counter() - t0)
        parts.append(pred.seconds)
    ms = np.array(times) * 1000
    part_ms = pd.DataFrame(parts).median() * 1000
    return {"n": len(ms), "median_ms": float(np.median(ms)), "p95_ms": float(np.percentile(ms, 95)),
            **{f"median_{k}_ms": float(v) for k, v in part_ms.items()}}


def evaluate(model_dir, lat_n: int, cpu_lat_n: int) -> dict:
    clf = Classifier(model_dir)
    run, meta = clf.dir.name, clf.meta
    split = meta["split"]
    test = read_split(split, "test")
    y_true = np.array([clf.classes.index(c) for c in test.category])
    probs = clf.predict_features(FeatureCache().get(test.filename))
    y_pred = probs.argmax(1)

    out = config.RESULTS_DIR / run
    out.mkdir(parents=True, exist_ok=True)
    pd.DataFrame({"filename": test.filename, "recording": test.get("recording"), "y_true": test.category,
                  "y_pred": [clf.classes[i] for i in y_pred], "prob_max": probs.max(1),
                  "prob_true": probs[np.arange(len(y_true)), y_true], "correct": y_pred == y_true}
                 ).to_csv(out / "predictions.csv", index=False)
    np.save(out / "probs.npy", probs.astype(np.float32))
    labels = np.arange(len(clf.classes))
    pd.DataFrame(classification_report(y_true, y_pred, labels=labels, target_names=clf.classes, output_dict=True,
                                       zero_division=0)).T.to_csv(out / "report.csv")
    pd.DataFrame(confusion_matrix(y_true, y_pred, labels=labels), index=clf.classes,
                 columns=clf.classes).to_csv(out / "confusion.csv")

    m = {"run": run, "kind": meta["kind"], "split": split, "seed": meta.get("seed"), "n_test": len(y_true),
         "n_classes": len(clf.classes),
         "accuracy": accuracy_score(y_true, y_pred),
         "f1_macro": f1_score(y_true, y_pred, average="macro", zero_division=0),
         "precision_macro": precision_score(y_true, y_pred, average="macro", zero_division=0),
         "recall_macro": recall_score(y_true, y_pred, average="macro", zero_division=0),
         "best_val_f1_macro": meta.get("best_val_f1_macro"), "trainable_params": meta.get("trainable_params"),
         "train_minutes": meta.get("train_minutes"), "peak_gpu_mb": meta.get("peak_gpu_mb")}
    if lat_n:
        m["latency_" + clf.device] = latency(clf, list(test.path), lat_n)
    if cpu_lat_n and clf.device != "cpu":
        cpu = Classifier(model_dir, device="cpu")
        torch.set_num_threads(max(1, torch.get_num_threads()))
        m["latency_cpu"] = latency(cpu, list(test.path), cpu_lat_n)
    (out / "metrics.json").write_text(json.dumps(m, indent=2))
    print(json.dumps(m, indent=2))
    return m


def update_summary() -> pd.DataFrame:
    rows = []
    for f in sorted(config.RESULTS_DIR.glob("*/metrics.json")):
        m = json.loads(f.read_text())
        row = {k: v for k, v in m.items() if not isinstance(v, dict)}
        for key in ("latency_cuda", "latency_cpu"):
            if key in m:
                row[f"{key}_median_ms"] = m[key]["median_ms"]
                row[f"{key}_p95_ms"] = m[key]["p95_ms"]
        rows.append(row)
    df = pd.DataFrame(rows)
    df.to_csv(config.RESULTS_DIR / "summary.csv", index=False)
    return df


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("model_dirs", nargs="+")
    ap.add_argument("--latency", type=int, default=200, help="test clips for latency on the default device (0 = skip)")
    ap.add_argument("--cpu-latency", type=int, default=0, help="test clips for CPU latency (0 = skip)")
    a = ap.parse_args()
    for d in a.model_dirs:
        evaluate(d, a.latency, a.cpu_latency)
    print(update_summary().to_string())


if __name__ == "__main__":
    main()
