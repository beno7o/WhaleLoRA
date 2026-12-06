"""Fine-tune AST on one Watkins split, with LoRA (default) or every weight (--method full).

The checkpoint, early stopping and LR choice use validation macro-F1, never the test set
(on unseen recordings validation loss rises from the first epoch while F1 still improves,
so selecting on loss would keep an under-trained model).

Usage:
    python -m src.train --split grouped --method lora --seed 42
    python -m src.train --split grouped --method full --seed 42 --lr 3e-5
Writes models/<run>/ (weights, labels.json, history.csv) and logs the run to MLflow.
"""
import argparse
import json
import math
import random
import time

import numpy as np
import pandas as pd
import torch
from sklearn.metrics import f1_score
from sklearn.utils.class_weight import compute_class_weight
from torch import nn
from torch.utils.data import DataLoader
from transformers import get_cosine_schedule_with_warmup

from src import config
from src.data import ClipDataset, FeatureCache, split_classes
from src.model import add_lora, build_ast, count_parameters
from src.tracking import Tracker


def set_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


@torch.no_grad()
def predict(model, loader, device) -> tuple[np.ndarray, np.ndarray, float]:
    model.eval()
    probs, labels, losses = [], [], []
    for x, y in loader:
        x, y = x.to(device, non_blocking=True), y.to(device)
        with torch.autocast(device_type="cuda", dtype=torch.bfloat16, enabled=device == "cuda"):
            logits = model(input_values=x).logits.float()
        losses.append(nn.functional.cross_entropy(logits, y, reduction="sum").item())
        probs.append(logits.softmax(-1).cpu().numpy())
        labels.append(y.cpu().numpy())
    y_true = np.concatenate(labels)
    return np.concatenate(probs), y_true, sum(losses) / len(y_true)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--split", default="grouped", choices=config.SPLITS)
    ap.add_argument("--method", default="lora", choices=["lora", "full"])
    ap.add_argument("--seed", type=int, default=config.SEED)
    ap.add_argument("--epochs", type=int, default=10)
    ap.add_argument("--patience", type=int, default=3)
    ap.add_argument("--batch-size", type=int, default=16)
    ap.add_argument("--lr", type=float, default=None, help="default 1e-3 (lora) / 3e-5 (full)")
    ap.add_argument("--weight-decay", type=float, default=0.01)
    ap.add_argument("--rank", type=int, default=8)
    ap.add_argument("--alpha", type=int, default=16)
    ap.add_argument("--run", default=None, help="run name (default <method>_<split>_s<seed>)")
    a = ap.parse_args()
    lr = a.lr or (1e-3 if a.method == "lora" else 3e-5)
    run = a.run or f"{a.method}_{a.split}_s{a.seed}"
    out_dir = config.MODELS_DIR / run
    out_dir.mkdir(parents=True, exist_ok=True)

    set_seed(a.seed)
    device = config.resolve_device()
    classes = split_classes(a.split)
    cache = FeatureCache()
    train_ds = ClipDataset(a.split, "train", classes, cache)
    val_ds = ClipDataset(a.split, "val", classes, cache)
    g = torch.Generator().manual_seed(a.seed)
    train_dl = DataLoader(train_ds, batch_size=a.batch_size, shuffle=True, generator=g, pin_memory=True)
    val_dl = DataLoader(val_ds, batch_size=64, pin_memory=True)

    model = build_ast(classes)
    if a.method == "lora":
        model = add_lora(model, a.rank, a.alpha)
    model.to(device)
    trainable, total = count_parameters(model)
    print(f"{run}: {len(classes)} classes, train {len(train_ds)}, val {len(val_ds)}, "
          f"trainable {trainable:,} of {total:,} parameters ({100 * trainable / total:.2f} %)")

    weights = compute_class_weight("balanced", classes=np.arange(len(classes)), y=train_ds.labels.numpy())
    loss_fn = nn.CrossEntropyLoss(weight=torch.tensor(weights, dtype=torch.float32, device=device))
    opt = torch.optim.AdamW([p for p in model.parameters() if p.requires_grad], lr=lr, weight_decay=a.weight_decay)
    steps = a.epochs * math.ceil(len(train_ds) / a.batch_size)
    sched = get_cosine_schedule_with_warmup(opt, num_warmup_steps=int(0.1 * steps), num_training_steps=steps)

    params = dict(split=a.split, method=a.method, seed=a.seed, epochs=a.epochs, patience=a.patience,
                  batch_size=a.batch_size, lr=lr, weight_decay=a.weight_decay, base_model=config.BASE_MODEL,
                  max_frames=config.MAX_FRAMES, n_classes=len(classes), trainable_params=trainable,
                  total_params=total)
    if a.method == "lora":
        params.update(rank=a.rank, alpha=a.alpha, lora_targets="q_proj,v_proj")
    tracker = Tracker(run, params)

    history, best_f1, best_epoch, bad = [], -1.0, 0, 0
    if device == "cuda":
        torch.cuda.reset_peak_memory_stats()
    t0 = time.time()
    for epoch in range(1, a.epochs + 1):
        model.train()
        te, total_loss, n = time.time(), 0.0, 0
        for x, y in train_dl:
            x, y = x.to(device, non_blocking=True), y.to(device)
            with torch.autocast(device_type="cuda", dtype=torch.bfloat16, enabled=device == "cuda"):
                logits = model(input_values=x).logits.float()
            loss = loss_fn(logits, y)
            opt.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step()
            sched.step()
            total_loss += loss.item() * len(y)
            n += len(y)
        probs, y_val, val_loss = predict(model, val_dl, device)
        y_pred = probs.argmax(1)
        row = dict(epoch=epoch, train_loss=total_loss / n, val_loss=val_loss,
                   val_acc=float((y_pred == y_val).mean()),
                   val_f1_macro=float(f1_score(y_val, y_pred, average="macro", zero_division=0)),
                   epoch_seconds=time.time() - te)
        history.append(row)
        tracker.log_metrics({k: v for k, v in row.items() if k != "epoch"}, step=epoch)
        print(f"epoch {epoch:2d}  train_loss {row['train_loss']:.3f}  val_loss {val_loss:.3f}  "
              f"val_acc {row['val_acc']:.3f}  val_f1 {row['val_f1_macro']:.3f}  ({row['epoch_seconds']:.0f} s)",
              flush=True)
        if row["val_f1_macro"] > best_f1:
            best_f1, best_epoch, bad = row["val_f1_macro"], epoch, 0
            model.save_pretrained(out_dir)
        else:
            bad += 1
            if bad >= a.patience:
                print(f"early stop: no val macro-F1 gain for {a.patience} epochs")
                break

    summary = dict(best_epoch=best_epoch, best_val_f1_macro=best_f1, train_minutes=(time.time() - t0) / 60,
                   peak_gpu_mb=torch.cuda.max_memory_allocated() / 2**20 if device == "cuda" else None)
    pd.DataFrame(history).to_csv(out_dir / "history.csv", index=False)
    meta = dict(kind=a.method, classes=classes, **params, **summary)
    (out_dir / "labels.json").write_text(json.dumps(meta, indent=2))
    tracker.log_metrics({k: v for k, v in summary.items() if v is not None})
    tracker.log_artifacts([out_dir / "history.csv", out_dir / "labels.json"])
    tracker.end()
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
