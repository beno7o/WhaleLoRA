"""Compare the evaluated models, with confidence intervals, failure cases and the 16 kHz check.

Run after src.evaluate. Reads results/<run>/predictions.csv and the önlab reference predictions in
data/reference_onlab/ (same split CSVs, same test clips), writes results/*.csv and results/figures/.

Usage:
    python -m src.analysis --split grouped
"""
import argparse
import json

import matplotlib
import numpy as np
import pandas as pd
import soundfile as sf
from sklearn.metrics import f1_score

from src import config
from src.data import read_split

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

REF_DIR = config.PROJECT_ROOT / "data" / "reference_onlab"
FIG_DIR = config.RESULTS_DIR / "figures"
REFERENCE = {  # önlab models trained on the same split CSVs (see README of the önlab project)
    "grouped": {"EfficientNet-B0 (önlab)": ["EfficientNet_05_s42", "EfficientNet_05_s43", "EfficientNet_05_s44"],
                "Perch 2.0 + LR (önlab)": ["Perch2_LR_first_grouped"]},
    "main": {"EfficientNet-B0 (önlab)": ["EfficientNet_01"], "Perch 2.0 + LR (önlab)": ["Perch2_LR_first_main"]},
    "session": {"EfficientNet-B0 (önlab)": ["EfficientNet_05_session_s42", "EfficientNet_05_session_s43",
                                            "EfficientNet_05_session_s44"],
                "Perch 2.0 + LR (önlab)": ["Perch2_LR_first_session"]},
}
NAMES = {"frozen": "AST frozen + LR", "lora": "AST + LoRA", "full": "AST full fine-tune"}
COLORS = {"AST frozen + LR": "#4C72B0", "AST full fine-tune": "#55A868", "AST + LoRA": "#C44E52",
          "EfficientNet-B0 (önlab)": "#8C8C8C", "Perch 2.0 + LR (önlab)": "#CCB974"}
SPLIT_TITLES = {"grouped": "grouped split: test recordings never heard in training",
                "main": "main split: random clips, test recordings also in training",
                "session": "session split: test sessions never heard in training"}
N_BOOT = 1000


def load_runs(split: str) -> dict[str, list[pd.DataFrame]]:
    """model name -> list of prediction tables (one per seed), all aligned to the test CSV order."""
    test = read_split(split, "test")[["filename"]]
    models: dict[str, list[pd.DataFrame]] = {}
    for f in sorted(config.RESULTS_DIR.glob("*/metrics.json")):
        m = json.loads(f.read_text())
        if m["split"] != split:
            continue
        p = pd.read_csv(f.parent / "predictions.csv")
        models.setdefault(NAMES[m["kind"]], []).append(test.merge(p, on="filename", how="left"))
    for name, files in REFERENCE[split].items():
        tables = [test.merge(pd.read_csv(REF_DIR / f"preds_{f}.csv"), on="filename", how="left")
                  for f in files if (REF_DIR / f"preds_{f}.csv").exists()]
        if tables:
            models[name] = tables
    return models


def macro_f1(y_true, y_pred) -> float:
    return f1_score(y_true, y_pred, labels=np.unique(y_true), average="macro", zero_division=0)


def bootstrap(split: str, models: dict, seed: int = 0) -> tuple[pd.DataFrame, pd.DataFrame]:
    """95 % intervals from resampling whole test groups (recordings / sessions), first seed of each model;
    paired differences against AST + LoRA on the same resamples."""
    test = read_split(split, "test")
    group = test["session"] if "session" in test else test["recording"]
    groups = group.unique()
    idx_of = {g: np.flatnonzero(group.to_numpy() == g) for g in groups}
    y = test.category.to_numpy()
    rng = np.random.default_rng(seed)
    samples = [np.concatenate([idx_of[g] for g in rng.choice(groups, len(groups))]) for _ in range(N_BOOT)]
    scores = {}
    for name, tables in models.items():
        pred = tables[0].y_pred.to_numpy()
        scores[name] = np.array([macro_f1(y[s], pred[s]) for s in samples])
    rows, paired = [], []
    for name, tables in models.items():
        f1s = [macro_f1(y, t.y_pred.to_numpy()) for t in tables]
        accs = [float((t.y_pred.to_numpy() == y).mean()) for t in tables]
        lo, hi = np.percentile(scores[name], [2.5, 97.5])
        rows.append({"model": name, "seeds": len(tables), "accuracy": np.mean(accs), "accuracy_std": np.std(accs),
                     "f1_macro": np.mean(f1s), "f1_macro_std": np.std(f1s), "f1_ci_low": lo, "f1_ci_high": hi})
        if name != NAMES["lora"] and NAMES["lora"] in scores:
            d = scores[NAMES["lora"]] - scores[name]
            paired.append({"comparison": f"AST + LoRA - {name}",
                           "f1_diff": macro_f1(y, models[NAMES["lora"]][0].y_pred) - macro_f1(y, tables[0].y_pred),
                           "ci_low": np.percentile(d, 2.5), "ci_high": np.percentile(d, 97.5)})
    return pd.DataFrame(rows), pd.DataFrame(paired)


def per_class(split: str, models: dict) -> pd.DataFrame:
    y = read_split(split, "test").category.to_numpy()
    classes = sorted(np.unique(y))
    out = {}
    for name, tables in models.items():
        out[name] = np.mean([f1_score(y, t.y_pred.to_numpy(), labels=classes, average=None, zero_division=0)
                             for t in tables], axis=0)
    df = pd.DataFrame(out, index=classes)
    df.insert(0, "test_clips", pd.Series(y).value_counts().reindex(classes).to_numpy())
    return df


def failure_cases(split: str, models: dict, k: int = 12) -> tuple[pd.DataFrame, pd.DataFrame]:
    p = models[NAMES["lora"]][0].copy()
    test = read_split(split, "test")
    p["recording"] = test.recording.to_numpy()
    p["sample_rate"] = test.sample_rate.to_numpy()
    p["duration_sec"] = test.duration_sec.to_numpy()
    wrong = p[~p.correct.astype(bool)]
    pairs = (wrong.groupby(["y_true", "y_pred"]).agg(clips=("filename", "size"), recordings=("recording", "nunique"),
                                                      mean_conf=("prob_max", "mean"))
             .sort_values("clips", ascending=False).reset_index())
    pairs["share_of_true_class"] = pairs.clips / pairs.y_true.map(p.y_true.value_counts())
    confident = wrong.sort_values("prob_max", ascending=False).head(k)
    return pairs, confident


def hf_share(split: str) -> pd.DataFrame:
    """Share of each test clip's power above 8 kHz (first 5.12 s, original sample rate).
    AST hears 16 kHz audio, so this part is lost for it; EfficientNet (44 kHz) and Perch (32 kHz) keep more."""
    path = config.RESULTS_DIR / f"hf_share_{split}.csv"
    if path.exists():
        return pd.read_csv(path)
    rows = []
    for r in read_split(split, "test").itertuples():
        with sf.SoundFile(config.RAW_DIR / r.path) as f:
            sr = f.samplerate
            x = f.read(int(config.WINDOW_SECONDS * sr), dtype="float32", always_2d=True).mean(1)
        spec = np.abs(np.fft.rfft(x * np.hanning(len(x)))) ** 2
        freqs = np.fft.rfftfreq(len(x), 1 / sr)
        total = spec[freqs > 50].sum()
        rows.append({"filename": r.filename, "sample_rate": sr,
                     "hf_share": float(spec[freqs > 8000].sum() / total) if total > 0 else 0.0})
    df = pd.DataFrame(rows)
    df.to_csv(path, index=False)
    return df


def hf_analysis(split: str, models: dict) -> pd.DataFrame:
    hf = hf_share(split)
    bins = [-0.01, 0.05, 0.3, 1.01]
    labels = ["< 5 % above 8 kHz", "5-30 %", "> 30 %"]
    hf["bucket"] = pd.cut(hf.hf_share, bins, labels=labels)
    rows = []
    for name, tables in models.items():
        acc = np.mean([t.correct.astype(bool).to_numpy() for t in tables], axis=0)
        for b in labels:
            m = (hf.bucket == b).to_numpy()
            rows.append({"model": name, "bucket": b, "clips": int(m.sum()), "accuracy": float(acc[m].mean())})
    return pd.DataFrame(rows)


def figures(split: str, comp: pd.DataFrame, pc: pd.DataFrame, hf: pd.DataFrame) -> None:
    FIG_DIR.mkdir(parents=True, exist_ok=True)
    order = [n for n in [NAMES["frozen"], NAMES["full"], NAMES["lora"], "EfficientNet-B0 (önlab)",
                         "Perch 2.0 + LR (önlab)"] if n in set(comp.model)]
    c = comp.set_index("model").loc[order]
    fig, ax = plt.subplots(figsize=(8, 3.6))
    ax.barh(order, c.f1_macro, xerr=[c.f1_macro - c.f1_ci_low, c.f1_ci_high - c.f1_macro],
            color=[COLORS[n] for n in order], capsize=4)
    for i, (v, hi) in enumerate(zip(c.f1_macro, c.f1_ci_high)):
        ax.text(hi + 0.015, i, f"{v:.3f}", va="center", fontsize=9)
    ax.invert_yaxis()
    group = "sessions" if split == "session" else "recordings"
    ax.set(xlabel=f"test macro-F1 (95 % interval: {group} resampled)", xlim=(0, 1),
           title=f"Watkins, {SPLIT_TITLES[split]}")
    fig.tight_layout()
    fig.savefig(FIG_DIR / f"comparison_{split}.png", dpi=150)
    plt.close(fig)

    cols = [n for n in order if n in pc]
    srt = pc.sort_values(NAMES["lora"]) if NAMES["lora"] in pc else pc
    fig, ax = plt.subplots(figsize=(8, 0.28 * len(srt) + 1.2))
    for j, n in enumerate(cols):
        ax.scatter(srt[n], range(len(srt)), s=18, label=n, marker="osD^v"[j % 5], alpha=0.85, color=COLORS[n])
    ax.set_yticks(range(len(srt)), [f"{s} ({k})" for s, k in zip(srt.index, srt.test_clips)], fontsize=7)
    ax.set(xlabel="test F1 (species, number of test clips)", xlim=(-0.03, 1.03))
    ax.legend(fontsize=7, loc="lower right")
    fig.tight_layout()
    fig.savefig(FIG_DIR / f"per_class_f1_{split}.png", dpi=150)
    plt.close(fig)

    piv = hf.pivot(index="bucket", columns="model", values="accuracy").reindex(hf.bucket.unique())[order]
    ax = piv.plot.bar(figsize=(8, 3.6), rot=0, color=[COLORS[n] for n in order])
    n = hf.groupby("bucket").clips.first()
    ax.set_xticklabels([f"{b}\n({n[b]} clips)" for b in piv.index])
    ax.set(ylabel="test accuracy", xlabel="share of the clip's power above 8 kHz (lost at 16 kHz)",
           title="Does 16 kHz input hurt high-frequency calls?")
    ax.legend(fontsize=7)
    plt.tight_layout()
    plt.savefig(FIG_DIR / f"hf_{split}.png", dpi=150)
    plt.close()


def training_curves(split: str) -> None:
    runs = sorted(config.MODELS_DIR.glob(f"*_{split}_s*/history.csv"))
    if not runs:
        return
    fig, axes = plt.subplots(1, 2, figsize=(9, 3.4))
    for h in runs:
        df = pd.read_csv(h)
        axes[0].plot(df.epoch, df.val_loss, marker=".", label=h.parent.name)
        axes[1].plot(df.epoch, df.val_f1_macro, marker=".", label=h.parent.name)
    axes[0].set(xlabel="epoch", ylabel="validation loss")
    axes[1].set(xlabel="epoch", ylabel="validation macro-F1")
    axes[1].legend(fontsize=7)
    fig.tight_layout()
    FIG_DIR.mkdir(parents=True, exist_ok=True)
    fig.savefig(FIG_DIR / f"training_curves_{split}.png", dpi=150)
    plt.close(fig)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--split", default="grouped", choices=config.SPLITS)
    a = ap.parse_args()
    models = load_runs(a.split)
    comp, paired = bootstrap(a.split, models)
    pc = per_class(a.split, models)
    pairs, confident = failure_cases(a.split, models)
    hf = hf_analysis(a.split, models)
    for df, name in [(comp, "comparison"), (paired, "paired"), (pc, "per_class_f1"), (pairs, "confused_pairs"),
                     (confident, "confident_errors"), (hf, "hf_accuracy")]:
        df.to_csv(config.RESULTS_DIR / f"{name}_{a.split}.csv", index=name == "per_class_f1")
    figures(a.split, comp, pc, hf)
    training_curves(a.split)
    pd.set_option("display.width", 160)
    print(comp.round(3).to_string(index=False), "\n")
    print(paired.round(3).to_string(index=False), "\n")
    print(pairs.head(10).round(2).to_string(index=False), "\n")
    print(hf.round(3).to_string(index=False))


if __name__ == "__main__":
    main()
