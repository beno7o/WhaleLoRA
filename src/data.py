"""Split CSVs, the feature cache and the PyTorch dataset.

Every clip is turned once into an AST input: the first 5.12 s at 16 kHz as a 512 x 128 log-mel
filterbank, normalised like AST's pre-training. The features of all clips are stored in one float16
array (cache/features/features.npy, about 1.9 GB) plus an index CSV, so training epochs only read
memory instead of decoding and resampling audio every time.

Usage:
    python -m src.data --build-cache          # all clips in data/splits/*/
"""
import argparse
from concurrent.futures import ThreadPoolExecutor

import numpy as np
import pandas as pd
import torch
from torch.utils.data import Dataset
from tqdm import tqdm

from src import config
from src.audio import AudioError, load_audio
from src.model import feature_extractor

PARTS = ("train", "val", "test")


def read_split(split: str, part: str) -> pd.DataFrame:
    path = config.SPLITS_DIR / split / f"{part}.csv"
    if not path.exists():
        raise FileNotFoundError(f"{path} not found. The split CSVs are part of the repository (data/splits/).")
    return pd.read_csv(path)


def split_classes(split: str) -> list[str]:
    """Class list of a split = species in its training set, sorted (fixes the label indices)."""
    return sorted(read_split(split, "train").category.unique())


def all_clips() -> pd.DataFrame:
    """Every clip used by any split, once."""
    frames = [read_split(s, p)[["filename", "category", "path"]]
              for s in config.SPLITS if (config.SPLITS_DIR / s).exists() for p in PARTS]
    return pd.concat(frames).drop_duplicates("filename").sort_values("filename").reset_index(drop=True)


def _features_of(path) -> np.ndarray:
    x = load_audio(config.RAW_DIR / path, max_seconds=config.WINDOW_SECONDS)
    return feature_extractor()(x, sampling_rate=config.SAMPLE_RATE, return_tensors="np")["input_values"][0]


def build_cache(workers: int = 6) -> None:
    clips = all_clips()
    config.FEATURE_CACHE.mkdir(parents=True, exist_ok=True)
    out = np.lib.format.open_memmap(config.FEATURE_CACHE / "features.npy", mode="w+", dtype=np.float16,
                                    shape=(len(clips), config.MAX_FRAMES, 128))
    failed = []

    def work(i_path):
        i, path = i_path
        try:
            out[i] = _features_of(path).astype(np.float16)
            return None
        except AudioError as e:
            return (path, str(e))

    with ThreadPoolExecutor(max_workers=workers) as ex:
        for r in tqdm(ex.map(work, enumerate(clips.path)), total=len(clips), desc="features", mininterval=20):
            if r:
                failed.append(r)
    out.flush()
    clips["row"] = np.arange(len(clips))
    clips["ok"] = ~clips.path.isin([p for p, _ in failed])  # e.g. first 5.12 s all zeros: left out of training
    clips.to_csv(config.FEATURE_CACHE / "index.csv", index=False)
    print(f"cached {len(clips) - len(failed)} clips in {config.FEATURE_CACHE}; failed: {len(failed)}")
    for p, msg in failed[:20]:
        print("  ", p, msg)


class FeatureCache:
    """Read-only view of the cached features, looked up by filename."""

    def __init__(self):
        idx_path = config.FEATURE_CACHE / "index.csv"
        if not idx_path.exists():
            raise FileNotFoundError(f"No feature cache in {config.FEATURE_CACHE}. Run: python -m src.data --build-cache")
        idx = pd.read_csv(idx_path).set_index("filename")
        self.index = idx["row"]
        self.unusable = set(idx.index[~idx["ok"]]) if "ok" in idx else set()
        self.features = np.load(config.FEATURE_CACHE / "features.npy", mmap_mode="r")

    def get(self, filenames) -> np.ndarray:
        rows = self.index.loc[list(filenames)].to_numpy()
        order = np.argsort(rows)  # sorted reads are faster on a memmap
        out = np.empty((len(rows), config.MAX_FRAMES, 128), dtype=np.float16)
        out[order] = self.features[rows[order]]
        return out


class ClipDataset(Dataset):
    """Features + label index of one split part, held in RAM as float16."""

    def __init__(self, split: str, part: str, classes: list[str], cache: FeatureCache):
        df = read_split(split, part)
        bad = df.filename.isin(cache.unusable)
        if bad.any():
            if part == "test":
                raise ValueError(f"test clips without features: {list(df.filename[bad])}")
            print(f"{split}/{part}: leaving out {int(bad.sum())} clip(s) whose first 5.12 s are silent: "
                  f"{list(df.filename[bad])}")
            df = df[~bad]
        self.df = df.reset_index(drop=True)
        self.filenames = list(df.filename)
        self.labels = torch.tensor([classes.index(c) for c in df.category])
        self.x = torch.from_numpy(cache.get(df.filename))

    def __len__(self):
        return len(self.labels)

    def __getitem__(self, i):
        return self.x[i].float(), self.labels[i]


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--build-cache", action="store_true")
    ap.add_argument("--workers", type=int, default=6)
    a = ap.parse_args()
    if a.build_cache:
        build_cache(a.workers)
    else:
        ap.print_help()
