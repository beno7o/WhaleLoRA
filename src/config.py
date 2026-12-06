"""All paths and settings in one place.

Everything that differs between machines comes from environment variables (see .env.example).
A .env file in the repository root is loaded automatically if python-dotenv is installed.
"""
import os
from pathlib import Path


def env(name, default):
    """Environment variable, or the default when it is unset or empty."""
    return os.environ.get(name) or default


try:
    from dotenv import load_dotenv
    load_dotenv(Path(__file__).resolve().parent.parent / ".env")
except ImportError:  # python-dotenv is optional
    pass

PROJECT_ROOT = Path(__file__).resolve().parent.parent

# ---------- data (outside the repo) ----------
# Watkins audio: <WATKINS_ROOT>/raw/<species>/<year>/<file>.wav (see DATA.md and scripts/download_watkins.py)
WATKINS_ROOT = Path(env("WATKINS_ROOT", PROJECT_ROOT / "data" / "watkins"))
RAW_DIR = WATKINS_ROOT / "raw"
# Cached AST input features (log-mel filterbanks), about 1.9 GB for all clips
FEATURE_CACHE = Path(env("FEATURE_CACHE", PROJECT_ROOT / "cache" / "features"))

# Split CSVs are small and committed: data/splits/<split>/{train,val,test}.csv
SPLITS_DIR = PROJECT_ROOT / "data" / "splits"
SPLITS = ("grouped", "main", "session")

# ---------- outputs ----------
MODELS_DIR = Path(env("MODELS_DIR", PROJECT_ROOT / "models"))
RESULTS_DIR = PROJECT_ROOT / "results"

# ---------- model ----------
BASE_MODEL = env("BASE_MODEL", "MIT/ast-finetuned-audioset-10-10-0.4593")
SAMPLE_RATE = 16_000          # AST was pre-trained on 16 kHz audio
MAX_FRAMES = 512              # 512 frames x 10 ms = 5.12 s (AST default is 1024 = 10.24 s)
WINDOW_SECONDS = MAX_FRAMES / 100
MIN_SECONDS = 0.2             # shorter input is rejected (same rule as the dataset cleaning)

# ---------- app / inference ----------
# Model the app and CLI load: a folder written by src.train or src.baseline_frozen
APP_MODEL_DIR = Path(env("APP_MODEL_DIR", MODELS_DIR / "lora_grouped_s42"))
LOW_CONFIDENCE = float(env("LOW_CONFIDENCE", "0.5"))
MAX_UPLOAD_SECONDS = float(env("MAX_UPLOAD_SECONDS", "600"))
DEVICE = env("DEVICE", "auto")  # auto | cuda | cpu

# ---------- experiment tracking ----------
MLFLOW_TRACKING_URI = env("MLFLOW_TRACKING_URI", f"sqlite:///{(PROJECT_ROOT / 'mlflow.db').as_posix()}")
MLFLOW_EXPERIMENT = env("MLFLOW_EXPERIMENT", "whalelora")
USE_MLFLOW = env("USE_MLFLOW", "1") == "1"

SEED = 42


def resolve_device() -> str:
    import torch
    if DEVICE != "auto":
        return DEVICE
    return "cuda" if torch.cuda.is_available() else "cpu"
