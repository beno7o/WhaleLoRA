"""Load a trained model folder and classify audio. Used by the evaluation, the CLI and the app.

A model folder (written by src.train or src.baseline_frozen) holds labels.json, which says
which kind of model it is (frozen / lora / full) and lists the classes in label order.
"""
import json
import time
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np
import torch

from src import config
from src.audio import load_audio, windows
from src.model import build_ast, embed, feature_extractor


class ModelNotFoundError(FileNotFoundError):
    pass


@dataclass
class Prediction:
    classes: list[str]
    probs: np.ndarray                  # mean over windows, sums to 1
    window_starts: list[float]
    window_probs: np.ndarray           # [n_windows, n_classes]
    duration: float
    seconds: dict = field(default_factory=dict)  # timing of each step

    def top(self, k: int = 3) -> list[tuple[str, float]]:
        idx = np.argsort(self.probs)[::-1][:k]
        return [(self.classes[i], float(self.probs[i])) for i in idx]

    @property
    def confidence(self) -> float:
        return float(self.probs.max())

    @property
    def low_confidence(self) -> bool:
        return self.confidence < config.LOW_CONFIDENCE


class Classifier:
    def __init__(self, model_dir: Path | str, device: str | None = None, model=None):
        """model: an already built model (tests); otherwise loaded from model_dir."""
        self.dir = Path(model_dir)
        meta_path = self.dir / "labels.json"
        if not meta_path.exists():
            raise ModelNotFoundError(
                f"No trained model in {self.dir}. Train one (python -m src.train) or set APP_MODEL_DIR.")
        self.meta = json.loads(meta_path.read_text())
        self.kind = self.meta["kind"]
        self.classes = self.meta["classes"]
        self.device = device or config.resolve_device()
        self.probe = None
        if model is not None:
            self.model = model
        elif self.kind == "lora":
            from peft import PeftModel
            self.model = PeftModel.from_pretrained(build_ast(self.classes, self.meta["base_model"]), self.dir)
        elif self.kind == "full":
            from transformers import ASTForAudioClassification
            self.model = ASTForAudioClassification.from_pretrained(self.dir)
        elif self.kind == "frozen":
            import joblib
            self.model = build_ast(self.classes, self.meta["base_model"])
            self.probe = joblib.load(self.dir / "probe.joblib")
        else:
            raise ValueError(f"Unknown model kind {self.kind!r}")
        self.model.to(self.device).eval()

    @torch.no_grad()
    def predict_features(self, x: torch.Tensor | np.ndarray, batch_size: int = 64) -> np.ndarray:
        """Class probabilities for AST input features [N, 512, 128]."""
        x = torch.as_tensor(np.asarray(x, dtype=np.float32)) if isinstance(x, np.ndarray) else x.float()
        out = []
        for i in range(0, len(x), batch_size):
            xb = x[i:i + batch_size].to(self.device)
            with torch.autocast(device_type="cuda", dtype=torch.bfloat16, enabled=self.device == "cuda"):
                if self.probe is not None:
                    out.append(self.probe.predict_proba(embed(self.model, xb).float().cpu().numpy()))
                else:
                    out.append(self.model(input_values=xb).logits.float().softmax(-1).cpu().numpy())
        return np.concatenate(out)

    def predict_audio(self, x: np.ndarray, hop_seconds: float | None = None) -> Prediction:
        """Classify 16 kHz mono audio of any length: 5.12 s windows, probabilities averaged."""
        t0 = time.perf_counter()
        wins = windows(x, hop_seconds=hop_seconds)
        feats = feature_extractor()([w for _, w in wins], sampling_rate=config.SAMPLE_RATE,
                                    return_tensors="np")["input_values"]
        t1 = time.perf_counter()
        wp = self.predict_features(feats)
        if self.device == "cuda":
            torch.cuda.synchronize()
        t2 = time.perf_counter()
        return Prediction(self.classes, wp.mean(0), [s for s, _ in wins], wp, len(x) / config.SAMPLE_RATE,
                          {"features": t1 - t0, "model": t2 - t1})

    def predict_file(self, source) -> Prediction:
        t0 = time.perf_counter()
        x = load_audio(source, max_seconds=config.MAX_UPLOAD_SECONDS)
        t1 = time.perf_counter()
        pred = self.predict_audio(x)
        pred.seconds = {"load": t1 - t0, **pred.seconds}
        return pred
