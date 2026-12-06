"""WhaleLoRA demo app: upload a recording, get the most likely marine mammal species.

Run from the repository root:
    streamlit run app/streamlit_app.py
"""
import sys
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import streamlit as st
from scipy.signal import spectrogram

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from src import config  # noqa: E402
from src.audio import AudioError, load_audio  # noqa: E402
from src.inference import Classifier, ModelNotFoundError  # noqa: E402

st.set_page_config(page_title="WhaleLoRA", page_icon="🐋", layout="centered")


@st.cache_resource(show_spinner="Loading the model…")
def get_classifier(model_dir: str) -> Classifier:
    return Classifier(model_dir)


def plot_spectrogram(x: np.ndarray, starts: list[float]) -> plt.Figure:
    f, t, s = spectrogram(x, fs=config.SAMPLE_RATE, nperseg=512, noverlap=384)
    fig, ax = plt.subplots(figsize=(8, 3))
    ax.pcolormesh(t, f / 1000, 10 * np.log10(s + 1e-10), shading="auto", cmap="magma")
    for s0 in starts[1:]:
        ax.axvline(s0, color="white", lw=0.8, ls="--")
    ax.set(xlabel="time (s)", ylabel="frequency (kHz)", title="What the model hears (16 kHz audio, up to 8 kHz)")
    fig.tight_layout()
    return fig


st.title("🐋 WhaleLoRA")
st.write("Upload an underwater recording and the model guesses which of the Watkins marine mammal species is "
         "calling. It is an Audio Spectrogram Transformer adapted with LoRA, and it was tested on whole "
         "recordings it never heard during training.")

with st.sidebar:
    model_dir = st.text_input("Model folder", str(config.APP_MODEL_DIR))
    threshold = st.slider("Low-confidence warning below", 0.0, 1.0, config.LOW_CONFIDENCE, 0.05)

try:
    clf = get_classifier(model_dir)
except ModelNotFoundError as e:
    st.error(str(e))
    st.stop()
except Exception as e:  # e.g. the base model cannot be downloaded
    st.error(f"The model could not be loaded: {type(e).__name__}: {e}")
    st.stop()

with st.sidebar:
    st.caption(f"{clf.kind} model, {len(clf.classes)} species, running on {clf.device}")
    with st.expander("Species it knows"):
        st.write(", ".join(clf.classes))

@st.cache_data
def test_clips() -> pd.DataFrame | None:
    """Held-out test clips of the model's split, if the Watkins audio is on this machine."""
    split = clf.meta.get("split", "grouped")
    path = config.SPLITS_DIR / split / "test.csv"
    if not path.exists() or not config.RAW_DIR.exists():
        return None
    return pd.read_csv(path)


clips = test_clips()
sources = ["Upload a file"] + (["Held-out test clip (never heard in training)"] if clips is not None else [])
source = st.radio("Input", sources, horizontal=True)
true_label = None
if source == sources[0]:
    upload = st.file_uploader("Recording (WAV, FLAC or OGG)", type=["wav", "flac", "ogg"])
    if upload is None:
        st.info("Waiting for a file. Recordings longer than 5 s are cut into 5.12 s windows and the "
                f"results averaged (at most {config.MAX_UPLOAD_SECONDS:.0f} s are read).")
        st.stop()
    data = upload.getvalue()
else:
    c1, c2 = st.columns(2)
    species = c1.selectbox("Species", sorted(clips.category.unique()))
    sub = clips[clips.category == species]
    name = c2.selectbox("Clip", list(sub.filename))
    row = sub[sub.filename == name].iloc[0]
    lost = (f": everything above 8 kHz is removed for the model (it hears 16 kHz audio)"
            if row.sample_rate > config.SAMPLE_RATE else "")
    st.caption(f"Recording (tape) {row.recording}, {row.duration_sec:.1f} s, original sample rate "
               f"{row.sample_rate / 1000:.1f} kHz{lost}")
    data = (config.RAW_DIR / row.path).read_bytes()
    true_label = species

if len(data) == 0:
    st.error("The uploaded file is empty.")
    st.stop()
st.audio(data)

try:
    with st.spinner("Listening…"):
        from io import BytesIO
        x = load_audio(BytesIO(data), max_seconds=config.MAX_UPLOAD_SECONDS)
        pred = clf.predict_audio(x)
except AudioError as e:
    st.error(str(e))
    st.stop()

top = pred.top(3)
if pred.confidence < threshold:
    st.warning(f"Low confidence ({pred.confidence:.0%}). This may be noise, a species the model was not "
               "trained on, or recording conditions it has not heard. Treat the guesses below with care.")
else:
    st.success(f"Most likely: **{top[0][0]}** ({top[0][1]:.0%})")
if true_label is not None:
    rank = [n for n, _ in pred.top(len(clf.classes))].index(true_label) + 1
    (st.info if rank == 1 else st.error)(f"True species: **{true_label}** (ranked {rank} of {len(clf.classes)})")

st.dataframe(pd.DataFrame({"species": [n for n, _ in top], "probability": [p for _, p in top]}), hide_index=True,
             column_config={"probability": st.column_config.ProgressColumn(format="percent", min_value=0,
                                                                           max_value=1)})
st.pyplot(plot_spectrogram(x, pred.window_starts))

if len(pred.window_starts) > 1:
    st.subheader("Per window")
    best = pred.window_probs.argmax(1)
    st.dataframe(pd.DataFrame({
        "start (s)": [f"{s:.1f}" for s in pred.window_starts],
        "species": [clf.classes[i] for i in best],
        "probability": [f"{pred.window_probs[j, i]:.0%}" for j, i in enumerate(best)],
    }), hide_index=True)

st.caption(f"{pred.duration:.1f} s of audio, {len(pred.window_starts)} window(s); "
           f"features {pred.seconds['features'] * 1000:.0f} ms, model {pred.seconds['model'] * 1000:.0f} ms.")
