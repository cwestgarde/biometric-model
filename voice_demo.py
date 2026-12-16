"""Streamlit demo: upload two voice clips and see whether they match.

    streamlit run voice_demo.py
"""

import tempfile
from pathlib import Path

import librosa.display
import matplotlib.pyplot as plt
import streamlit as st

from evaluate import THRESHOLD, confidence_label, score_wavs
from siamese import load_model, mfcc_from_wav

st.set_page_config(page_title="Voice Auth Demo", layout="centered")
st.title("🎙️ Voice Authentication Demo")
st.markdown(
    "Upload two voice samples. Each clip is converted to MFCC features and passed "
    "through a Siamese CNN, which scores how likely they are to be the same speaker."
)


@st.cache_resource
def get_model():
    return load_model(str(Path(__file__).with_name("siamese_model.pth")))


def save_upload(upload) -> str:
    with tempfile.NamedTemporaryFile(suffix=Path(upload.name).suffix, delete=False) as f:
        f.write(upload.getvalue())
        return f.name


def plot_mfcc(path: str):
    fig, ax = plt.subplots(figsize=(6, 2))
    librosa.display.specshow(mfcc_from_wav(path), cmap="magma", ax=ax)
    ax.set_xlabel("Time")
    ax.set_ylabel("MFCC coeff.")
    fig.tight_layout()
    return fig


file1 = st.file_uploader("Voice sample 1", type=["wav", "flac", "mp3"])
file2 = st.file_uploader("Voice sample 2", type=["wav", "flac", "mp3"])

if file1 and file2:
    path1, path2 = save_upload(file1), save_upload(file2)

    st.subheader("MFCC features")
    col1, col2 = st.columns(2)
    col1.pyplot(plot_mfcc(path1))
    col2.pyplot(plot_mfcc(path2))

    score = score_wavs(get_model(), path1, path2)
    st.subheader("Prediction")
    st.metric("Similarity score", f"{score:.3f}")
    if score > THRESHOLD:
        st.success(f"✅ Same speaker ({confidence_label(score)})")
    else:
        st.error(f"❌ Different speakers ({confidence_label(score)})")
else:
    st.info("Upload two clips, or try the ones in the samples/ folder.")
