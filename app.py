# app.py
"""
Climate Tweet Sentiment Dashboard
- Downloads a LinearSVC pipeline from Google Drive folder
- Fast, reliable inference (no GPU required)
- Temporal sentiment trends from CSV
"""

import os
import re
import json
import subprocess
import tempfile
import shutil

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import streamlit as st
import joblib
from scipy.special import softmax
import plotly.express as px

# ── Page config ──────────────────────────────────────────────
st.set_page_config(page_title="Climate Sentiment", layout="wide")
st.title("🌍 Climate Tweet Sentiment Analyzer")

# ── Constants ───────────────────────────────────────────────
LABEL_MAP = {
    0: "Skeptic/Denial",
    1: "Neutral",
    2: "Pro-Climate",
    3: "News/Factual",
}
LABEL_COLORS = {
    0: "#E24B4A",
    1: "#888780",
    2: "#1D9E75",
    3: "#378ADD",
}

# Google Drive folder containing pipeline.joblib + label_info.json
GDRIVE_FOLDER_ID = "1IPpo2yVqlmIWa1XD9Ovsj1RB3bihfMbS"

# ── Helpers ─────────────────────────────────────────────────
def download_gdrive_folder(folder_id, destination_dir):
    """
    Download a Google Drive folder and extract files.
    We look for 'pipeline.joblib' to confirm it's the right folder.
    """
    with tempfile.TemporaryDirectory() as tmpdir:
        subprocess.run(
            [
                "gdown",
                "--folder",
                f"https://drive.google.com/drive/folders/{folder_id}",
                "-O", tmpdir,
            ],
            check=True,
            capture_output=False,
        )
        # Search for the folder that contains pipeline.joblib
        for root, dirs, files in os.walk(tmpdir):
            if "pipeline.joblib" in files:
                # Copy all files to destination_dir
                for item in os.listdir(root):
                    s = os.path.join(root, item)
                    d = os.path.join(destination_dir, item)
                    if os.path.isdir(s):
                        shutil.copytree(s, d)
                    else:
                        shutil.copy2(s, d)
                return destination_dir
    raise RuntimeError("pipeline.joblib not found in downloaded folder")

def resolve_model_path():
    """
    Determine the model path.
    1. Local cache (pipeline.joblib)
    2. Download from Google Drive folder
    """
    local_path = os.path.join(os.getcwd(), "linear_svc_model")
    if os.path.isdir(local_path) and os.path.exists(
        os.path.join(local_path, "pipeline.joblib")
    ):
        return local_path

    st.info("Downloading LinearSVC model from Google Drive (few seconds)...")
    with st.spinner("Downloading model..."):
        os.makedirs(local_path, exist_ok=True)
        try:
            download_gdrive_folder(GDRIVE_FOLDER_ID, local_path)
        except Exception as e:
            st.error(f"Download failed: {e}")
            st.stop()
    return local_path

# ── Model loading (cached) ──────────────────────────────────
@st.cache_resource
def load_model(model_path: str):
    """Load the LinearSVC pipeline and label info."""
    pipeline = joblib.load(os.path.join(model_path, "pipeline.joblib"))
    with open(os.path.join(model_path, "label_info.json")) as f:
        label_info = json.load(f)
    return pipeline, label_info

# ── Tweet cleaning (identical to training) ─────────────────
def clean_tweet(text: str) -> str:
    text = str(text)
    text = re.sub(r"https?://\S+", "", text)
    text = re.sub(r"@\w+", "", text)
    text = re.sub(r"\bRT\b", "", text)
    text = re.sub(r"#(\w+)", r"\1", text)
    text = text.encode("ascii", "ignore").decode()
    text = re.sub(r"[^a-zA-Z0-9\s'\-]", " ", text)
    text = re.sub(r"\s+", " ", text).strip()
    return text.lower()

# ── Inference function ─────────────────────────────────────
def predict(texts, pipeline, label_info):
    """
    Return list of dicts with label, confidence, and pseudo‑probabilities.
    Uses SVM decision_function → softmax for interpretable output.
    """
    cleaned = [clean_tweet(t) for t in texts]
    raw_preds = pipeline.predict(cleaned)          # original labels: -1,0,1,2
    dec = pipeline.decision_function(cleaned)      # shape (n, 4)
    # Convert distances to pseudo‑probabilities
    probs = softmax(dec, axis=1)

    results = []
    for i, (raw, prob_row) in enumerate(zip(raw_preds, probs)):
        model_id = int(label_info["original_to_model"][str(raw)])
        confidence = prob_row[model_id]
        results.append({
            "text": texts[i],
            "label_id": model_id,
            "label": LABEL_MAP[model_id],
            "confidence": float(confidence),
            "probs": {LABEL_MAP[k]: float(prob_row[k]) for k in range(4)},
        })
    return results

# ── Sidebar ────────────────────────────────────────────────
st.sidebar.header("⚙️ Configuration")
model_path = resolve_model_path()
pipeline, label_info = load_model(model_path)
st.sidebar.success("LinearSVC model loaded ✅")
st.sidebar.caption("Fast, CPU‑friendly baseline (TF‑IDF + SVM)")

# ── Main tabs ──────────────────────────────────────────────
tab1, tab2, tab3 = st.tabs(["🎯 Single Tweet", "📁 Batch Upload", "📈 Temporal Dashboard"])

with tab1:
    st.subheader("Classify a single tweet")
    user_input = st.text_area("Enter a tweet:", height=100, key="single_tweet")
    if st.button("Analyze"):
        if user_input.strip():
            with st.spinner("Classifying..."):
                res = predict([user_input], pipeline, label_info)[0]
            col1, col2 = st.columns([1, 2])
            with col1:
                st.markdown(f"**Prediction:** `{res['label']}`")
                st.metric("Confidence", f"{res['confidence']*100:.1f}%")
                st.caption("Pseudo‑probabilities (softmax over SVM scores)")
                for lbl, prob in res["probs"].items():
                    st.write(f"{lbl}: {prob*100:.1f}%")
            with col2:
                fig, ax = plt.subplots()
                labels = list(LABEL_MAP.values())
                values = [res["probs"][l] for l in labels]
                colors = [LABEL_COLORS[i] for i in range(len(labels))]
                ax.barh(labels, values, color=colors)
                ax.set_xlim(0, 1)
                ax.set_xlabel("Pseudo‑probability")
                st.pyplot(fig)
        else:
            st.warning("Please enter a tweet.")

with tab2:
    st.subheader("Batch inference on a CSV file")
    uploaded_file = st.file_uploader("Upload CSV with a 'tweet' column", type=["csv"])
    if uploaded_file:
        df = pd.read_csv(uploaded_file)
        if "tweet" not in df.columns:
            st.error("CSV must contain a 'tweet' column.")
        else:
            if st.button("Run batch inference"):
                with st.spinner(f"Processing {len(df)} tweets..."):
                    preds = predict(df["tweet"].astype(str).tolist(), pipeline, label_info)
                pred_df = pd.DataFrame(preds)
                out_df = pd.concat([df.reset_index(drop=True), pred_df.drop(columns=["text"])], axis=1)
                st.success(f"Done! Processed {len(preds)} tweets.")
                st.dataframe(out_df.head(20))
                csv = out_df.to_csv(index=False).encode("utf-8")
                st.download_button("Download results CSV", csv, "predictions.csv", "text/csv")

                st.subheader("Predicted sentiment distribution")
                dist = out_df["label"].value_counts().reset_index()
                dist.columns = ["Sentiment", "Count"]
                fig = px.bar(dist, x="Sentiment", y="Count", color="Sentiment",
                             color_discrete_map=LABEL_COLORS)
                st.plotly_chart(fig, use_container_width=True)

with tab3:
    st.subheader("Temporal Sentiment Trends")
    st.caption("Upload a CSV with 'tweet' and 'date' columns to see monthly sentiment trends.")
    temporal_file = st.file_uploader("Upload CSV with 'tweet' and 'date' columns", type=["csv"], key="temporal")
    if temporal_file:
        df = pd.read_csv(temporal_file)
        if not {"tweet", "date"}.issubset(df.columns):
            st.error("CSV must have 'tweet' and 'date' columns.")
        else:
            df["date"] = pd.to_datetime(df["date"])

            @st.cache_data(show_spinner=False)
            def get_predictions(tweets_series):
                return predict(tweets_series.tolist(), pipeline, label_info)

            with st.spinner("Classifying tweets for temporal view..."):
                preds = get_predictions(df["tweet"].astype(str))
            pred_df = pd.DataFrame(preds)
            df = pd.concat([df.reset_index(drop=True), pred_df.drop(columns=["text"])], axis=1)

            df["month"] = df["date"].dt.to_period("M").dt.to_timestamp()
            monthly = df.groupby(["month", "label"]).size().reset_index(name="count")

            fig = px.line(monthly, x="month", y="count", color="label",
                          color_discrete_map=LABEL_COLORS,
                          title="Monthly tweet sentiment counts")
            fig.update_layout(xaxis_title="Month", yaxis_title="Number of tweets")
            st.plotly_chart(fig, use_container_width=True)

            with st.expander("Show aggregated data"):
                st.dataframe(monthly)
