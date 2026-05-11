# app.py
"""
Climate Tweet Sentiment Dashboard
- Single / batch inference with temperature‑scaled confidence
- Temporal sentiment trends (monthly) from a CSV with dates
"""

import os
import re
import json
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import streamlit as st
import torch
from scipy.special import softmax
from transformers import AutoTokenizer, AutoModelForSequenceClassification
import plotly.express as px

# ── Page config ────────────────────────────────────────────
st.set_page_config(page_title="Climate Sentiment", layout="wide")
st.title("🌍 Climate Tweet Sentiment Analyzer")

# ── Constants ─────────────────────────────────────────────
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
MAX_LEN = 128
DEVICE = "cuda" if torch.cuda.is_available() else "cpu"

# ── Model loading (cached) ────────────────────────────────
@st.cache_resource
def load_model(model_path: str):
    """Load tokenizer, model, and calibration temperature (if present)."""
    tokenizer = AutoTokenizer.from_pretrained(model_path, use_fast=False, normalization=True)
    model = AutoModelForSequenceClassification.from_pretrained(
        model_path, ignore_mismatched_sizes=False
    )
    model.eval()
    model.to(DEVICE)

    # Try to load calibration temperature
    cal_path = os.path.join(model_path, "calibration.json")
    temperature = 1.0
    if os.path.exists(cal_path):
        with open(cal_path) as f:
            temperature = json.load(f)["temperature"]
    return tokenizer, model, temperature

# ── Tweet cleaning (matches training/inference pipelines) ──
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
def predict(texts, tokenizer, model, temperature=1.0, batch_size=32):
    """Return list of dicts with label, confidence, and calibrated probabilities."""
    cleaned = [clean_tweet(t) for t in texts]
    results = []

    for i in range(0, len(cleaned), batch_size):
        batch_raw = texts[i: i + batch_size]
        batch_cleaned = cleaned[i: i + batch_size]

        enc = tokenizer(
            batch_cleaned,
            padding=True,
            truncation=True,
            max_length=MAX_LEN,
            return_tensors="pt",
        )
        enc = {k: v.to(DEVICE) for k, v in enc.items()}

        with torch.no_grad():
            logits = model(**enc).logits.cpu().numpy()

        cal_probs = softmax(logits / temperature, axis=1)
        pred_ids = np.argmax(cal_probs, axis=1)

        for raw, probs, p_id in zip(batch_raw, cal_probs, pred_ids):
            results.append({
                "text": raw,
                "label_id": int(p_id),
                "label": LABEL_MAP[int(p_id)],
                "confidence": float(probs[p_id]),
                "probs": {LABEL_MAP[k]: float(probs[k]) for k in range(len(LABEL_MAP))},
            })
    return results

# ── Sidebar: model selection ───────────────────────────────
st.sidebar.header("⚙️ Configuration")

# Provide common paths – adjust as needed
default_paths = [
    "/mount/src/your-repo/bertweet_climate_final",
    "/content/drive/MyDrive/MSDSP_453_NLP_Project/Data/bertweet_climate_final",
    "/content/drive/MyDrive/MSDSP_453_NLP_Project/Data_Models/bertweet_climate_v2",
    os.path.join(os.getcwd(), "bertweet_climate_final"),
]
existing = [p for p in default_paths if os.path.isdir(p)]
model_path = st.sidebar.selectbox(
    "Model folder",
    options=existing if existing else default_paths,
    index=0 if existing else 0,
)
if model_path and os.path.isdir(model_path):
    tokenizer, model, temperature = load_model(model_path)
    st.sidebar.success(f"Model loaded from {model_path}")
else:
    st.sidebar.error("Model folder not found. Enter a valid path.")
    st.stop()

# ── Main area: tabs ────────────────────────────────────────
tab1, tab2, tab3 = st.tabs(["🎯 Single Tweet", "📁 Batch Upload", "📈 Temporal Dashboard"])

with tab1:
    st.subheader("Classify a single tweet")
    user_input = st.text_area("Enter a tweet:", height=100, key="single_tweet")
    if st.button("Analyze"):
        if user_input.strip():
            with st.spinner("Classifying..."):
                res = predict([user_input], tokenizer, model, temperature)[0]
            col1, col2 = st.columns([1, 2])
            with col1:
                st.markdown(f"**Prediction:** `{res['label']}`")
                st.metric("Confidence", f"{res['confidence']*100:.1f}%")
                st.caption("Calibrated probabilities (temperature‑scaled)")
                for lbl, prob in res["probs"].items():
                    st.write(f"{lbl}: {prob*100:.1f}%")
            with col2:
                # Bar chart of probabilities
                fig, ax = plt.subplots()
                labels = list(LABEL_MAP.values())
                values = [res["probs"][l] for l in labels]
                colors = [LABEL_COLORS[i] for i in range(len(labels))]
                ax.barh(labels, values, color=colors)
                ax.set_xlim(0, 1)
                ax.set_xlabel("Probability")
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
                    preds = predict(df["tweet"].astype(str).tolist(), tokenizer, model, temperature)
                pred_df = pd.DataFrame(preds)
                out_df = pd.concat([df.reset_index(drop=True), pred_df.drop(columns=["text"])], axis=1)
                st.success(f"Done! Processed {len(preds)} tweets.")
                st.dataframe(out_df.head(20))
                csv = out_df.to_csv(index=False).encode("utf-8")
                st.download_button("Download results CSV", csv, "predictions.csv", "text/csv")

                # Quick distribution
                st.subheader("Predicted sentiment distribution")
                dist = out_df["label"].value_counts().reset_index()
                dist.columns = ["Sentiment", "Count"]
                fig = px.bar(dist, x="Sentiment", y="Count", color="Sentiment",
                             color_discrete_map=LABEL_COLORS)
                st.plotly_chart(fig, use_container_width=True)

with tab3:
    st.subheader("Temporal Sentiment Trends")
    st.caption("Visualize how climate discourse changed over time (requires a CSV with a 'tweet' and 'date' column).")
    temporal_file = st.file_uploader("Upload CSV with 'tweet' and 'date' columns", type=["csv"], key="temporal")
    if temporal_file:
        df = pd.read_csv(temporal_file)
        if not {"tweet", "date"}.issubset(df.columns):
            st.error("CSV must have 'tweet' and 'date' columns.")
        else:
            # Convert date column to datetime
            try:
                df["date"] = pd.to_datetime(df["date"])
            except Exception:
                st.error("'date' column could not be parsed as datetime.")
                st.stop()

            # Run inference (cache results for this file using st.cache_data)
            @st.cache_data(show_spinner=False)
            def get_predictions(tweets_series):
                return predict(tweets_series.tolist(), tokenizer, model, temperature)

            with st.spinner("Classifying tweets for temporal view..."):
                preds = get_predictions(df["tweet"].astype(str))
            pred_df = pd.DataFrame(preds)
            df = pd.concat([df.reset_index(drop=True), pred_df.drop(columns=["text"])], axis=1)

            # Aggregate by month
            df["month"] = df["date"].dt.to_period("M").dt.to_timestamp()
            monthly = df.groupby(["month", "label"]).size().reset_index(name="count")

            # Plot
            fig = px.line(monthly, x="month", y="count", color="label",
                          color_discrete_map=LABEL_COLORS,
                          title="Monthly tweet sentiment counts")
            fig.update_layout(xaxis_title="Month", yaxis_title="Number of tweets")
            st.plotly_chart(fig, use_container_width=True)

            # Optionally show raw data
            with st.expander("Show aggregated data"):
                st.dataframe(monthly)
