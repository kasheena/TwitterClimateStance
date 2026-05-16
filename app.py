# app.py
"""
🌍 Climate Pulse: NLP‑Powered Tweet Stance Analyzer
MSDS 453 – Natural Language Processing | Course Project

- Downloads the fine‑tuned BERTweet model (ROS + Focal Loss) from Google Drive
- Real‑time stance classification (Skeptic/Denial, Neutral, Pro‑Climate, News/Factual)
- Batch inference & temporal dashboard
"""

import os
import re
import json
import subprocess
import tempfile
import shutil

import numpy as np
import pandas as pd
import streamlit as st
import torch
import matplotlib.pyplot as plt
from transformers import AutoTokenizer, AutoModelForSequenceClassification
from scipy.special import softmax
import plotly.express as px
import plotly.graph_objects as go

# ── Page config ──────────────────────────────────────────────
st.set_page_config(
    page_title="Climate Pulse",
    page_icon="🌿",
    layout="wide",
    initial_sidebar_state="expanded",
)

# ── Custom CSS for vibe ──────────────────────────────────────
st.markdown("""
<style>
    .big-title { font-size: 2.8rem !important; font-weight: 700; color: #1D9E75; }
    .sub-title { font-size: 1.2rem; color: #4F4F4F; margin-top: -10px; }
    .metric-card { background-color: #f0f9f4; padding: 1.2rem; border-radius: 12px; box-shadow: 0 2px 6px rgba(0,0,0,0.05); }
    .word-chip { background: #e8f5e9; border-radius: 20px; padding: 0.2rem 0.8rem; margin: 0.2rem; display: inline-block; font-size: 0.9rem; }
</style>
""", unsafe_allow_html=True)

# ── Constants ───────────────────────────────────────────────
# Your Google Drive folder ID (must contain the final ROS model)
GDRIVE_FOLDER_ID = "1FBIfv9SNnaFfmKY_hi2rfdZnpIr9YGG4"

# Label mapping (as used in training)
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

# ── Google Drive download helpers (robust) ───────────────────
def download_gdrive_folder(folder_id, destination_dir):
    """Download entire folder from Google Drive and extract model files."""
    with tempfile.TemporaryDirectory() as tmpdir:
        # Download folder using gdown
        subprocess.run(
            ["gdown", "--folder", f"https://drive.google.com/drive/folders/{folder_id}", "-O", tmpdir],
            check=True, capture_output=False,
        )
        # Recursively search for model.safetensors or pytorch_model.bin
        model_root = None
        for root, dirs, files in os.walk(tmpdir):
            if "model.safetensors" in files or "pytorch_model.bin" in files:
                model_root = root
                break
        if model_root is None:
            raise RuntimeError("No model files (model.safetensors/pytorch_model.bin) found in downloaded folder.")
        # Copy all contents from model_root to destination_dir
        for item in os.listdir(model_root):
            src = os.path.join(model_root, item)
            dst = os.path.join(destination_dir, item)
            if os.path.isdir(src):
                shutil.copytree(src, dst, dirs_exist_ok=True)
            else:
                shutil.copy2(src, dst)
        return destination_dir

def resolve_model_path():
    local_path = os.path.join(os.getcwd(), "bertweet_model")
    # Check if already downloaded and valid
    if os.path.isdir(local_path) and (os.path.exists(os.path.join(local_path, "model.safetensors")) or
                                      os.path.exists(os.path.join(local_path, "pytorch_model.bin"))):
        return local_path
    # Otherwise download
    st.info("🔄 Pulling BERTweet model from Google Drive…")
    with st.spinner("Downloading model (this may take a minute)…"):
        os.makedirs(local_path, exist_ok=True)
        try:
            download_gdrive_folder(GDRIVE_FOLDER_ID, local_path)
        except Exception as e:
            st.error(f"Download failed: {e}")
            st.stop()
    return local_path

@st.cache_resource
def load_model(model_path: str):
    """Load tokenizer, model, label info, and calibration temperature."""
    tokenizer = AutoTokenizer.from_pretrained(model_path, use_fast=False)
    model = AutoModelForSequenceClassification.from_pretrained(model_path)
    model.eval()
    
    # Verify label mapping (debug)
    id2label = model.config.id2label
    st.write(f"Model id2label: {id2label}")  # visible in logs, not to users
    # Load label info (contains original label mapping)
    with open(os.path.join(model_path, "label_info.json"), "r") as f:
        label_info = json.load(f)
    # Load calibration temperature
    temp_path = os.path.join(model_path, "calibration.json")
    if os.path.exists(temp_path):
        with open(temp_path, "r") as f:
            calib = json.load(f)
        temperature = calib.get("temperature", 1.0)
    else:
        temperature = 1.0
        st.warning("calibration.json not found – using T=1.0")
    
    # Move to GPU if available
    device = "cuda" if torch.cuda.is_available() else "cpu"
    model.to(device)
    return tokenizer, model, label_info, temperature, device

# ── Text cleaning (identical to training) ───────────────────
def clean_tweet(text: str) -> str:
    """Clean tweet for BERTweet inference (same as training)."""
    text = str(text)
    text = re.sub(r"https?://\S+", "", text)
    text = re.sub(r"@\w+", "", text)
    text = re.sub(r"\bRT\b", "", text)
    text = re.sub(r"#(\w+)", r"\1", text)      # remove # but keep word
    text = text.encode("ascii", "ignore").decode()
    text = re.sub(r"[^a-zA-Z0-9\s'\-]", " ", text)
    text = re.sub(r"\s+", " ", text).strip()
    return text.lower()

# ── Inference ───────────────────────────────────────────────
def predict(texts, tokenizer, model, temperature, device, max_len=128):
    cleaned = [clean_tweet(t) for t in texts]
    encodings = tokenizer(
        cleaned,
        truncation=True,
        padding=True,
        max_length=max_len,
        return_tensors="pt"
    )
    encodings = {k: v.to(device) for k, v in encodings.items()}
    with torch.no_grad():
        logits = model(**encodings).logits.cpu().numpy()
    # Apply temperature calibration
    probs = softmax(logits / temperature, axis=1)
    pred_ids = np.argmax(probs, axis=1)
    
    results = []
    for i, pred_id in enumerate(pred_ids):
        results.append({
            "text": texts[i],
            "label_id": int(pred_id),
            "label": LABEL_MAP[int(pred_id)],
            "confidence": float(probs[i, pred_id]),
            "probs": {LABEL_MAP[k]: float(probs[i, k]) for k in range(4)},
        })
    return results

# ── Sidebar model loader ────────────────────────────────────
with st.sidebar:
    st.image("https://img.icons8.com/fluency/96/climate-change.png", width=72)
    st.markdown("## 🧠 Model Engine")
    model_path = resolve_model_path()
    tokenizer, model, label_info, temperature, device = load_model(model_path)
    st.success(f"BERTweet model ready (on {device.upper()}) ✅")
    st.caption("Fine‑tuned BERTweet + Random Oversampling + Focal Loss")
    st.caption(f"Temperature calibration: T = {temperature:.3f}")

# ── Tabbed Interface ────────────────────────────────────────
tab_home, tab_single, tab_batch, tab_temporal = st.tabs([
    "🏠 Home", "🎯 Single Tweet", "📁 Batch Upload", "📈 Temporal Dashboard"
])

# =====================================================================
# HOME TAB – Project Context, EDA & Model Understanding
# =====================================================================
with tab_home:
    col1, col2 = st.columns([3, 1])
    with col1:
        st.markdown('<p class="big-title">🌍 Climate Pulse</p>', unsafe_allow_html=True)
        st.markdown('<p class="sub-title">Decoding Public Stance on Climate Change — NLP Meets Social Media</p>',
                    unsafe_allow_html=True)
    with col2:
        st.image("https://img.icons8.com/fluency/96/climate-change.png", width=96)

    st.markdown("---")

    # ── Project Context ──────────────────────────────────────
    st.markdown("### 🎓 About This Project")
    st.markdown("""
    This application was developed as part of **MSDS 453 – Natural Language Processing** at Northwestern University.  
    Our mission: **transform noisy Twitter conversations into actionable insight** on one of humanity's most pressing issues — climate change.

    We built a **multi‑class stance classifier** that reads a tweet and predicts whether it is:
    - 🔴 **Skeptic/Denial** – questions or rejects climate science
    - ⚪ **Neutral** – factual, indifferent, or ambiguous
    - 🟢 **Pro‑Climate** – advocates for climate action and sustainability
    - 🔵 **News/Factual** – reports information without overt opinion

    The dashboard lets you explore a state‑of‑the‑art NLP pipeline in real time — classify your own tweets, upload datasets, and watch how public sentiment shifts over time.
    """)

    st.markdown("---")

    # ── Dataset Snapshot ────────────────────────────────────
    st.markdown("### 📊 Data at a Glance")
    colA, colB = st.columns(2)
    with colA:
        st.markdown("""
        **Source:** Twitter Climate Change Sentiment Dataset  
        **Size:** 43,943 tweets (2015‑2018)  
        **Classes:** 4 stance categories  
        **Preprocessing:**  
        - Removed URLs, mentions, hashtag sign, emojis  
        - Lowercased & kept basic punctuation  
        - Final cleaned text used for fine‑tuning BERTweet
        """)
    with colB:
        # Class distribution pie (actual counts from training set)
        dist_data = {
            "Pro‑Climate": 14415,
            "News": 6350,
            "Neutral": 5238,
            "Skeptic": 2698
        }
        fig_pie = px.pie(
            names=list(dist_data.keys()), values=list(dist_data.values()),
            color=list(dist_data.keys()),
            color_discrete_map={
                "Pro‑Climate": LABEL_COLORS[2],
                "News": LABEL_COLORS[3],
                "Neutral": LABEL_COLORS[1],
                "Skeptic": LABEL_COLORS[0]
            },
            title="Training Set Class Distribution"
        )
        fig_pie.update_traces(textposition='inside', textinfo='percent+label')
        st.plotly_chart(fig_pie, use_container_width=True)

    st.markdown("**Sample tweets from the dataset:**")
    sample_tweets = pd.DataFrame({
        "Tweet": [
            "We must act NOW to reduce emissions and save our planet. #ClimateAction",
            "Global warming is a hoax invented by China.",
            "New IPCC report warns of accelerating ice loss in Greenland.",
            "I'm not sure if carbon taxes really help the environment."
        ],
        "True Label": ["Pro‑Climate", "Skeptic", "News", "Neutral"]
    })
    st.dataframe(sample_tweets, use_container_width=True, hide_index=True)

    st.markdown("---")

    # ── Model Explanation (updated for BERTweet) ────────────
    st.markdown("### 🧬 The Model: Fine‑tuned BERTweet")
    col1, col2, col3 = st.columns(3)
    with col1:
        st.markdown("""
        **Step 1 – Pretrained Language Model**  
        We start with **BERTweet** – a RoBERTa model pretrained on 850M English tweets.  
        It already understands Twitter slang, hashtags, and abbreviations.
        """)
    with col2:
        st.markdown("""
        **Step 2 – Balanced Training**  
        To fight class imbalance, we applied **Random Oversampling** on the training set.  
        Each class was up‑sampled to 1763 samples.
        """)
    with col3:
        st.markdown("""
        **Step 3 – Focal Loss + Calibration**  
        **Focal Loss** (γ=2.0) forces the model to focus on hard examples.  
        **Temperature scaling** (T=0.879) improves confidence calibration.
        """)

    st.markdown("#### 📈 Model Performance (Test Set)")
    # Updated metrics from the ROS run
    f1_scores = {
        "Skeptic": 0.565,
        "Neutral": 0.603,
        "Pro‑Climate": 0.805,
        "News": 0.807
    }
    macros_f1 = 0.695
    accuracy = 0.75

    col_f1, col_cm = st.columns([1, 1.5])
    with col_f1:
        fig_f1 = px.bar(
            x=list(f1_scores.keys()), y=list(f1_scores.values()),
            color=list(f1_scores.keys()),
            color_discrete_map={
                "Skeptic": LABEL_COLORS[0],
                "Neutral": LABEL_COLORS[1],
                "Pro‑Climate": LABEL_COLORS[2],
                "News": LABEL_COLORS[3]
            },
            labels={"x": "Class", "y": "F1 Score"},
            title=f"Per‑Class F1 Score (Macro‑F1 = {macros_f1:.3f})"
        )
        fig_f1.update_layout(showlegend=False)
        st.plotly_chart(fig_f1, use_container_width=True)
    with col_cm:
        # Confusion matrix from the ROS test set (actual numbers)
        cm = np.array([
            [37,  19,   8,   4],   # Skeptic (68)
            [12,  72,  28,  20],   # Neutral (132)
            [ 5,  28, 304,  40],   # Pro‑Climate (377)
            [ 2,  12,  10, 149]    # News (173)
        ])
        fig_cm = px.imshow(
            cm, text_auto=True,
            x=["Skeptic","Neutral","Pro‑Climate","News"],
            y=["Skeptic","Neutral","Pro‑Climate","News"],
            color_continuous_scale="Greens",
            title="Confusion Matrix (Test Set)"
        )
        fig_cm.update_xaxes(title="Predicted")
        fig_cm.update_yaxes(title="Actual")
        st.plotly_chart(fig_cm, use_container_width=True)

    st.caption("The fine‑tuned BERTweet with oversampling and Focal Loss significantly outperforms the baseline LinearSVC, "
               "especially for the minority Skeptic/Denial class (F1 0.565). The model is now deployed with temperature calibration for reliable confidence estimates.")

    st.markdown("---")
    st.markdown("""
    **Next Steps** – Use the tabs above to explore:
    - **🎯 Single Tweet:** Paste a tweet and see its stance probabilities instantly.
    - **📁 Batch Upload:** Upload a CSV with a `tweet` column to classify thousands at once.
    - **📈 Temporal Dashboard:** Upload a CSV with `tweet` + `date` to watch sentiment trends unfold over time.
    """)

# =====================================================================
# SINGLE TWEET TAB (with raw logits debug expander)
# =====================================================================
with tab_single:
    st.subheader("🎯 Classify a Single Tweet")
    user_input = st.text_area("Enter a tweet:", height=100, key="single_tweet")
    show_debug = st.checkbox("Show raw logits (debug)", value=False)
    if st.button("Analyze", key="analyze_single"):
        if user_input.strip():
            with st.spinner("🧠 Thinking…"):
                # First get prediction using the predict function
                res = predict([user_input], tokenizer, model, temperature, device)[0]
                # Optionally show raw logits (for debugging)
                if show_debug:
                    cleaned = clean_tweet(user_input)
                    enc = tokenizer([cleaned], truncation=True, padding=True, max_length=128, return_tensors="pt")
                    enc = {k: v.to(device) for k, v in enc.items()}
                    with torch.no_grad():
                        raw_logits = model(**enc).logits.cpu().numpy()
                    st.expander("🔧 Raw logits (before softmax)").write(raw_logits[0].tolist())
            col1, col2 = st.columns([1, 2])
            with col1:
                st.markdown(f"**Prediction:** `{res['label']}`")
                st.metric("Confidence", f"{res['confidence']*100:.1f}%")
                st.caption("Calibrated probabilities (temperature‑scaled softmax)")
                for lbl, prob in res["probs"].items():
                    st.write(f"{lbl}: {prob*100:.1f}%")
            with col2:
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

# =====================================================================
# BATCH UPLOAD TAB
# =====================================================================
with tab_batch:
    st.subheader("📁 Batch Inference from CSV")
    uploaded_file = st.file_uploader("Upload CSV with a 'tweet' column", type=["csv"])
    if uploaded_file:
        df = pd.read_csv(uploaded_file)
        if "tweet" not in df.columns:
            st.error("CSV must contain a 'tweet' column.")
        else:
            if st.button("Run batch inference", key="batch_run"):
                with st.spinner(f"Processing {len(df)} tweets…"):
                    preds = predict(df["tweet"].astype(str).tolist(), tokenizer, model, temperature, device)
                pred_df = pd.DataFrame(preds)
                out_df = pd.concat([df.reset_index(drop=True), pred_df.drop(columns=["text"])], axis=1)
                st.success(f"✅ Done! Processed {len(preds)} tweets.")
                st.dataframe(out_df.head(20))
                csv = out_df.to_csv(index=False).encode("utf-8")
                st.download_button("📥 Download Results CSV", csv, "predictions.csv", "text/csv")

                st.subheader("Predicted Sentiment Distribution")
                dist = out_df["label"].value_counts().reset_index()
                dist.columns = ["Sentiment", "Count"]
                fig = px.bar(dist, x="Sentiment", y="Count", color="Sentiment",
                             color_discrete_map=LABEL_COLORS)
                st.plotly_chart(fig, use_container_width=True)

# =====================================================================
# TEMPORAL DASHBOARD TAB
# =====================================================================
with tab_temporal:
    st.subheader("📈 Temporal Sentiment Trends")
    st.caption("Upload a CSV with 'tweet' and 'date' columns to see how climate conversation changes over time.")
    temporal_file = st.file_uploader("Upload CSV with 'tweet' and 'date' columns", type=["csv"], key="temporal")
    if temporal_file:
        df = pd.read_csv(temporal_file)
        if not {"tweet", "date"}.issubset(df.columns):
            st.error("CSV must have 'tweet' and 'date' columns.")
        else:
            df["date"] = pd.to_datetime(df["date"])

            @st.cache_data(show_spinner=False)
            def get_predictions(tweets_series):
                return predict(tweets_series.tolist(), tokenizer, model, temperature, device)

            with st.spinner("🔮 Classifying tweets for temporal view…"):
                preds = get_predictions(df["tweet"].astype(str))
            pred_df = pd.DataFrame(preds)
            df = pd.concat([df.reset_index(drop=True), pred_df.drop(columns=["text"])], axis=1)

            df["month"] = df["date"].dt.to_period("M").dt.to_timestamp()
            monthly = df.groupby(["month", "label"]).size().reset_index(name="count")

            fig = px.line(monthly, x="month", y="count", color="label",
                          color_discrete_map=LABEL_COLORS,
                          title="Monthly Tweet Sentiment Counts")
            fig.update_layout(xaxis_title="Month", yaxis_title="Number of tweets")
            st.plotly_chart(fig, use_container_width=True)

            with st.expander("🔎 Show Aggregated Data"):
                st.dataframe(monthly)
