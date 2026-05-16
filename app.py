# app.py
"""
🌍 Climate Pulse: NLP‑Powered Tweet Stance Analyzer
MSDS 453 – Natural Language Processing | Course Project
"""

import os
import re
import json
import subprocess
import shutil
import hashlib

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

# ── Custom CSS ──────────────────────────────────────────────
st.markdown("""
<style>
    .big-title { font-size: 2.8rem !important; font-weight: 700; color: #1D9E75; }
    .sub-title { font-size: 1.2rem; color: #4F4F4F; margin-top: -10px; }
    .metric-card { background-color: #f0f9f4; padding: 1.2rem; border-radius: 12px; box-shadow: 0 2px 6px rgba(0,0,0,0.05); }
</style>
""", unsafe_allow_html=True)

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

# ─────────────────────────────────────────────────────────────
#  GOOGLE DRIVE FILE IDs (your existing IDs)
# ─────────────────────────────────────────────────────────────
MODEL_FILES = [
    ("model.safetensors", "1vl6mjFA6k9D5173iNdtNaftF0RJ_V5FP"),   # ~543 MB
    ("config.json",       "1IsK-vFbDOLYcjfZ1lxcdYthwM-q-EScY"),
    ("tokenizer_config.json", "1LfXiW333o1WXPRsILaaWh9OINwdttp0I"),
    ("vocab.txt",         "17STmwcW3pp_QJTzFutwUIsxbl3d9GR7X"),
    ("bpe.codes",         "11JnzQl4JXhctvkyGCbtcFkv0IyF2x0_0"),
    ("added_tokens.json", "1LesET-PQMARsh1rkB28Gg2i627cnTee4"),
    ("calibration.json",  "12uMy3ikRy-GAZGX4QKB5H_Korvn4O9u7"),
    ("label_info.json",   "1IWMrDLidlFEMbCc_egURjlHAd38Z5stp"),
]

MODEL_VERSION = "3"   # bump version to force re-download

# Expected file sizes in bytes (approximate)
EXPECTED_SIZES = {
    "model.safetensors": 543_000_000,      # ~543 MB
    "config.json": 1_500,                  # ~1.5 KB
    "tokenizer_config.json": 500,
    "vocab.txt": 843_000,
    "bpe.codes": 1_080_000,
    "added_tokens.json": 200,
    "calibration.json": 200,
    "label_info.json": 500,
}

# ── Helper: download individual file if missing ─────────────
def download_file(file_id, output_path):
    """Download a single file from Google Drive using gdown."""
    if os.path.exists(output_path):
        return
    url = f"https://drive.google.com/uc?id={file_id}"
    subprocess.run(["gdown", url, "-O", output_path], check=True, capture_output=False)

def download_model_files(destination_dir):
    """Download all required model files using individual file IDs."""
    os.makedirs(destination_dir, exist_ok=True)
    
    # Download each file
    for filename, file_id in MODEL_FILES:
        out_path = os.path.join(destination_dir, filename)
        download_file(file_id, out_path)
    
    # Write version file
    with open(os.path.join(destination_dir, "version.txt"), "w") as f:
        f.write(MODEL_VERSION)

def resolve_model_path():
    local_path = os.path.join(os.getcwd(), "bertweet_model")
    version_file = os.path.join(local_path, "version.txt")
    
    # Check if model exists and version matches
    if os.path.isdir(local_path) and os.path.exists(version_file):
        with open(version_file, "r") as f:
            current_version = f.read().strip()
        if current_version == MODEL_VERSION:
            return local_path
        else:
            st.info(f"Model version mismatch (v{current_version} → v{MODEL_VERSION}), re-downloading...")
            shutil.rmtree(local_path)
    elif os.path.isdir(local_path):
        # No version file -> assume old cache, delete
        shutil.rmtree(local_path)
    
    # Download fresh
    st.info("🔄 Downloading BERTweet model from Google Drive (individual files)...")
    with st.spinner("Downloading model files (this may take a minute)..."):
        download_model_files(local_path)
    return local_path

# ── Debug: Check file sizes and integrity ────────────────────
def check_files_integrity(model_path):
    """Print file sizes and warn if any file is too small or missing."""
    issues = []
    for filename, expected_bytes in EXPECTED_SIZES.items():
        filepath = os.path.join(model_path, filename)
        if not os.path.exists(filepath):
            issues.append(f"❌ Missing: {filename}")
            continue
        actual_bytes = os.path.getsize(filepath)
        # Allow 10% tolerance
        if actual_bytes < expected_bytes * 0.9:
            issues.append(f"⚠️ {filename} size is {actual_bytes/1e6:.1f} MB (expected ~{expected_bytes/1e6:.1f} MB)")
        else:
            st.write(f"✅ {filename}: {actual_bytes/1e6:.1f} MB")
    if issues:
        for issue in issues:
            st.warning(issue)
        return False
    return True

@st.cache_resource
def load_model(model_path: str):
    """Load tokenizer, model, label info, and calibration temperature with debugging."""
    # Debug: show downloaded file sizes
    st.subheader("📁 Downloaded model files")
    ok = check_files_integrity(model_path)
    if not ok:
        st.error("Some files seem corrupted or incomplete. Please clear cache and re-run.")
    
    # Load tokenizer and model
    tokenizer = AutoTokenizer.from_pretrained(model_path, use_fast=False)
    model = AutoModelForSequenceClassification.from_pretrained(
        model_path, 
        ignore_mismatched_sizes=False   # ensure weights match exactly
    )
    model.eval()
    
    # Display label mapping from model config
    st.write("**Model id2label:**", model.config.id2label)
    st.write("**Expected mapping:**", LABEL_MAP)
    
    # Quick sanity check with a known pro‑climate tweet
    test_tweet = "We must act NOW to save our planet #ClimateAction"
    cleaned = clean_tweet(test_tweet)   # reuse cleaning function
    inputs = tokenizer(cleaned, return_tensors="pt", truncation=True, max_length=128)
    with torch.no_grad():
        logits = model(**inputs).logits.cpu().numpy()[0]
    
    st.write("**Raw logits for test tweet:**")
    for i, lbl in LABEL_MAP.items():
        st.write(f"  {lbl}: {logits[i]:.2f}")
    
    # Expected pattern from fine-tuned model: Pro‑Climate should be highest ( >2.0)
    if logits[2] > logits[1] and logits[2] > logits[0] and logits[2] > logits[3]:
        st.success("✅ Model verification passed! Pro‑Climate has highest logit.")
    else:
        st.error(f"❌ Model verification failed! Pro‑Climate logit ({logits[2]:.2f}) is not the highest. The model may be untrained or wrong weights loaded.")
    
    # Load label info (original mapping from training)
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
    
    device = "cuda" if torch.cuda.is_available() else "cpu"
    model.to(device)
    return tokenizer, model, label_info, temperature, device

# ── Text cleaning (identical to training) ───────────────────
def clean_tweet(text: str) -> str:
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

# =====================================================================
# TABS (full implementations – copy from previous working version)
# =====================================================================
tab_home, tab_single, tab_batch, tab_temporal = st.tabs([
    "🏠 Home", "🎯 Single Tweet", "📁 Batch Upload", "📈 Temporal Dashboard"
])

# --------------------------- HOME TAB ---------------------------------
with tab_home:
    col1, col2 = st.columns([3, 1])
    with col1:
        st.markdown('<p class="big-title">🌍 Climate Pulse</p>', unsafe_allow_html=True)
        st.markdown('<p class="sub-title">Decoding Public Stance on Climate Change — NLP Meets Social Media</p>',
                    unsafe_allow_html=True)
    with col2:
        st.image("https://img.icons8.com/fluency/96/climate-change.png", width=96)
    st.markdown("---")
    st.markdown("### 🎓 About This Project")
    st.markdown("""
    This application was developed as part of **MSDS 453 – Natural Language Processing** at Northwestern University.  
    Our mission: **transform noisy Twitter conversations into actionable insight** on climate change.
    """)
    st.markdown("---")
    st.markdown("### 📊 Data at a Glance")
    dist_data = {"Pro‑Climate": 14415, "News": 6350, "Neutral": 5238, "Skeptic": 2698}
    fig_pie = px.pie(names=list(dist_data.keys()), values=list(dist_data.values()),
                     color=list(dist_data.keys()),
                     color_discrete_map=LABEL_COLORS,
                     title="Training Set Class Distribution")
    st.plotly_chart(fig_pie, use_container_width=True)
    st.markdown("---")
    st.markdown("### 🧬 The Model: Fine‑tuned BERTweet")
    st.markdown("""
    - Pretrained BERTweet (850M tweets)
    - Random Oversampling + Focal Loss
    - Temperature calibration T=0.879
    - Test Macro-F1 = 0.695
    """)

# --------------------------- SINGLE TWEET TAB -------------------------
with tab_single:
    st.subheader("🎯 Classify a Single Tweet")
    user_input = st.text_area("Enter a tweet:", height=100)
    if st.button("Analyze"):
        if user_input.strip():
            res = predict([user_input], tokenizer, model, temperature, device)[0]
            col1, col2 = st.columns(2)
            with col1:
                st.markdown(f"**Prediction:** `{res['label']}`")
                st.metric("Confidence", f"{res['confidence']*100:.1f}%")
                st.caption("Calibrated probabilities:")
                for lbl, prob in res["probs"].items():
                    st.write(f"{lbl}: {prob*100:.1f}%")
            with col2:
                fig, ax = plt.subplots()
                labels = list(LABEL_MAP.values())
                values = [res["probs"][l] for l in labels]
                ax.barh(labels, values, color=[LABEL_COLORS[i] for i in range(4)])
                ax.set_xlim(0, 1)
                st.pyplot(fig)
        else:
            st.warning("Please enter a tweet.")

# --------------------------- BATCH UPLOAD TAB -------------------------
with tab_batch:
    st.subheader("📁 Batch Inference from CSV")
    uploaded_file = st.file_uploader("Upload CSV with a 'tweet' column", type=["csv"])
    if uploaded_file:
        df = pd.read_csv(uploaded_file)
        if "tweet" not in df.columns:
            st.error("CSV must contain a 'tweet' column.")
        else:
            if st.button("Run batch inference"):
                with st.spinner(f"Processing {len(df)} tweets…"):
                    preds = predict(df["tweet"].astype(str).tolist(), tokenizer, model, temperature, device)
                pred_df = pd.DataFrame(preds)
                out_df = pd.concat([df.reset_index(drop=True), pred_df.drop(columns=["text"])], axis=1)
                st.dataframe(out_df.head(20))
                csv = out_df.to_csv(index=False).encode("utf-8")
                st.download_button("📥 Download CSV", csv, "predictions.csv", "text/csv")

# --------------------------- TEMPORAL TAB ----------------------------
with tab_temporal:
    st.subheader("📈 Temporal Sentiment Trends")
    st.caption("Upload CSV with 'tweet' and 'date' columns")
    temporal_file = st.file_uploader("Upload CSV", type=["csv"], key="temporal")
    if temporal_file:
        df = pd.read_csv(temporal_file)
        if not {"tweet", "date"}.issubset(df.columns):
            st.error("CSV must have 'tweet' and 'date' columns.")
        else:
            df["date"] = pd.to_datetime(df["date"])
            with st.spinner("Classifying..."):
                preds = predict(df["tweet"].astype(str).tolist(), tokenizer, model, temperature, device)
            pred_df = pd.DataFrame(preds)
            df = pd.concat([df.reset_index(drop=True), pred_df.drop(columns=["text"])], axis=1)
            df["month"] = df["date"].dt.to_period("M").dt.to_timestamp()
            monthly = df.groupby(["month", "label"]).size().reset_index(name="count")
            fig = px.line(monthly, x="month", y="count", color="label",
                          color_discrete_map=LABEL_COLORS,
                          title="Monthly Tweet Sentiment Counts")
            st.plotly_chart(fig, use_container_width=True)
            with st.expander("Show data"):
                st.dataframe(monthly)

st.markdown("---")
st.caption("Climate Pulse – MSDS 453 NLP Project")
