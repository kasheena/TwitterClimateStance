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
import tempfile

import numpy as np
import pandas as pd
import streamlit as st
import torch
import matplotlib.pyplot as plt
from transformers import AutoTokenizer, AutoModelForSequenceClassification
from scipy.special import softmax
import plotly.express as px

# ── Page config ──────────────────────────────────────────────────────────────
st.set_page_config(
    page_title="Climate Pulse",
    page_icon="🌿",
    layout="wide",
    initial_sidebar_state="expanded",
)

st.markdown("""
<style>
    .big-title { font-size: 2.8rem !important; font-weight: 700; color: #1D9E75; }
    .sub-title { font-size: 1.2rem; color: #4F4F4F; margin-top: -10px; }
</style>
""", unsafe_allow_html=True)

# ── Constants ─────────────────────────────────────────────────────────────────
GDRIVE_FOLDER_ID = "1p8N1bI6T2yVuc8JAWVXs7Q1YKbjQaybm"
MODEL_VERSION    = "5"   # bump this whenever you upload a new model to Drive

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
DEVICE  = "cuda" if torch.cuda.is_available() else "cpu"

# ── Tweet cleaning (must exactly match training pipeline) ─────────────────────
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

# ── Google Drive download (robust subfolder handling) ─────────────────────────
def find_model_root(search_dir: str) -> str | None:
    """
    Walk search_dir and return the first directory that contains
    both config.json AND model.safetensors (or pytorch_model.bin).
    Returns None if not found.
    """
    for root, dirs, files in os.walk(search_dir):
        has_config = "config.json" in files
        has_weights = "model.safetensors" in files or "pytorch_model.bin" in files
        if has_config and has_weights:
            return root
    return None


def download_gdrive_folder(folder_id: str, destination_dir: str) -> str:
    """
    Download a Google Drive folder with gdown and return the path
    that actually contains the model files (handles subfolder nesting).
    """
    os.makedirs(destination_dir, exist_ok=True)

    with tempfile.TemporaryDirectory() as tmpdir:
        result = subprocess.run(
            [
                "gdown", "--folder",
                f"https://drive.google.com/drive/folders/{folder_id}",
                "-O", tmpdir,
                "--remaining-ok",
            ],
            capture_output=True, text=True,
        )
        st.code(result.stdout[-3000:] if result.stdout else "(no stdout)", language="")
        if result.returncode != 0:
            st.error(f"gdown stderr:\n{result.stderr[-2000:]}")
            raise RuntimeError("gdown download failed")

        # ── Debug: show everything gdown put in tmpdir ──────────────────
        st.markdown("**Files found inside tmpdir after gdown:**")
        all_files = []
        for r, ds, fs in os.walk(tmpdir):
            for f in fs:
                full = os.path.join(r, f)
                rel  = os.path.relpath(full, tmpdir)
                size = os.path.getsize(full)
                all_files.append(f"`{rel}` — {size/1024/1024:.2f} MB")
        st.write("\n".join(all_files) if all_files else "*(empty)*")

        # ── Find wherever config.json + weights landed ───────────────────
        model_root = find_model_root(tmpdir)
        if model_root is None:
            raise RuntimeError(
                "Downloaded folder does not contain config.json + model weights. "
                f"Files found: {all_files}"
            )

        st.success(f"Model root inside download: `{os.path.relpath(model_root, tmpdir)}`")

        # ── Copy everything from model_root → destination_dir ───────────
        for item in os.listdir(model_root):
            src = os.path.join(model_root, item)
            dst = os.path.join(destination_dir, item)
            if os.path.isdir(src):
                if os.path.exists(dst):
                    shutil.rmtree(dst)
                shutil.copytree(src, dst)
            else:
                shutil.copy2(src, dst)

    # Write version stamp
    with open(os.path.join(destination_dir, "version.txt"), "w") as f:
        f.write(MODEL_VERSION)

    return destination_dir


def resolve_model_path() -> str:
    local_path   = os.path.join(os.getcwd(), "bertweet_model")
    version_file = os.path.join(local_path, "version.txt")

    # Check cached version
    if os.path.isdir(local_path):
        cached_ver = ""
        if os.path.exists(version_file):
            with open(version_file) as f:
                cached_ver = f.read().strip()

        if cached_ver == MODEL_VERSION:
            model_root = find_model_root(local_path)
            if model_root:
                st.sidebar.info(f"✅ Using cached model v{MODEL_VERSION}")
                return model_root

        # Stale cache — delete
        st.sidebar.warning("Stale cache detected — re-downloading model...")
        shutil.rmtree(local_path)

    # Fresh download
    st.info("🔄 Downloading BERTweet model from Google Drive...")
    with st.spinner("Downloading (this may take 1–2 minutes on first run)..."):
        download_gdrive_folder(GDRIVE_FOLDER_ID, local_path)

    model_root = find_model_root(local_path)
    if model_root is None:
        st.error("Model files not found after download. Check the debug output above.")
        st.stop()
    return model_root


# ── Model loading with deep diagnostics ──────────────────────────────────────
@st.cache_resource
def load_model(model_path: str):
    st.markdown("---")
    st.markdown("### 🔬 Model Load Diagnostics")

    # 1. Show all files and sizes
    st.markdown("**Files in model directory:**")
    rows = []
    for f in sorted(os.listdir(model_path)):
        fp   = os.path.join(model_path, f)
        size = os.path.getsize(fp) if os.path.isfile(fp) else 0
        rows.append({"file": f, "size_MB": f"{size/1024/1024:.3f}"})
    st.dataframe(rows)

    # 2. Check config.json label mapping
    config_path = os.path.join(model_path, "config.json")
    with open(config_path) as f:
        config = json.load(f)
    st.markdown("**config.json id2label:**")
    st.json(config.get("id2label", "NOT FOUND"))
    st.markdown("**config.json label2id:**")
    st.json(config.get("label2id", "NOT FOUND"))

    # 3. Check calibration
    cal_path = os.path.join(model_path, "calibration.json")
    if os.path.exists(cal_path):
        with open(cal_path) as f:
            calib = json.load(f)
        temperature = calib.get("temperature", 1.0)
        st.markdown(f"**calibration.json:** T = `{temperature}`")
        st.json(calib)
    else:
        temperature = 1.0
        st.warning("⚠️ calibration.json not found — using T=1.0")

    # 4. Load tokenizer
    tokenizer = AutoTokenizer.from_pretrained(model_path, use_fast=False)
    st.success("Tokenizer loaded ✓")

    # 5. Load model
    model = AutoModelForSequenceClassification.from_pretrained(
        model_path, ignore_mismatched_sizes=False
    )
    model.eval()
    model.to(DEVICE)
    st.success(f"Model loaded on {DEVICE.upper()} ✓")
    st.markdown(f"**Model num_labels:** `{model.config.num_labels}`")

    # 6. Probe logits on 4 diagnostic tweets
    st.markdown("**Raw logits on diagnostic tweets (no temperature):**")
    probe_tweets = [
        "Climate change is a complete hoax invented by China",
        "I'm not sure what to think about global warming",
        "We must act NOW to save our planet from climate catastrophe!",
        "New IPCC report warns CO2 levels hit record high",
    ]
    expected = ["Skeptic/Denial", "Neutral", "Pro-Climate", "News/Factual"]

    cleaned = [clean_tweet(t) for t in probe_tweets]
    enc = tokenizer(cleaned, padding=True, truncation=True,
                    max_length=MAX_LEN, return_tensors="pt").to(DEVICE)
    with torch.no_grad():
        raw_logits = model(**enc).logits.cpu().numpy()

    cal_probs  = softmax(raw_logits / temperature, axis=1)
    pred_ids   = np.argmax(cal_probs, axis=1)

    diag_rows = []
    all_pass  = True
    for i, (tweet, exp) in enumerate(zip(probe_tweets, expected)):
        pred = LABEL_MAP[pred_ids[i]]
        conf = cal_probs[i, pred_ids[i]] * 100
        logit_str = " | ".join(
            f"{LABEL_MAP[j]}: {raw_logits[i,j]:.2f}" for j in range(4)
        )
        match = pred == exp
        if not match:
            all_pass = False
        diag_rows.append({
            "tweet":    tweet[:55],
            "expected": exp,
            "predicted": pred,
            "conf_%":   f"{conf:.1f}",
            "match":    "✓" if match else "✗",
            "logits":   logit_str,
        })

    st.dataframe(diag_rows)

    if all_pass:
        st.success("✅ All diagnostic tweets classified correctly!")
    else:
        st.error(
            "❌ Some diagnostic tweets misclassified. "
            "This means the downloaded weights don't match what was trained. "
            "Most likely cause: gdown downloaded the wrong folder, or the Drive folder "
            "contains an untrained/different checkpoint."
        )
        # Show exactly what the model's classifier weights look like
        st.markdown("**Classifier head weights (first row) — should NOT be near-zero if fine-tuned:**")
        clf_w = model.classifier.out_proj.weight.detach().cpu().numpy()
        st.write(clf_w[0])
        w_max = np.abs(clf_w).max()
        if w_max < 0.05:
            st.error(
                f"Max absolute classifier weight = {w_max:.4f} — this is essentially zero. "
                "The model was never fine-tuned or the wrong checkpoint was loaded."
            )
        else:
            st.info(f"Max absolute classifier weight = {w_max:.4f} (looks fine)")

    st.markdown("---")
    return tokenizer, model, temperature


# ── Inference ─────────────────────────────────────────────────────────────────
def predict(texts, tokenizer, model, temperature, batch_size=32):
    cleaned = [clean_tweet(t) for t in texts]
    results = []
    for i in range(0, len(cleaned), batch_size):
        batch_raw     = texts[i: i + batch_size]
        batch_cleaned = cleaned[i: i + batch_size]
        enc = tokenizer(
            batch_cleaned, padding=True, truncation=True,
            max_length=MAX_LEN, return_tensors="pt"
        )
        enc = {k: v.to(DEVICE) for k, v in enc.items()}
        with torch.no_grad():
            logits = model(**enc).logits.cpu().numpy()
        probs    = softmax(logits / temperature, axis=1)
        pred_ids = np.argmax(probs, axis=1)
        for raw, p, prob_row in zip(batch_raw, pred_ids, probs):
            results.append({
                "text":       raw,
                "label_id":   int(p),
                "label":      LABEL_MAP[int(p)],
                "confidence": float(prob_row[p]),
                "probs":      {LABEL_MAP[k]: float(prob_row[k]) for k in range(4)},
            })
    return results


# ── Sidebar ───────────────────────────────────────────────────────────────────
with st.sidebar:
    st.image("https://img.icons8.com/fluency/96/climate-change.png", width=72)
    st.markdown("## 🧠 Model Engine")
    model_path = resolve_model_path()
    tokenizer, model, temperature = load_model(model_path)
    st.success(f"BERTweet model ready ({DEVICE.upper()}) ✅")
    st.caption("Fine-tuned BERTweet + ROS + Focal Loss")
    st.caption(f"Temperature: T = {temperature:.3f}")

# ── Tabs ──────────────────────────────────────────────────────────────────────
tab_home, tab_single, tab_batch, tab_temporal = st.tabs([
    "🏠 Home", "🎯 Single Tweet", "📁 Batch Upload", "📈 Temporal Dashboard"
])

# ── HOME ──────────────────────────────────────────────────────────────────────
with tab_home:
    col1, col2 = st.columns([3, 1])
    with col1:
        st.markdown('<p class="big-title">🌍 Climate Pulse</p>', unsafe_allow_html=True)
        st.markdown(
            '<p class="sub-title">Decoding Public Stance on Climate Change — NLP Meets Social Media</p>',
            unsafe_allow_html=True,
        )
    with col2:
        st.image("https://img.icons8.com/fluency/96/climate-change.png", width=96)
    st.markdown("---")
    st.markdown("### 🎓 About This Project")
    st.markdown("""
    Developed for **MSDS 453 – Natural Language Processing** at Northwestern University.
    We classify tweets into four stances using a fine-tuned BERTweet transformer.
    """)
    st.markdown("---")
    st.markdown("### 📊 Dataset Distribution")
    dist_data = {"Pro-Climate": 20593, "News/Factual": 9072, "Neutral": 7483, "Skeptic/Denial": 3854}
    fig_pie = px.pie(
        names=list(dist_data.keys()), values=list(dist_data.values()),
        color_discrete_sequence=["#1D9E75", "#378ADD", "#888780", "#E24B4A"],
        title="Full Dataset Class Distribution (43,943 tweets)",
    )
    st.plotly_chart(fig_pie, use_container_width=True)
    st.markdown("---")
    st.markdown("""
    ### 🧬 Model Architecture
    - **Base:** vinai/bertweet-base (RoBERTa trained on 850M tweets)
    - **Imbalance fix:** Random Oversampling + Focal Loss (γ=2, ε=0.1)
    - **Calibration:** Temperature scaling on validation set
    """)

# ── SINGLE TWEET ─────────────────────────────────────────────────────────────
with tab_single:
    st.subheader("🎯 Classify a Single Tweet")
    user_input = st.text_area("Enter a tweet:", height=100)
    if st.button("Analyze"):
        if user_input.strip():
            with st.spinner("Classifying..."):
                res = predict([user_input], tokenizer, model, temperature)[0]
            col1, col2 = st.columns(2)
            with col1:
                label_id = res["label_id"]
                color    = LABEL_COLORS[label_id]
                st.markdown(
                    f"<div style='background:{color}22;border-left:5px solid {color};"
                    f"padding:12px;border-radius:8px;'>"
                    f"<b>Prediction:</b> <span style='color:{color};font-size:1.2em'>"
                    f"{res['label']}</span></div>",
                    unsafe_allow_html=True,
                )
                st.metric("Confidence", f"{res['confidence']*100:.1f}%")
                st.caption("Calibrated probabilities (temperature-scaled):")
                for lbl, prob in res["probs"].items():
                    lbl_id = [k for k, v in LABEL_MAP.items() if v == lbl][0]
                    c      = LABEL_COLORS[lbl_id]
                    bar    = "█" * int(prob * 30)
                    st.markdown(
                        f"<span style='color:{c}'>{bar}</span> **{lbl}**: {prob*100:.1f}%",
                        unsafe_allow_html=True,
                    )
            with col2:
                fig, ax = plt.subplots(figsize=(5, 3))
                labels = list(LABEL_MAP.values())
                values = [res["probs"][l] for l in labels]
                colors = [LABEL_COLORS[i] for i in range(4)]
                bars   = ax.barh(labels, values, color=colors)
                ax.bar_label(bars, fmt=lambda x: f"{x*100:.1f}%", padding=3)
                ax.set_xlim(0, 1.15)
                ax.set_xlabel("Probability")
                ax.spines[["top", "right"]].set_visible(False)
                plt.tight_layout()
                st.pyplot(fig)

            # Debug info below result
            with st.expander("🔍 Debug info (raw logits)"):
                enc = tokenizer(
                    [clean_tweet(user_input)], return_tensors="pt",
                    truncation=True, max_length=MAX_LEN
                ).to(DEVICE)
                with torch.no_grad():
                    raw = model(**enc).logits.cpu().numpy()[0]
                for i, lbl in LABEL_MAP.items():
                    st.write(f"{lbl}: logit={raw[i]:.3f}")
                st.write(f"Temperature used: {temperature:.4f}")
        else:
            st.warning("Please enter a tweet.")

# ── BATCH UPLOAD ──────────────────────────────────────────────────────────────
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
                    preds = predict(
                        df["tweet"].astype(str).tolist(), tokenizer, model, temperature
                    )
                pred_df = pd.DataFrame(preds)
                out_df  = pd.concat(
                    [df.reset_index(drop=True), pred_df.drop(columns=["text"])], axis=1
                )
                st.success(f"Done! Processed {len(preds)} tweets.")
                st.dataframe(out_df.head(20))
                csv = out_df.to_csv(index=False).encode("utf-8")
                st.download_button("📥 Download results CSV", csv, "predictions.csv", "text/csv")

                dist = out_df["label"].value_counts().reset_index()
                dist.columns = ["Sentiment", "Count"]
                fig = px.bar(
                    dist, x="Sentiment", y="Count", color="Sentiment",
                    color_discrete_map={v: LABEL_COLORS[k] for k, v in LABEL_MAP.items()},
                )
                st.plotly_chart(fig, use_container_width=True)

# ── TEMPORAL DASHBOARD ────────────────────────────────────────────────────────
with tab_temporal:
    st.subheader("📈 Temporal Sentiment Trends")
    st.caption("Upload a CSV with 'tweet' and 'date' columns")
    temporal_file = st.file_uploader("Upload CSV", type=["csv"], key="temporal")
    if temporal_file:
        df = pd.read_csv(temporal_file)
        if not {"tweet", "date"}.issubset(df.columns):
            st.error("CSV must have 'tweet' and 'date' columns.")
        else:
            df["date"] = pd.to_datetime(df["date"])
            with st.spinner("Classifying..."):
                preds = predict(
                    df["tweet"].astype(str).tolist(), tokenizer, model, temperature
                )
            pred_df = pd.DataFrame(preds)
            df = pd.concat(
                [df.reset_index(drop=True), pred_df.drop(columns=["text"])], axis=1
            )
            df["month"] = df["date"].dt.to_period("M").dt.to_timestamp()
            monthly = df.groupby(["month", "label"]).size().reset_index(name="count")
            fig = px.line(
                monthly, x="month", y="count", color="label",
                color_discrete_map={v: LABEL_COLORS[k] for k, v in LABEL_MAP.items()},
                title="Monthly Tweet Sentiment Counts",
            )
            fig.update_layout(xaxis_title="Month", yaxis_title="Number of tweets")
            st.plotly_chart(fig, use_container_width=True)
            with st.expander("Show aggregated data"):
                st.dataframe(monthly)

st.markdown("---")
st.caption("Climate Pulse – MSDS 453 NLP Project · Northwestern University")
