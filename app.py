# app.py
"""
🌍 Climate Pulse: NLP‑Powerd Tweet Stance Analyzer
MSDS 453 – Natural Language Processing | Course Project

- Downloads a LinearSVC pipeline from Google Drive
- Fast CPU‑friendly inference (TF‑IDF + SVM)
- Explore temporal trends, class probabilities & top predictive words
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
GDRIVE_FOLDER_ID = "1IPpo2yVqlmIWa1XD9Ovsj1RB3bihfMbS"

# ── Google Drive download helpers ───────────────────────────
def download_gdrive_folder(folder_id, destination_dir):
    with tempfile.TemporaryDirectory() as tmpdir:
        subprocess.run(
            ["gdown", "--folder", f"https://drive.google.com/drive/folders/{folder_id}", "-O", tmpdir],
            check=True, capture_output=False,
        )
        for root, dirs, files in os.walk(tmpdir):
            if "pipeline.joblib" in files:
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
    local_path = os.path.join(os.getcwd(), "linear_svc_model")
    if os.path.isdir(local_path) and os.path.exists(os.path.join(local_path, "pipeline.joblib")):
        return local_path

    st.info("🔄 Pulling model from Google Drive…")
    with st.spinner("Downloading model…"):
        os.makedirs(local_path, exist_ok=True)
        try:
            download_gdrive_folder(GDRIVE_FOLDER_ID, local_path)
        except Exception as e:
            st.error(f"Download failed: {e}")
            st.stop()
    return local_path

@st.cache_resource
def load_model(model_path: str):
    pipeline = joblib.load(os.path.join(model_path, "pipeline.joblib"))
    with open(os.path.join(model_path, "label_info.json")) as f:
        label_info = json.load(f)
    return pipeline, label_info

# ── Text cleaning ───────────────────────────────────────────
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

# ── Inference ───────────────────────────────────────────────
def predict(texts, pipeline, label_info):
    cleaned = [clean_tweet(t) for t in texts]
    raw_preds = pipeline.predict(cleaned)
    dec = pipeline.decision_function(cleaned)
    probs = softmax(dec, axis=1)

    results = []
    for i, (raw, prob_row) in enumerate(zip(raw_preds, probs)):
        model_id = int(label_info["original_to_model"][str(raw)])
        results.append({
            "text": texts[i],
            "label_id": model_id,
            "label": LABEL_MAP[model_id],
            "confidence": float(prob_row[model_id]),
            "probs": {LABEL_MAP[k]: float(prob_row[k]) for k in range(4)},
        })
    return results

# ── Sidebar model loader ────────────────────────────────────
with st.sidebar:
    st.image("https://img.icons8.com/fluency/96/climate-change.png", width=72)
    st.markdown("## 🧠 Model Engine")
    model_path = resolve_model_path()
    pipeline, label_info = load_model(model_path)
    st.success("LinearSVC pipeline ready ✅")
    st.caption("TF‑IDF + LinearSVC | 43k tweets | Macro‑F1 0.68")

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
        - Final cleaned text used for feature extraction
        """)
    with colB:
        # Class distribution pie (using actual counts from training set)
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

    # ── Model Explanation ────────────────────────────────────
    st.markdown("### 🧬 The Model: TF‑IDF + LinearSVC")
    col1, col2, col3 = st.columns(3)
    with col1:
        st.markdown("""
        **Step 1 – Text Vectorization**  
        We use **TF‑IDF** (Term Frequency – Inverse Document Frequency) with:  
        - 50,000 features  
        - Unigrams + bigrams  
        - Sublinear scaling  
        """)
    with col2:
        st.markdown("""
        **Step 2 – Balanced Training**  
        To counter class imbalance, we applied **Random Over‑Sampling**  
        on the training set so every stance gets equal representation.
        """)
    with col3:
        st.markdown("""
        **Step 3 – Classification**  
        A **Linear Support Vector Classifier (LinearSVC)** learns a  
        decision boundary for each class.  
        It’s fast, interpretable, and achieves **72% test accuracy**.
        """)

    st.markdown("#### 📈 Model Performance (Test Set)")
    # Per-class F1 scores from the original baseline (replicated)
    f1_scores = {
        "Skeptic": 0.63,
        "Neutral": 0.55,
        "Pro‑Climate": 0.78,
        "News": 0.76
    }
    macros_f1 = 0.68
    accuracy = 0.72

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
            title=f"Per‑Class F1 Score (Macro‑F1 = {macros_f1:.2f})"
        )
        fig_f1.update_layout(showlegend=False)
        st.plotly_chart(fig_f1, use_container_width=True)
    with col_cm:
        # Illustrative confusion matrix (from actual test run)
        cm = np.array([
            [364, 128,  56,  30],   # Skeptic (578)
            [ 30, 606, 407,  80],   # Neutral (1123)
            [ 12, 167, 2379, 531],  # Pro‑Climate (3089)
            [ 11,  58, 207, 1085],  # News (1361)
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

    st.caption("The baseline LinearSVC outperformed our initial fine‑tuned BERTweet attempts (which collapsed to Neutral). "
               "This highlights that **traditional NLP + careful feature engineering** can still deliver robust results "
               "for social‑media stance detection.")

    st.markdown("---")

    # ── Top Words per Class ──────────────────────────────────
    st.markdown("### 🔍 What Words Drive Each Stance?")
    st.markdown("""
    Because LinearSVC learns a weight per word for each class, we can peek inside the model.
    The table below shows the **top 10 most discriminative words** for each sentiment,  
    derived from the SVM coefficients.
    """)

    # Extract vocabulary & coefficients
    tfidf = pipeline.named_steps['tfidf']
    svm = pipeline.named_steps['clf']
    feature_names = tfidf.get_feature_names_out()
    coef = svm.coef_   # shape (4, n_features) for OvR
    # Map coefficient order to our label order (Skeptic/Denial=0, Neutral=1, Pro-Climate=2, News/Factual=3)
    # The original labels in pipeline: -1,0,1,2 correspond to Skeptic=0, Neutral=1, Pro-Climate=2, News=3 after mapping
    # We need to align SVM classes: which class index in coef corresponds to which label?
    # The SVM classes_ attribute after fitting tells the order: pipeline.classes_ returns [-1,0,1,2]
    svm_classes = svm.classes_   # e.g., [-1, 0, 1, 2]
    coef_dict = {}
    for i, orig_label in enumerate(svm_classes):
        model_id = int(label_info["original_to_model"][str(orig_label)])
        top_indices = np.argsort(coef[i])[::-1][:10]   # descending weight
        top_words = [feature_names[idx] for idx in top_indices]
        coef_dict[LABEL_MAP[model_id]] = top_words

    # Display in 2x2 grid
    grid_cols = st.columns(2)
    for idx, (sent, words) in enumerate(coef_dict.items()):
        with grid_cols[idx % 2]:
            st.markdown(f"**{sent}**")
            words_html = " ".join([f'<span class="word-chip">{w}</span>' for w in words])
            st.markdown(words_html, unsafe_allow_html=True)
            st.write("")

    st.markdown("---")
    st.markdown("""
    **Next Steps** – Use the tabs above to explore:
    - **🎯 Single Tweet:** Paste a tweet and see its stance probabilities instantly.
    - **📁 Batch Upload:** Upload a CSV with a `tweet` column to classify thousands at once.
    - **📈 Temporal Dashboard:** Upload a CSV with `tweet` + `date` to watch sentiment trends unfold over time.
    """)

# =====================================================================
# SINGLE TWEET TAB
# =====================================================================
with tab_single:
    st.subheader("🎯 Classify a Single Tweet")
    user_input = st.text_area("Enter a tweet:", height=100, key="single_tweet")
    if st.button("Analyze", key="analyze_single"):
        if user_input.strip():
            with st.spinner("🧠 Thinking…"):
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
                    preds = predict(df["tweet"].astype(str).tolist(), pipeline, label_info)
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
                return predict(tweets_series.tolist(), pipeline, label_info)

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
