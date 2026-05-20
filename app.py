import streamlit as st
import torch
import numpy as np
import pandas as pd
from transformers import AutoTokenizer, AutoModelForSequenceClassification
from pathlib import Path

# -------------------- CONFIG --------------------
st.set_page_config(
    page_title="Climate Stance Classifier",
    page_icon="🌍",
    layout="wide",
    initial_sidebar_state="expanded"
)

MODEL_NAME = "kasheena123/twitter-roberta-climate"
LABELS = ["Denial / Skeptic", "Neutral", "Pro-Climate", "News / Info"]
LABEL_COLORS = ["#d00000", "#6c757d", "#2d6a4f", "#1d4ed8"]

EXAMPLES = [
    "We must act NOW to save our planet #ClimateAction",
    "climategate proves the data is manipulated",
    "UN releases latest climate report today",
    "The weather feels hotter this year"
]

# -------------------- HELPERS --------------------
@st.cache_resource
def load_model(model_name: str):
    tokenizer = AutoTokenizer.from_pretrained(model_name)
    model = AutoModelForSequenceClassification.from_pretrained(model_name)
    model.eval()
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model.to(device)
    return tokenizer, model, device

def predict_tweet(text, tokenizer, model, device):
    if not text or not text.strip():
        return None

    inputs = tokenizer(
        text,
        return_tensors="pt",
        truncation=True,
        padding=True,
        max_length=128
    )
    inputs = {k: v.to(device) for k, v in inputs.items()}

    with torch.no_grad():
        outputs = model(**inputs)
        probs = torch.softmax(outputs.logits, dim=1).squeeze(0).cpu().numpy()

    pred_idx = int(np.argmax(probs))
    return pred_idx, probs

def apply_styles():
    st.markdown(
        """
        <style>
        .stApp {
            background: linear-gradient(180deg, #f8fbf8 0%, #eef6ef 100%);
        }
        h1, h2, h3 {
            color: #123524;
        }
        .hero-card {
            background: white;
            border: 1px solid #dfe9e1;
            padding: 1.4rem;
            border-radius: 18px;
            box-shadow: 0 4px 18px rgba(0,0,0,0.05);
        }
        .metric-card {
            background: white;
            border-radius: 14px;
            padding: 1rem;
            border: 1px solid #e5ece6;
            box-shadow: 0 2px 10px rgba(0,0,0,0.04);
        }
        .stButton > button {
            background: #1b4332;
            color: white;
            border-radius: 10px;
            padding: 0.55rem 1rem;
            border: none;
            font-weight: 600;
        }
        .stButton > button:hover {
            background: #2d6a4f;
            color: white;
        }
        div[data-testid="stSidebar"] {
            background: #eaf4ea;
        }
        </style>
        """,
        unsafe_allow_html=True
    )

# -------------------- LOAD --------------------
apply_styles()
tokenizer, model, device = load_model(MODEL_NAME)

# -------------------- SIDEBAR --------------------
with st.sidebar:
    st.title("🌍 Climate NLP")
    st.caption("Twitter-RoBERTa stance classifier")
    page = st.radio(
        "Navigation",
        ["Home", "EDA Overview", "Classifier", "About"],
        index=0
    )
    st.markdown("---")
    st.markdown(f"**Device:** `{device.type.upper()}`")
    st.markdown("**Model:** Twitter-RoBERTa")
    st.markdown("**Classes:** 4")

# -------------------- HOME --------------------
if page == "Home":
    col1, col2 = st.columns([1.25, 0.85], gap="large")

    with col1:
        st.markdown(
            """
            <div class="hero-card">
                <h1>Climate Tweet Stance Classifier</h1>
                <p>
                A deep learning NLP system for classifying climate-related tweets into
                <b>Denial / Skeptic</b>, <b>Neutral</b>, <b>Pro-Climate</b>, and <b>News / Info</b>.
                </p>
                <p>
                This project combines transformer-based language modeling, imbalance handling,
                and calibrated probabilities to support reliable social media stance analysis.
                </p>
            </div>
            """,
            unsafe_allow_html=True
        )

        st.write("")
        m1, m2, m3 = st.columns(3)
        with m1:
            st.metric("Architecture", "Twitter-RoBERTa")
        with m2:
            st.metric("Training Strategy", "ROS + Focal Loss")
        with m3:
            st.metric("Best Test Macro-F1", "0.736")

        st.write("")
        st.markdown("### Project Objective")
        st.write(
            "The goal is to detect climate stance in noisy tweet text, where opinion, news reporting, "
            "and skepticism often overlap. The app is designed to be useful for research demos, "
            "class presentations, and quick qualitative inspection of model behavior."
        )

    with col2:
        st.markdown("### What the model learns")
        st.info("Denial / Skeptic: rejects or questions climate science.")
        st.success("Pro-Climate: supports climate action or acknowledges the problem.")
        st.warning("Neutral: uncertain, non-committal, or descriptive without clear stance.")
        st.info("News / Info: factual reporting or citation of events/data.")

# -------------------- EDA --------------------
elif page == "EDA Overview":
    st.title("Dataset and EDA Highlights")

    left, right = st.columns(2, gap="large")

    with left:
        st.markdown("### Class balance")
        class_df = pd.DataFrame({
            "Class": ["Pro-Climate", "News / Info", "Neutral", "Denial / Skeptic"],
            "Approx share": [50, 22, 18, 10]
        })
        st.dataframe(class_df, use_container_width=True, hide_index=True)

        st.markdown("### Data processing choices")
        st.write(
            "- Removed URLs, mentions, and RT markers.\n"
            "- Converted hashtags into plain text tokens.\n"
            "- Dropped empty tweets after cleaning.\n"
            "- Used stratified splitting for fair evaluation."
        )

    with right:
        st.markdown("### Example tweet types")
        st.success("Pro-Climate: We must reduce emissions immediately.")
        st.error("Denial: Climate change is a hoax.")
        st.info("News: UN releases a new climate report.")
        st.warning("Neutral: The weather has been strange lately.")

        st.markdown("### Why this ontology matters")
        st.write(
            "Separating News / Info from Pro-Climate reduces label noise. "
            "A tweet can discuss climate facts without expressing activism or skepticism, "
            "so the ontology supports cleaner annotation and more interpretable predictions."
        )

# -------------------- CLASSIFIER --------------------
elif page == "Classifier":
    st.title("Single Tweet Classification")
    st.caption("Enter a tweet below or try a sample example.")

    top_left, top_right = st.columns([1.1, 0.9], gap="large")

    with top_left:
        st.markdown("### Try an example")
        ex_cols = st.columns(2)
        for i, ex in enumerate(EXAMPLES):
            if ex_cols[i % 2].button(f"Example {i+1}", use_container_width=True):
                st.session_state["tweet_text"] = ex

        tweet = st.text_area(
            "Tweet text",
            value=st.session_state.get("tweet_text", ""),
            height=140,
            placeholder="Type or paste a tweet here..."
        )

        predict_btn = st.button("Classify Tweet", type="primary", use_container_width=True)

    with top_right:
        st.markdown("### Model notes")
        st.markdown(
            """
            - Transformer fine-tuned on climate tweets.
            - Calibration applied using temperature scaling.
            - Better at short noisy social media text than TF-IDF baseline.
            """
        )
        st.markdown("### Example classes")
        for label, color in zip(LABELS, LABEL_COLORS):
            st.markdown(f"- <span style='color:{color}; font-weight:700'>{label}</span>", unsafe_allow_html=True)

    if predict_btn:
        result = predict_tweet(tweet, tokenizer, model, device)

        if result is None:
            st.warning("Please enter a tweet before classifying.")
        else:
            pred_idx, probs = result
            pred_label = LABELS[pred_idx]

            st.markdown("### Prediction")
            st.success(f"Predicted class: **{pred_label}**")

            prob_df = pd.DataFrame({
                "Class": LABELS,
                "Probability": probs
            }).sort_values("Probability", ascending=False)

            st.markdown("### Class probabilities")
            for _, row in prob_df.iterrows():
                st.write(f"{row['Class']}: {row['Probability']:.3f}")
                st.progress(float(row["Probability"]))

            st.markdown("### Confidence summary")
            st.metric("Top class confidence", f"{probs[pred_idx]*100:.1f}%")

# -------------------- ABOUT --------------------
else:
    st.title("About this project")
    st.write(
        "This app demonstrates a climate stance detection pipeline for social media. "
        "It combines a robust transformer model with practical deployment design, including "
        "resource caching, interactive navigation, and a clean visual interface."
    )
    st.write(
        "The same framework can be adapted to misinformation detection, political stance analysis, "
        "public health monitoring, or any short-text classification problem where class imbalance "
        "and noisy language are major challenges."
    )
