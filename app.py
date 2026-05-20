import streamlit as st
import torch
import numpy as np
from transformers import AutoTokenizer, AutoModelForSequenceClassification

# -------------------- CONFIG --------------------
st.set_page_config(
    page_title="Climate Tweet Sentiment Classifier",
    page_icon="🌍",
    layout="wide"
)

MODEL_NAME = "kasheena123/twitter-roberta-climate"
LABELS = ["Denial / Skeptic", "Neutral", "Pro-Climate", "News / Info"]

@st.cache_resource
def load_model():
    tokenizer = AutoTokenizer.from_pretrained(MODEL_NAME)
    model = AutoModelForSequenceClassification.from_pretrained(MODEL_NAME)
    return tokenizer, model

tokenizer, model = load_model()

# -------------------- STYLES --------------------
st.markdown("""
<style>
body {
    background-color: #f4f9f4;
}
h1, h2, h3 {
    color: #1b4332;
}
.stButton>button {
    background-color: #2d6a4f;
    color: white;
    border-radius: 8px;
    padding: 0.5em 1em;
}
</style>
""", unsafe_allow_html=True)

# -------------------- SIDEBAR --------------------
page = st.sidebar.radio(
    "Navigation",
    ["🏠 Home", "📊 EDA Overview", "🧠 Classifier"]
)

# -------------------- HOME PAGE --------------------
if page == "🏠 Home":
    st.title("🌍 Climate Tweet Sentiment Classifier")

    st.markdown("""
    ### Project Overview
    This project uses a fine-tuned **RoBERTa Transformer model** to classify climate-related tweets into four stance categories:

    - ❌ Climate Denial / Skepticism
    - ⚪ Neutral
    - 🌱 Pro-Climate Activism
    - 📰 News / Informational

    The objective is to understand **public stance** on climate change from social media text using Deep Learning.

    ### Model Details
    - Base Model: `twitter-roberta-base`
    - Fine-tuned on climate stance dataset
    - 4-class classification
    - Deployed using Streamlit
    """)

# -------------------- EDA PAGE --------------------
elif page == "📊 EDA Overview":
    st.title("📊 Dataset & EDA Highlights")

    st.markdown("""
    ### Class Distribution (Training Data Insight)

    | Class | Description | Approx % |
    |------|-------------|----------|
    | 0 | Denial / Skeptic | 28% |
    | 1 | Neutral | 18% |
    | 2 | Pro-Climate | 42% |
    | 3 | News / Info | 12% |

    ### Example Tweets
    """)

    st.success("**Pro-Climate:** We must reduce emissions immediately to save Earth!")
    st.error("**Denial:** Climate change is a hoax created for political gain.")
    st.info("**News:** UN releases new climate change impact report.")
    st.warning("**Neutral:** The weather has been strange lately.")

# -------------------- CLASSIFIER PAGE --------------------
elif page == "🧠 Classifier":
    st.title("🧠 Single Tweet Classification")

    examples = [
        "We must act NOW to save our planet #ClimateAction",
        "climategate proves the data is manipulated",
        "UN releases latest climate report today",
        "The weather feels hotter this year"
    ]

    cols = st.columns(len(examples))
    for i, ex in enumerate(examples):
        if cols[i].button(f"Example {i+1}"):
            st.session_state.tweet = ex

    tweet = st.text_area(
        "Enter a tweet",
        value=st.session_state.get("tweet", ""),
        height=120
    )

    if st.button("Classify Tweet"):
        inputs = tokenizer(tweet, return_tensors="pt", truncation=True)
        with torch.no_grad():
            outputs = model(**inputs)
            probs = torch.softmax(outputs.logits, dim=1).numpy()

        pred = np.argmax(probs)
        st.subheader(f"Predicted Class: **{LABELS[pred]}**")

        st.markdown("### Probabilities")
        for i, label in enumerate(LABELS):
            st.write(f"{label}: {probs[0][i]:.3f}")
