# app.py
"""
🌍 Climate Pulse: NLP-Powered Tweet Stance Analyzer
MSDS 453 – Natural Language Processing | Northwestern University

Model: cardiffnlp/twitter-roberta-base-sentiment-latest
       fine-tuned on 41k climate tweets (ROS + Focal Loss)

SETUP:
  1. Open your Drive folder: twitter_roberta_climate
  2. Right-click each file → "Get link"
     URL: https://drive.google.com/file/d/FILE_ID/view  ← copy FILE_ID
  3. Paste IDs into MODEL_FILES below
  4. Make each file public: right-click → Share → "Anyone with the link" → Viewer
"""

import os, re, json, subprocess, shutil
import numpy as np
import pandas as pd
import streamlit as st
import torch
import matplotlib.pyplot as plt
from transformers import AutoTokenizer, AutoModelForSequenceClassification
from scipy.special import softmax
import plotly.express as px

# ── Page config ───────────────────────────────────────────────────────────────
st.set_page_config(page_title="Climate Pulse", page_icon="🌿",
                   layout="wide", initial_sidebar_state="expanded")
st.markdown("""<style>
.big-title{font-size:2.8rem!important;font-weight:700;color:#1D9E75}
.sub-title{font-size:1.2rem;color:#4F4F4F;margin-top:-10px}
</style>""", unsafe_allow_html=True)

# ═════════════════════════════════════════════════════════════════════════════
#  STEP 1 — Paste file IDs from your twitter_roberta_climate Drive folder
#
#  Files saved by the training script:
#    config.json, model.safetensors, tokenizer_config.json,
#    tokenizer.json, vocab.json, merges.txt,
#    special_tokens_map.json, calibration.json, label_info.json
#
#  NOTE: Twitter-RoBERTa uses vocab.json/merges.txt, NOT vocab.txt/bpe.codes
# ═════════════════════════════════════════════════════════════════════════════
MODEL_FILES = {
    "config.json":            "1Mo5nLO0gwIrB0ph8DkfNcoOrzcWIpzJd",
    "model.safetensors":      "1P30sHMbC5FEQaW6gwSIlKHw9H7oaDXN1",
    "tokenizer_config.json":  "1llQJd9Fs2pHJZzhNwwaregCTBF2eQ2Tk",
    "tokenizer.json":         "1oIVw_fgSTazuGgc5JD6ovVxOxGlurM9c",
    "vocab.json":             "REPLACE_ME",
    "merges.txt":             "REPLACE_ME",
    "special_tokens_map.json":"REPLACE_ME",
    "calibration.json":       "1WkuI5JHj6fNrJuRCOorQUwEIt73qhipW",
    "label_info.json":        "1u0noNzZU9dI0k01o_Z0jKEs3va-1X6ro",
}
# ─────────────────────────────────────────────────────────────────────────────
MODEL_VERSION = "8"   # bump whenever you upload a new model to Drive

LABEL_MAP    = {0: "Skeptic/Denial", 1: "Neutral", 2: "Pro-Climate", 3: "News/Factual"}
LABEL_COLORS = {0: "#E24B4A",        1: "#888780", 2: "#1D9E75",     3: "#378ADD"}
MAX_LEN      = 128
DEVICE       = "cuda" if torch.cuda.is_available() else "cpu"

# ── Tweet cleaning — matches training pipeline ────────────────────────────────
def clean_tweet(text: str) -> str:
    text = str(text)
    text = re.sub(r'https?://\S+|@\w+|\bRT\b', '', text)
    text = re.sub(r'#(\w+)', r'\1', text)
    text = text.encode('ascii', 'ignore').decode()
    return re.sub(r'\s+', ' ', text).strip().lower()

# ── gdown per-file download ───────────────────────────────────────────────────
def _gdown_file(file_id: str, dest_path: str, label: str = "") -> bool:
    result = subprocess.run(
        ["gdown", f"https://drive.google.com/uc?id={file_id}",
         "-O", dest_path, "--quiet"],
        capture_output=True, text=True,
    )
    if result.returncode != 0:
        st.error(f"gdown failed for `{label}`: {result.stderr[-300:]}")
        return False
    size = os.path.getsize(dest_path) if os.path.exists(dest_path) else 0
    if size < 10:   # anything under 10 bytes is Drive's error HTML
        st.error(
            f"`{label}` downloaded as {size} bytes — file not publicly shared. "
            "Right-click → Share → 'Anyone with the link' → Viewer."
        )
        os.remove(dest_path)
        return False
    return True


def _find_model_root(d: str):
    for root, _, files in os.walk(d):
        if "config.json" in files and (
            "model.safetensors" in files or "pytorch_model.bin" in files
        ):
            return root
    return None


def download_model(dest_dir: str):
    os.makedirs(dest_dir, exist_ok=True)
    ids_ready = all(v != "REPLACE_ME" for v in MODEL_FILES.values())

    if not ids_ready:
        st.error(
            "MODEL_FILES IDs are not filled in. "
            "Open app.py and paste the Google Drive file IDs."
        )
        st.stop()

    bar    = st.progress(0)
    status = st.empty()
    items  = list(MODEL_FILES.items())
    failed = []

    for i, (fname, fid) in enumerate(items):
        status.text(f"⬇ {fname} …")
        ok = _gdown_file(fid, os.path.join(dest_dir, fname), label=fname)
        if not ok:
            failed.append(fname)
        else:
            mb = os.path.getsize(os.path.join(dest_dir, fname)) / 1e6
            status.text(f"✓ {fname}  ({mb:.2f} MB)")
        bar.progress((i + 1) / len(items))

    bar.empty()
    status.empty()

    if failed:
        st.error(
            f"Failed to download: {failed}\n\n"
            "Checklist:\n"
            "1. Each file shared as 'Anyone with the link' in Drive\n"
            "2. File ID copied correctly (the part between /d/ and /view in the URL)\n"
            "3. Files are from the `twitter_roberta_climate` folder, NOT the old BERTweet folder"
        )
        st.stop()

    with open(os.path.join(dest_dir, "version.txt"), "w") as f:
        f.write(MODEL_VERSION)


def resolve_model_path() -> str:
    local    = os.path.join(os.getcwd(), "roberta_model")
    ver_file = os.path.join(local, "version.txt")

    if os.path.isdir(local):
        cached = open(ver_file).read().strip() if os.path.exists(ver_file) else ""
        if cached == MODEL_VERSION:
            root = _find_model_root(local)
            if root:
                st.sidebar.info(f"✅ Cached model v{MODEL_VERSION}")
                return root
        st.sidebar.warning("Stale cache — re-downloading …")
        shutil.rmtree(local)

    st.info("🔄 Downloading Twitter-RoBERTa model from Google Drive …")
    with st.spinner("Downloading model files (~500 MB, first run only) …"):
        download_model(local)

    root = _find_model_root(local)
    if root is None:
        st.error("Model files missing after download. See errors above.")
        st.stop()
    return root


# ── Model loading with diagnostics ───────────────────────────────────────────
@st.cache_resource
def load_model(model_path: str):
    st.markdown("---")
    st.markdown("### 🔬 Model Load Diagnostics")

    # File sizes
    rows = [{"file": f, "size_MB": round(os.path.getsize(os.path.join(model_path, f)) / 1e6, 3)}
            for f in sorted(os.listdir(model_path))
            if os.path.isfile(os.path.join(model_path, f))]
    st.dataframe(rows)

    # config label map
    with open(os.path.join(model_path, "config.json")) as f:
        cfg = json.load(f)
    st.json({"id2label": cfg.get("id2label"), "num_labels": cfg.get("num_labels")})

    # calibration
    cal_path    = os.path.join(model_path, "calibration.json")
    temperature = 1.0
    if os.path.exists(cal_path):
        with open(cal_path) as f:
            cal = json.load(f)
        temperature = cal.get("temperature", 1.0)
        st.write(f"**Temperature:** `{temperature:.4f}`")
    else:
        st.warning("calibration.json missing — T=1.0")

    # load
    tokenizer = AutoTokenizer.from_pretrained(model_path)
    model     = AutoModelForSequenceClassification.from_pretrained(
        model_path, ignore_mismatched_sizes=False
    )
    model.eval().to(DEVICE)
    st.success(f"Model on {DEVICE.upper()} ✓  |  num_labels={model.config.num_labels}")

    # classifier weight check
    clf_max = float(model.classifier.out_proj.weight.detach().abs().max())
    if clf_max < 0.05:
        st.error(
            f"❌ Classifier weights near-zero ({clf_max:.4f}) — model not fine-tuned. "
            "Wrong file IDs or files not publicly shared."
        )
    else:
        st.success(f"✅ Classifier weights healthy (max={clf_max:.4f})")

    # probe
    probes = [
        ("Climate change is a hoax invented by China",        "Skeptic/Denial"),
        ("I'm not sure what to think about global warming",   "Neutral"),
        ("We must act NOW to save our planet #ClimateAction", "Pro-Climate"),
        ("New IPCC report: CO2 levels hit record high",       "News/Factual"),
    ]
    tweets_p, expected_p = zip(*probes)
    enc = tokenizer([clean_tweet(t) for t in tweets_p],
                    padding=True, truncation=True,
                    max_length=MAX_LEN, return_tensors="pt").to(DEVICE)
    with torch.no_grad():
        raw = model(**enc).logits.cpu().numpy()
    cal_p = softmax(raw / temperature, axis=1)
    pids  = np.argmax(cal_p, axis=1)

    diag, all_ok = [], True
    for i, (tw, exp) in enumerate(zip(tweets_p, expected_p)):
        pred = LABEL_MAP[pids[i]]
        ok   = pred == exp
        if not ok: all_ok = False
        diag.append({
            "tweet": tw[:48], "expected": exp, "predicted": pred,
            "conf_%": f"{cal_p[i,pids[i]]*100:.1f}", "ok": "✓" if ok else "✗",
            "logits": " | ".join(f"{LABEL_MAP[j]}:{raw[i,j]:.2f}" for j in range(4)),
        })
    st.dataframe(diag)
    if all_ok:
        st.success("✅ All probe tweets correct!")
    else:
        st.error("❌ Probe failed — check file IDs and Drive sharing settings.")

    st.markdown("---")
    return tokenizer, model, temperature


# ── Inference ─────────────────────────────────────────────────────────────────
def predict(texts, tokenizer, model, temperature, batch_size=32):
    results = []
    for i in range(0, len(texts), batch_size):
        batch = texts[i: i + batch_size]
        enc   = tokenizer(
            [clean_tweet(t) for t in batch],
            padding=True, truncation=True,
            max_length=MAX_LEN, return_tensors="pt",
        )
        enc = {k: v.to(DEVICE) for k, v in enc.items()}
        with torch.no_grad():
            logits = model(**enc).logits.cpu().numpy()
        probs = softmax(logits / temperature, axis=1)
        pids  = np.argmax(probs, axis=1)
        for raw_t, p, prob_row in zip(batch, pids, probs):
            results.append({
                "text":       raw_t,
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
    st.success(f"Twitter-RoBERTa ready ({DEVICE.upper()}) ✅")
    st.caption("cardiffnlp/twitter-roberta-base · ROS + Focal Loss")
    st.caption(f"T = {temperature:.3f}  |  Test Macro-F1 = 0.736")

# ── Tabs ──────────────────────────────────────────────────────────────────────
tab_home, tab_single, tab_batch, tab_temporal = st.tabs(
    ["🏠 Home", "🎯 Single Tweet", "📁 Batch Upload", "📈 Temporal Dashboard"]
)

# HOME ────────────────────────────────────────────────────────────────────────
with tab_home:
    c1, c2 = st.columns([3, 1])
    with c1:
        st.markdown('<p class="big-title">🌍 Climate Pulse</p>', unsafe_allow_html=True)
        st.markdown(
            '<p class="sub-title">Decoding Public Stance on Climate Change — NLP Meets Social Media</p>',
            unsafe_allow_html=True)
    with c2:
        st.image("https://img.icons8.com/fluency/96/climate-change.png", width=96)
    st.markdown("---")
    st.markdown("### 🎓 About This Project")
    st.markdown(
        "Developed for **MSDS 453 – Natural Language Processing** at Northwestern University.  \n"
        "Classifies tweets into four climate change stances using a fine-tuned transformer."
    )
    st.markdown("---")
    dist = {"Pro-Climate": 20593, "News/Factual": 9072, "Neutral": 7483, "Skeptic/Denial": 3854}
    fig  = px.pie(
        names=list(dist.keys()), values=list(dist.values()),
        color_discrete_sequence=["#1D9E75", "#378ADD", "#888780", "#E24B4A"],
        title="Full Dataset Class Distribution (41,002 tweets)",
    )
    st.plotly_chart(fig, use_container_width=True)
    st.markdown("---")
    st.markdown("""### 🧬 Model Pipeline
- **Base model:** `cardiffnlp/twitter-roberta-base-sentiment-latest`  
  (RoBERTa pre-trained on 124M tweets with sentiment supervision)
- **Imbalance fix:** Random Oversampling to 14,415 samples/class + Focal Loss (γ=2, ε=0.1)
- **Calibration:** Temperature scaling (T=1.354) on held-out validation set
- **Performance:** Test Macro-F1 = **0.736** | Accuracy = **76%**

| Class | Precision | Recall | F1 |
|---|---|---|---|
| Skeptic/Denial | 0.70 | 0.71 | 0.70 |
| Neutral | 0.60 | 0.66 | 0.63 |
| Pro-Climate | 0.86 | 0.75 | 0.80 |
| News/Factual | 0.74 | 0.90 | 0.81 |
""")

# SINGLE TWEET ────────────────────────────────────────────────────────────────
with tab_single:
    st.subheader("🎯 Classify a Single Tweet")
    user_input = st.text_area("Enter a tweet:", height=100,
                               placeholder="e.g. We must act NOW on climate change! #ClimateAction")
    if st.button("Analyze", type="primary"):
        if user_input.strip():
            with st.spinner("Classifying …"):
                res = predict([user_input], tokenizer, model, temperature)[0]
            c1, c2 = st.columns(2)
            with c1:
                lid = res["label_id"]
                col = LABEL_COLORS[lid]
                st.markdown(
                    f"<div style='background:{col}22;border-left:5px solid {col};"
                    f"padding:14px;border-radius:8px;margin-bottom:12px'>"
                    f"<b style='font-size:1.1em'>Prediction:</b><br>"
                    f"<span style='color:{col};font-size:1.5em;font-weight:700'>"
                    f"{res['label']}</span></div>",
                    unsafe_allow_html=True)
                st.metric("Confidence", f"{res['confidence']*100:.1f}%")
                st.caption("Calibrated probabilities:")
                for lbl, prob in res["probs"].items():
                    li  = [k for k, v in LABEL_MAP.items() if v == lbl][0]
                    c   = LABEL_COLORS[li]
                    bar = "█" * int(prob * 28)
                    st.markdown(
                        f"<span style='color:{c}'>{bar}</span>"
                        f" **{lbl}**: {prob*100:.1f}%",
                        unsafe_allow_html=True)
            with c2:
                fig, ax = plt.subplots(figsize=(5, 3))
                labels = list(LABEL_MAP.values())
                vals   = [res["probs"][l] for l in labels]
                bars   = ax.barh(labels, vals, color=[LABEL_COLORS[i] for i in range(4)])
                ax.bar_label(bars, fmt=lambda x: f"{x*100:.1f}%", padding=3)
                ax.set_xlim(0, 1.15)
                ax.set_xlabel("Probability")
                ax.spines[["top", "right"]].set_visible(False)
                plt.tight_layout()
                st.pyplot(fig)
            with st.expander("🔍 Debug — raw logits"):
                enc2 = tokenizer([clean_tweet(user_input)], return_tensors="pt",
                                  truncation=True, max_length=MAX_LEN).to(DEVICE)
                with torch.no_grad():
                    raw2 = model(**enc2).logits.cpu().numpy()[0]
                for i, lbl in LABEL_MAP.items():
                    st.write(f"{lbl}: {raw2[i]:.4f}")
                st.write(f"Temperature: {temperature:.4f}")
                st.write(f"Cleaned input: `{clean_tweet(user_input)}`")
        else:
            st.warning("Please enter a tweet.")

# BATCH ───────────────────────────────────────────────────────────────────────
with tab_batch:
    st.subheader("📁 Batch Inference from CSV")
    st.caption("CSV must have a `tweet` column. Optional: any other columns are preserved.")
    up = st.file_uploader("Upload CSV", type=["csv"])
    if up:
        df = pd.read_csv(up)
        if "tweet" not in df.columns:
            st.error("CSV must contain a 'tweet' column.")
        else:
            st.write(f"Loaded **{len(df):,}** rows. Preview:")
            st.dataframe(df.head(3))
            if st.button("Run batch inference", type="primary"):
                with st.spinner(f"Classifying {len(df):,} tweets …"):
                    preds   = predict(df["tweet"].astype(str).tolist(),
                                      tokenizer, model, temperature)
                pred_df = pd.DataFrame(preds)
                out_df  = pd.concat(
                    [df.reset_index(drop=True), pred_df.drop(columns=["text"])], axis=1
                )
                st.success(f"✅ Done — {len(preds):,} tweets classified.")
                st.dataframe(out_df.head(20))
                st.download_button(
                    "📥 Download predictions CSV",
                    out_df.to_csv(index=False).encode(), "predictions.csv", "text/csv",
                )
                dist2 = out_df["label"].value_counts().reset_index()
                dist2.columns = ["Sentiment", "Count"]
                fig2 = px.bar(
                    dist2, x="Sentiment", y="Count", color="Sentiment",
                    color_discrete_map={v: LABEL_COLORS[k] for k, v in LABEL_MAP.items()},
                    title="Sentiment Distribution in Uploaded Data",
                )
                st.plotly_chart(fig2, use_container_width=True)

# TEMPORAL ────────────────────────────────────────────────────────────────────
with tab_temporal:
    st.subheader("📈 Temporal Sentiment Trends")
    st.caption("Upload a CSV with `tweet` and `date` columns to see monthly sentiment shifts.")
    tf = st.file_uploader("Upload CSV", type=["csv"], key="temporal")
    if tf:
        df = pd.read_csv(tf)
        if not {"tweet", "date"}.issubset(df.columns):
            st.error("CSV must have 'tweet' and 'date' columns.")
        else:
            df["date"] = pd.to_datetime(df["date"], errors="coerce")
            df = df.dropna(subset=["date"])
            with st.spinner(f"Classifying {len(df):,} tweets …"):
                preds = predict(df["tweet"].astype(str).tolist(),
                                tokenizer, model, temperature)
            pred_df = pd.DataFrame(preds)
            df = pd.concat(
                [df.reset_index(drop=True), pred_df.drop(columns=["text"])], axis=1
            )
            df["month"] = df["date"].dt.to_period("M").dt.to_timestamp()
            monthly = df.groupby(["month", "label"]).size().reset_index(name="count")
            fig3 = px.line(
                monthly, x="month", y="count", color="label",
                color_discrete_map={v: LABEL_COLORS[k] for k, v in LABEL_MAP.items()},
                title="Monthly Tweet Sentiment Counts",
                markers=True,
            )
            fig3.update_layout(xaxis_title="Month", yaxis_title="Number of tweets",
                               legend_title="Stance")
            st.plotly_chart(fig3, use_container_width=True)
            pct = (df.groupby(["month","label"]).size()
                     .unstack(fill_value=0)
                     .apply(lambda r: r/r.sum()*100, axis=1)
                     .reset_index())
            fig4 = px.area(pct.melt(id_vars="month", var_name="label", value_name="pct"),
                           x="month", y="pct", color="label",
                           color_discrete_map={v: LABEL_COLORS[k] for k, v in LABEL_MAP.items()},
                           title="Monthly Sentiment Share (%)")
            st.plotly_chart(fig4, use_container_width=True)
            with st.expander("Show aggregated data"):
                st.dataframe(monthly)

st.markdown("---")
st.caption("Climate Pulse – MSDS 453 NLP Project · Northwestern University")
Output

Done
