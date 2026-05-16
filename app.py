# app.py
"""
🌍 Climate Pulse: NLP‑Powered Tweet Stance Analyzer
MSDS 453 – Natural Language Processing | Course Project

HOW TO SET UP MODEL FILE IDs:
  1. Open your Drive folder: https://drive.google.com/drive/folders/1p8N1bI6T2yVuc8JAWVXs7Q1YKbjQaybm
  2. Right-click each file → "Get link" → copy the ID from the URL
     e.g. https://drive.google.com/file/d/1AbCdEfGhIj.../view  →  ID = 1AbCdEfGhIj...
  3. Paste each ID into MODEL_FILES below
"""

import os, re, json, subprocess, shutil, tempfile, requests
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
st.markdown("""
<style>
.big-title{font-size:2.8rem!important;font-weight:700;color:#1D9E75}
.sub-title{font-size:1.2rem;color:#4F4F4F;margin-top:-10px}
</style>""", unsafe_allow_html=True)

# ── Constants ─────────────────────────────────────────────────────────────────
GDRIVE_FOLDER_ID = "1p8N1bI6T2yVuc8JAWVXs7Q1YKbjQaybm"
MODEL_VERSION    = "6"   # bump whenever you upload a new model

# ── FILL THESE IN (right-click each file in Drive → Get link → copy ID) ───────
MODEL_FILES = {
    "config.json":           "REPLACE_ME",
    "model.safetensors":     "REPLACE_ME",
    "tokenizer_config.json": "REPLACE_ME",
    "vocab.txt":             "REPLACE_ME",
    "bpe.codes":             "REPLACE_ME",
    "added_tokens.json":     "REPLACE_ME",
    "calibration.json":      "REPLACE_ME",
    "label_info.json":       "REPLACE_ME",
}
# ─────────────────────────────────────────────────────────────────────────────

LABEL_MAP    = {0:"Skeptic/Denial", 1:"Neutral", 2:"Pro-Climate", 3:"News/Factual"}
LABEL_COLORS = {0:"#E24B4A", 1:"#888780", 2:"#1D9E75", 3:"#378ADD"}
MAX_LEN = 128
DEVICE  = "cuda" if torch.cuda.is_available() else "cpu"

# ── Tweet cleaning ────────────────────────────────────────────────────────────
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

# ── Drive download helpers ────────────────────────────────────────────────────
def find_model_root(search_dir: str):
    """Walk and find the directory that has both config.json and model weights."""
    for root, _, files in os.walk(search_dir):
        if "config.json" in files and (
            "model.safetensors" in files or "pytorch_model.bin" in files
        ):
            return root
    return None


def _download_single_file(file_id: str, dest_path: str):
    """Download one public Google Drive file, handling virus-scan confirm page."""
    session = requests.Session()
    URL     = "https://drive.google.com/uc"
    resp    = session.get(URL, params={"id": file_id, "export": "download"}, stream=True)

    # Large files: Drive redirects through a confirm page
    token = None
    for k, v in resp.cookies.items():
        if k.startswith("download_warning"):
            token = v
            break
    if token is None:
        m = re.search(rb"confirm=([0-9A-Za-z_\-]+)", resp.content[:4096])
        if m:
            token = m.group(1).decode()

    if token:
        resp = session.get(URL,
                           params={"id": file_id, "export": "download", "confirm": token},
                           stream=True)
    resp.raise_for_status()

    with open(dest_path, "wb") as f:
        for chunk in resp.iter_content(chunk_size=1024 * 1024):
            if chunk:
                f.write(chunk)


def _gdown_folder_fallback(folder_id: str, dest: str):
    """Last-resort: gdown --folder (no extra flags for compatibility)."""
    result = subprocess.run(
        ["gdown", "--folder",
         f"https://drive.google.com/drive/folders/{folder_id}",
         "-O", dest],
        capture_output=True, text=True,
    )
    combined = (result.stdout or "") + "\n" + (result.stderr or "")
    st.code(combined[-3000:], language="")
    if result.returncode != 0:
        raise RuntimeError(f"gdown --folder failed:\n{result.stderr[-1000:]}")


def download_model(folder_id: str, destination_dir: str):
    """
    Download model files to destination_dir.
    Prefers individual-file download (reliable); falls back to gdown --folder.
    """
    os.makedirs(destination_dir, exist_ok=True)
    ids_ready = all(v != "REPLACE_ME" for v in MODEL_FILES.values())

    if ids_ready:
        # ── Mode A: individual file downloads ────────────────────────────
        st.info("Downloading model files from Google Drive…")
        bar    = st.progress(0)
        status = st.empty()
        items  = list(MODEL_FILES.items())
        for i, (fname, fid) in enumerate(items):
            status.text(f"⬇ {fname}…")
            dest = os.path.join(destination_dir, fname)
            try:
                _download_single_file(fid, dest)
                mb = os.path.getsize(dest) / 1024 / 1024
                status.text(f"✓ {fname}  ({mb:.1f} MB)")
            except Exception as e:
                st.error(f"Failed to download `{fname}`: {e}")
                raise
            bar.progress((i + 1) / len(items))
        bar.empty(); status.empty()

    else:
        # ── Mode B: gdown --folder fallback ──────────────────────────────
        st.warning(
            "⚠️ MODEL_FILES IDs not filled in — using gdown --folder fallback. "
            "Fill in the file IDs in app.py for reliability."
        )
        with tempfile.TemporaryDirectory() as tmp:
            _gdown_folder_fallback(folder_id, tmp)

            # Show what arrived
            found = []
            for r, _, fs in os.walk(tmp):
                for f in fs:
                    fp = os.path.join(r, f)
                    found.append(f"`{os.path.relpath(fp, tmp)}` — {os.path.getsize(fp)/1e6:.1f} MB")
            st.markdown("**Files downloaded:**\n" + "\n".join(found))

            model_root = find_model_root(tmp)
            if model_root is None:
                raise RuntimeError(
                    "Model weights not found in downloaded folder. "
                    "Please fill in MODEL_FILES IDs manually."
                )
            st.success(f"Model root: `{os.path.relpath(model_root, tmp)}`")

            for item in os.listdir(model_root):
                src = os.path.join(model_root, item)
                dst = os.path.join(destination_dir, item)
                if os.path.isdir(src):
                    if os.path.exists(dst): shutil.rmtree(dst)
                    shutil.copytree(src, dst)
                else:
                    shutil.copy2(src, dst)

    # Stamp version
    with open(os.path.join(destination_dir, "version.txt"), "w") as f:
        f.write(MODEL_VERSION)


def resolve_model_path() -> str:
    local     = os.path.join(os.getcwd(), "bertweet_model")
    ver_file  = os.path.join(local, "version.txt")

    if os.path.isdir(local):
        cached = open(ver_file).read().strip() if os.path.exists(ver_file) else ""
        if cached == MODEL_VERSION:
            root = find_model_root(local)
            if root:
                st.sidebar.info(f"✅ Cached model v{MODEL_VERSION}")
                return root
        st.sidebar.warning("Stale cache — re-downloading…")
        shutil.rmtree(local)

    st.info("🔄 Downloading BERTweet model from Google Drive…")
    with st.spinner("Downloading (may take 1–2 min on first run)…"):
        download_model(GDRIVE_FOLDER_ID, local)

    root = find_model_root(local)
    if root is None:
        st.error("Model files missing after download. See debug info above.")
        st.stop()
    return root


# ── Model loading with diagnostics ───────────────────────────────────────────
@st.cache_resource
def load_model(model_path: str):
    st.markdown("---")
    st.markdown("### 🔬 Model Load Diagnostics")

    # Files
    rows = [{"file": f, "size_MB": f"{os.path.getsize(os.path.join(model_path,f))/1e6:.2f}"}
            for f in sorted(os.listdir(model_path))
            if os.path.isfile(os.path.join(model_path, f))]
    st.dataframe(rows)

    # config.json label map
    with open(os.path.join(model_path, "config.json")) as f:
        cfg = json.load(f)
    st.json({"id2label": cfg.get("id2label"), "label2id": cfg.get("label2id")})

    # calibration
    cal_path = os.path.join(model_path, "calibration.json")
    temperature = 1.0
    if os.path.exists(cal_path):
        with open(cal_path) as f:
            cal = json.load(f)
        temperature = cal.get("temperature", 1.0)
        st.write(f"**Temperature:** `{temperature:.4f}`")
    else:
        st.warning("calibration.json not found — T=1.0")

    tokenizer = AutoTokenizer.from_pretrained(model_path, use_fast=False)
    model = AutoModelForSequenceClassification.from_pretrained(
        model_path, ignore_mismatched_sizes=False
    )
    model.eval().to(DEVICE)
    st.success(f"Model loaded on {DEVICE.upper()} ✓  |  num_labels={model.config.num_labels}")

    # Probe
    probes = [
        ("Climate change is a hoax invented by China",       "Skeptic/Denial"),
        ("I'm not sure what to think about global warming",  "Neutral"),
        ("We must act NOW to save our planet from climate!",  "Pro-Climate"),
        ("New IPCC report warns CO2 levels hit record high",  "News/Factual"),
    ]
    tweets, expected = zip(*probes)
    enc = tokenizer([clean_tweet(t) for t in tweets],
                    padding=True, truncation=True, max_length=MAX_LEN,
                    return_tensors="pt").to(DEVICE)
    with torch.no_grad():
        raw = model(**enc).logits.cpu().numpy()
    cal = softmax(raw / temperature, axis=1)
    pids = np.argmax(cal, axis=1)

    diag, all_ok = [], True
    for i, (tw, exp) in enumerate(zip(tweets, expected)):
        pred = LABEL_MAP[pids[i]]
        ok   = pred == exp
        if not ok: all_ok = False
        diag.append({"tweet": tw[:50], "expected": exp, "predicted": pred,
                     "conf": f"{cal[i,pids[i]]*100:.1f}%", "✓/✗": "✓" if ok else "✗",
                     "logits": " | ".join(f"{LABEL_MAP[j]}:{raw[i,j]:.2f}" for j in range(4))})
    st.dataframe(diag)

    if all_ok:
        st.success("✅ All probe tweets classified correctly!")
    else:
        st.error("❌ Probe failed — wrong weights loaded. Check file IDs.")
        clf_max = np.abs(model.classifier.out_proj.weight.detach().cpu().numpy()).max()
        st.write(f"Max classifier weight magnitude: `{clf_max:.4f}`")
        if clf_max < 0.05:
            st.error("Classifier weights are near-zero — model was never fine-tuned!")

    st.markdown("---")
    return tokenizer, model, temperature


# ── Inference ─────────────────────────────────────────────────────────────────
def predict(texts, tokenizer, model, temperature, batch_size=32):
    results = []
    for i in range(0, len(texts), batch_size):
        batch = texts[i: i+batch_size]
        enc   = tokenizer([clean_tweet(t) for t in batch],
                          padding=True, truncation=True,
                          max_length=MAX_LEN, return_tensors="pt")
        enc   = {k: v.to(DEVICE) for k, v in enc.items()}
        with torch.no_grad():
            logits = model(**enc).logits.cpu().numpy()
        probs = softmax(logits / temperature, axis=1)
        pids  = np.argmax(probs, axis=1)
        for raw_t, p, prob_row in zip(batch, pids, probs):
            results.append({
                "text": raw_t, "label_id": int(p), "label": LABEL_MAP[int(p)],
                "confidence": float(prob_row[p]),
                "probs": {LABEL_MAP[k]: float(prob_row[k]) for k in range(4)},
            })
    return results


# ── Sidebar ───────────────────────────────────────────────────────────────────
with st.sidebar:
    st.image("https://img.icons8.com/fluency/96/climate-change.png", width=72)
    st.markdown("## 🧠 Model Engine")
    model_path = resolve_model_path()
    tokenizer, model, temperature = load_model(model_path)
    st.success(f"BERTweet ready ({DEVICE.upper()}) ✅")
    st.caption("Fine-tuned BERTweet + ROS + Focal Loss")
    st.caption(f"T = {temperature:.3f}")

# ── Tabs ──────────────────────────────────────────────────────────────────────
tab_home, tab_single, tab_batch, tab_temporal = st.tabs(
    ["🏠 Home", "🎯 Single Tweet", "📁 Batch Upload", "📈 Temporal Dashboard"]
)

# HOME
with tab_home:
    c1, c2 = st.columns([3, 1])
    with c1:
        st.markdown('<p class="big-title">🌍 Climate Pulse</p>', unsafe_allow_html=True)
        st.markdown('<p class="sub-title">Decoding Public Stance on Climate Change — NLP Meets Social Media</p>',
                    unsafe_allow_html=True)
    with c2:
        st.image("https://img.icons8.com/fluency/96/climate-change.png", width=96)
    st.markdown("---")
    st.markdown("### 🎓 About This Project")
    st.markdown("Developed for **MSDS 453 – NLP** at Northwestern University. "
                "Classifies tweets into four climate stances using fine-tuned BERTweet.")
    st.markdown("---")
    dist = {"Pro-Climate": 20593, "News/Factual": 9072, "Neutral": 7483, "Skeptic/Denial": 3854}
    fig  = px.pie(names=list(dist.keys()), values=list(dist.values()),
                  color_discrete_sequence=["#1D9E75","#378ADD","#888780","#E24B4A"],
                  title="Full Dataset Class Distribution (43,943 tweets)")
    st.plotly_chart(fig, use_container_width=True)
    st.markdown("---")
    st.markdown("""### 🧬 Model\n- **Base:** vinai/bertweet-base\n"""
                """- **Imbalance:** Random Oversampling + Focal Loss (γ=2, ε=0.1)\n"""
                """- **Calibration:** Temperature scaling""")

# SINGLE TWEET
with tab_single:
    st.subheader("🎯 Classify a Single Tweet")
    user_input = st.text_area("Enter a tweet:", height=100)
    if st.button("Analyze"):
        if user_input.strip():
            with st.spinner("Classifying…"):
                res = predict([user_input], tokenizer, model, temperature)[0]
            c1, c2 = st.columns(2)
            with c1:
                lid = res["label_id"]
                col = LABEL_COLORS[lid]
                st.markdown(
                    f"<div style='background:{col}22;border-left:5px solid {col};"
                    f"padding:12px;border-radius:8px'><b>Prediction:</b> "
                    f"<span style='color:{col};font-size:1.2em'>{res['label']}</span></div>",
                    unsafe_allow_html=True)
                st.metric("Confidence", f"{res['confidence']*100:.1f}%")
                st.caption("Calibrated probabilities:")
                for lbl, prob in res["probs"].items():
                    li = [k for k,v in LABEL_MAP.items() if v==lbl][0]
                    c  = LABEL_COLORS[li]
                    st.markdown(f"<span style='color:{c}'>{'█'*int(prob*30)}</span>"
                                f" **{lbl}**: {prob*100:.1f}%", unsafe_allow_html=True)
            with c2:
                fig, ax = plt.subplots(figsize=(5, 3))
                labels = list(LABEL_MAP.values())
                vals   = [res["probs"][l] for l in labels]
                bars   = ax.barh(labels, vals, color=[LABEL_COLORS[i] for i in range(4)])
                ax.bar_label(bars, fmt=lambda x: f"{x*100:.1f}%", padding=3)
                ax.set_xlim(0, 1.15); ax.set_xlabel("Probability")
                ax.spines[["top","right"]].set_visible(False)
                plt.tight_layout(); st.pyplot(fig)
            with st.expander("🔍 Raw logits (debug)"):
                enc = tokenizer([clean_tweet(user_input)],
                                return_tensors="pt", truncation=True,
                                max_length=MAX_LEN).to(DEVICE)
                with torch.no_grad():
                    raw = model(**enc).logits.cpu().numpy()[0]
                for i, lbl in LABEL_MAP.items():
                    st.write(f"{lbl}: logit={raw[i]:.3f}")
                st.write(f"Temperature: {temperature:.4f}")
        else:
            st.warning("Please enter a tweet.")

# BATCH
with tab_batch:
    st.subheader("📁 Batch Inference from CSV")
    up = st.file_uploader("Upload CSV with a 'tweet' column", type=["csv"])
    if up:
        df = pd.read_csv(up)
        if "tweet" not in df.columns:
            st.error("CSV must contain a 'tweet' column.")
        elif st.button("Run batch inference"):
            with st.spinner(f"Processing {len(df)} tweets…"):
                preds  = predict(df["tweet"].astype(str).tolist(), tokenizer, model, temperature)
            pred_df = pd.DataFrame(preds)
            out_df  = pd.concat([df.reset_index(drop=True), pred_df.drop(columns=["text"])], axis=1)
            st.success(f"Done — {len(preds)} tweets processed.")
            st.dataframe(out_df.head(20))
            st.download_button("📥 Download CSV",
                               out_df.to_csv(index=False).encode(), "predictions.csv", "text/csv")
            dist = out_df["label"].value_counts().reset_index()
            dist.columns = ["Sentiment","Count"]
            fig = px.bar(dist, x="Sentiment", y="Count", color="Sentiment",
                         color_discrete_map={v:LABEL_COLORS[k] for k,v in LABEL_MAP.items()})
            st.plotly_chart(fig, use_container_width=True)

# TEMPORAL
with tab_temporal:
    st.subheader("📈 Temporal Sentiment Trends")
    st.caption("Upload CSV with 'tweet' and 'date' columns")
    tf = st.file_uploader("Upload CSV", type=["csv"], key="temporal")
    if tf:
        df = pd.read_csv(tf)
        if not {"tweet","date"}.issubset(df.columns):
            st.error("CSV must have 'tweet' and 'date' columns.")
        else:
            df["date"] = pd.to_datetime(df["date"])
            with st.spinner("Classifying…"):
                preds = predict(df["tweet"].astype(str).tolist(), tokenizer, model, temperature)
            pred_df = pd.DataFrame(preds)
            df = pd.concat([df.reset_index(drop=True), pred_df.drop(columns=["text"])], axis=1)
            df["month"] = df["date"].dt.to_period("M").dt.to_timestamp()
            monthly = df.groupby(["month","label"]).size().reset_index(name="count")
            fig = px.line(monthly, x="month", y="count", color="label",
                          color_discrete_map={v:LABEL_COLORS[k] for k,v in LABEL_MAP.items()},
                          title="Monthly Tweet Sentiment Counts")
            st.plotly_chart(fig, use_container_width=True)
            with st.expander("Show data"): st.dataframe(monthly)

st.markdown("---")
st.caption("Climate Pulse – MSDS 453 NLP Project · Northwestern University")
