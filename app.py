# app.py  ─────────────────────────────────────────────────────────────────────
"""
🌍 Climate Pulse: NLP‑Powered Tweet Stance Analyzer
MSDS 453 – Natural Language Processing | Course Project

SETUP — fill in MODEL_FILES with the Google Drive file ID for each file:
  1. Go to https://drive.google.com/drive/folders/1p8N1bI6T2yVuc8JAWVXs7Q1YKbjQaybm
  2. Right-click a file → Share → Copy link
     URL looks like: https://drive.google.com/file/d/FILE_ID_HERE/view?usp=sharing
  3. Paste FILE_ID_HERE into the dict below for each file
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
#  ▶▶▶  PASTE YOUR FILE IDs HERE  ◀◀◀
#  How to get an ID:
#    Drive folder → right-click file → "Get link" →
#    https://drive.google.com/file/d/  <THIS PART>  /view
# ═════════════════════════════════════════════════════════════════════════════
MODEL_FILES = {
    # filename                 Google Drive file ID
    "config.json":           "1Mx2XgU4U_CiCdDdBVA8mdNxm9uUjsBQQ",
    "model.safetensors":     "1Bp4HC5kHK0HNJTLKfKvSFHA97I5qTIxj",
    "tokenizer_config.json": "1TXzxXvxVyyQ593deBJi254nGQQVn_Pwy",
    "vocab.txt":             "1RmgJgtLN5Rb5oxJipu63upA9q0suJdF3",
    "bpe.codes":             "1_XS7A0va__YnsSGenE61K78_dMkDITaG",
    "added_tokens.json":     "1sX0esG5y0fUJKq2LP-c0ZHByeTN16r4Z",
    "calibration.json":      "1CeJnrg6b0OrlJCK8PV1AhBO2iPZw6BCb",
    "label_info.json":       "1djEYD9x1bMC-ylxqg6pOS-xOFVaBuncq",
}
# ─────────────────────────────────────────────────────────────────────────────
# Fallback: folder ID used only if MODEL_FILES IDs are not filled in
GDRIVE_FOLDER_ID = "1p8N1bI6T2yVuc8JAWVXs7Q1YKbjQaybm"
MODEL_VERSION    = "7"   # bump this to force a fresh download

LABEL_MAP    = {0: "Skeptic/Denial", 1: "Neutral", 2: "Pro-Climate", 3: "News/Factual"}
LABEL_COLORS = {0: "#E24B4A",        1: "#888780", 2: "#1D9E75",     3: "#378ADD"}
MAX_LEN      = 128
DEVICE       = "cuda" if torch.cuda.is_available() else "cpu"

# ── Tweet cleaning (identical to training) ────────────────────────────────────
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

# ── Download helpers ──────────────────────────────────────────────────────────
def _gdown_file(file_id: str, dest_path: str, label: str = "") -> bool:
    """
    Download a single file from Google Drive using gdown (per-file, not --folder).
    gdown handles the virus-scan confirmation page automatically.
    Returns True on success.
    """
    url = f"https://drive.google.com/uc?id={file_id}"
    result = subprocess.run(
        ["gdown", url, "-O", dest_path, "--quiet"],
        capture_output=True, text=True,
    )
    if result.returncode != 0:
        st.error(f"gdown failed for {label or file_id}:\n{result.stderr[-500:]}")
        return False
    size = os.path.getsize(dest_path) if os.path.exists(dest_path) else 0
    if size == 0:
        st.error(f"{label}: downloaded file is 0 bytes — file ID may be wrong or file not shared publicly.")
        return False
    return True


def _gdown_folder(folder_id: str, dest_dir: str):
    """Fallback: download the whole folder with gdown (no extra flags)."""
    result = subprocess.run(
        ["gdown", "--folder",
         f"https://drive.google.com/drive/folders/{folder_id}",
         "-O", dest_dir],
        capture_output=True, text=True,
    )
    combined = (result.stdout or "") + "\n" + (result.stderr or "")
    st.code(combined[-3000:])
    if result.returncode != 0:
        raise RuntimeError(f"gdown --folder failed: {result.stderr[-500:]}")


def _find_model_root(search_dir: str):
    """Walk search_dir; return first subdir with config.json + model weights."""
    for root, _, files in os.walk(search_dir):
        if "config.json" in files and (
            "model.safetensors" in files or "pytorch_model.bin" in files
        ):
            return root
    return None


def download_model(dest_dir: str):
    """
    Download all model files to dest_dir.
    Uses per-file gdown calls when MODEL_FILES IDs are filled in;
    falls back to gdown --folder otherwise.
    """
    os.makedirs(dest_dir, exist_ok=True)
    ids_ready = all(v != "REPLACE_ME" for v in MODEL_FILES.values())

    if ids_ready:
        # ── Preferred: one gdown call per file ───────────────────────────────
        bar    = st.progress(0)
        status = st.empty()
        items  = list(MODEL_FILES.items())
        failed = []
        for i, (fname, fid) in enumerate(items):
            status.text(f"⬇ Downloading {fname} …")
            ok = _gdown_file(fid, os.path.join(dest_dir, fname), label=fname)
            if not ok:
                failed.append(fname)
            else:
                mb = os.path.getsize(os.path.join(dest_dir, fname)) / 1e6
                status.text(f"✓ {fname}  ({mb:.2f} MB)")
            bar.progress((i + 1) / len(items))
        bar.empty(); status.empty()
        if failed:
            raise RuntimeError(
                f"Failed to download: {failed}. "
                "Check that each file is shared as 'Anyone with the link' in Drive."
            )
    else:
        # ── Fallback: folder download ─────────────────────────────────────────
        st.warning(
            "MODEL_FILES IDs are not filled in — using gdown --folder fallback. "
            "This is less reliable. Fill in per-file IDs for best results."
        )
        import tempfile
        with tempfile.TemporaryDirectory() as tmp:
            _gdown_folder(GDRIVE_FOLDER_ID, tmp)
            # Show what arrived
            found, model_root = [], None
            for r, _, fs in os.walk(tmp):
                for f in fs:
                    fp = os.path.join(r, f)
                    found.append((os.path.relpath(fp, tmp), os.path.getsize(fp)))
            st.markdown("**Files found after gdown --folder:**")
            for rel, sz in found:
                st.write(f"`{rel}` — {sz/1e6:.2f} MB")

            model_root = _find_model_root(tmp)
            if model_root is None:
                raise RuntimeError(
                    "No config.json + model weights found in downloaded folder. "
                    "Please fill in MODEL_FILES with per-file IDs."
                )
            for item in os.listdir(model_root):
                src = os.path.join(model_root, item)
                dst = os.path.join(dest_dir, item)
                if os.path.isdir(src):
                    if os.path.exists(dst): shutil.rmtree(dst)
                    shutil.copytree(src, dst)
                else:
                    shutil.copy2(src, dst)

    with open(os.path.join(dest_dir, "version.txt"), "w") as f:
        f.write(MODEL_VERSION)


def resolve_model_path() -> str:
    local    = os.path.join(os.getcwd(), "bertweet_model")
    ver_file = os.path.join(local, "version.txt")

    if os.path.isdir(local):
        cached = open(ver_file).read().strip() if os.path.exists(ver_file) else ""
        if cached == MODEL_VERSION:
            root = _find_model_root(local)
            if root:
                st.sidebar.info(f"✅ Using cached model v{MODEL_VERSION}")
                return root
        st.sidebar.warning("Stale / incomplete cache — re-downloading …")
        shutil.rmtree(local)

    st.info("🔄 Downloading BERTweet model from Google Drive …")
    with st.spinner("Downloading model files (this takes ~1 min on first run) …"):
        download_model(local)

    root = _find_model_root(local)
    if root is None:
        st.error("Model files not found after download. See errors above.")
        st.stop()
    return root


# ── Model loading + diagnostics ───────────────────────────────────────────────
@st.cache_resource
def load_model(model_path: str):
    st.markdown("---")
    st.markdown("### 🔬 Model Load Diagnostics")

    # File inventory
    rows = []
    for f in sorted(os.listdir(model_path)):
        fp = os.path.join(model_path, f)
        if os.path.isfile(fp):
            rows.append({"file": f, "size_MB": round(os.path.getsize(fp) / 1e6, 2)})
    st.dataframe(rows)

    # config.json label map
    with open(os.path.join(model_path, "config.json")) as f:
        cfg = json.load(f)
    st.json({"id2label": cfg.get("id2label"), "label2id": cfg.get("label2id")})

    # Temperature
    cal_path    = os.path.join(model_path, "calibration.json")
    temperature = 1.0
    if os.path.exists(cal_path):
        with open(cal_path) as f:
            cal = json.load(f)
        temperature = cal.get("temperature", 1.0)
        st.write(f"**Temperature:** `{temperature:.4f}`")
    else:
        st.warning("calibration.json missing — T=1.0")

    # Load tokenizer + model
    tokenizer = AutoTokenizer.from_pretrained(model_path, use_fast=False)
    model = AutoModelForSequenceClassification.from_pretrained(
        model_path, ignore_mismatched_sizes=False
    )
    model.eval().to(DEVICE)
    st.success(f"Model loaded on {DEVICE.upper()} ✓  |  num_labels={model.config.num_labels}")

    # Classifier weight sanity check
    clf_w   = model.classifier.out_proj.weight.detach().cpu().numpy()
    clf_max = float(np.abs(clf_w).max())
    st.write(f"**Max classifier weight magnitude:** `{clf_max:.4f}`")
    if clf_max < 0.05:
        st.error(
            f"❌ Classifier weights are near-zero ({clf_max:.4f}). "
            "The model is NOT fine-tuned — wrong file IDs, or files not shared publicly. "
            "Fix: in Drive, right-click each file → Share → 'Anyone with the link' → Viewer."
        )
    else:
        st.success(f"✅ Classifier weights look healthy (max={clf_max:.4f})")

    # Probe tweets
    probes = [
        ("Climate change is a hoax invented by China",        "Skeptic/Denial"),
        ("I'm not sure what to think about global warming",   "Neutral"),
        ("We must act NOW to save our planet from climate!",  "Pro-Climate"),
        ("New IPCC report warns CO2 levels hit record high",  "News/Factual"),
    ]
    tweets, expected = zip(*probes)
    enc = tokenizer([clean_tweet(t) for t in tweets],
                    padding=True, truncation=True,
                    max_length=MAX_LEN, return_tensors="pt").to(DEVICE)
    with torch.no_grad():
        raw = model(**enc).logits.cpu().numpy()
    cal_p = softmax(raw / temperature, axis=1)
    pids  = np.argmax(cal_p, axis=1)

    diag, all_ok = [], True
    for i, (tw, exp) in enumerate(zip(tweets, expected)):
        pred = LABEL_MAP[pids[i]]
        ok   = pred == exp
        if not ok: all_ok = False
        diag.append({
            "tweet":     tw[:50],
            "expected":  exp,
            "predicted": pred,
            "conf_%":    f"{cal_p[i, pids[i]]*100:.1f}",
            "ok":        "✓" if ok else "✗",
            "raw logits": " | ".join(f"{LABEL_MAP[j]}:{raw[i,j]:.2f}" for j in range(4)),
        })
    st.dataframe(diag)

    if all_ok:
        st.success("✅ All probe tweets classified correctly!")
    else:
        st.error(
            "❌ Probe failed — predictions are wrong. "
            "Most likely cause: files are NOT shared publicly in Drive. "
            "Right-click each file → Share → change to 'Anyone with the link'."
        )

    st.markdown("---")
    return tokenizer, model, temperature


# ── Batch inference ───────────────────────────────────────────────────────────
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
    st.success(f"BERTweet ready ({DEVICE.upper()}) ✅")
    st.caption("Fine-tuned BERTweet · ROS + Focal Loss")
    st.caption(f"T = {temperature:.3f}")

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
    st.markdown("Developed for **MSDS 453 – NLP** at Northwestern University.  \n"
                "Classifies tweets into four climate change stances using fine-tuned BERTweet.")
    st.markdown("---")
    dist = {"Pro-Climate": 20593, "News/Factual": 9072, "Neutral": 7483, "Skeptic/Denial": 3854}
    fig  = px.pie(
        names=list(dist.keys()), values=list(dist.values()),
        color_discrete_sequence=["#1D9E75", "#378ADD", "#888780", "#E24B4A"],
        title="Full Dataset Class Distribution (43,943 tweets)",
    )
    st.plotly_chart(fig, use_container_width=True)
    st.markdown("---")
    st.markdown("### 🧬 Model\n"
                "- **Base:** vinai/bertweet-base (RoBERTa, pre-trained on 850M tweets)\n"
                "- **Imbalance fix:** Random Oversampling + Focal Loss (γ=2, ε=0.1)\n"
                "- **Post-hoc calibration:** Temperature scaling on val set")

# SINGLE TWEET ────────────────────────────────────────────────────────────────
with tab_single:
    st.subheader("🎯 Classify a Single Tweet")
    user_input = st.text_area("Enter a tweet:", height=100)
    if st.button("Analyze"):
        if user_input.strip():
            with st.spinner("Classifying …"):
                res = predict([user_input], tokenizer, model, temperature)[0]
            c1, c2 = st.columns(2)
            with c1:
                lid = res["label_id"]
                col = LABEL_COLORS[lid]
                st.markdown(
                    f"<div style='background:{col}22;border-left:5px solid {col};"
                    f"padding:12px;border-radius:8px'>"
                    f"<b>Prediction:</b> <span style='color:{col};font-size:1.2em'>"
                    f"{res['label']}</span></div>",
                    unsafe_allow_html=True)
                st.metric("Confidence", f"{res['confidence']*100:.1f}%")
                st.caption("Calibrated probabilities (temperature-scaled):")
                for lbl, prob in res["probs"].items():
                    li = [k for k, v in LABEL_MAP.items() if v == lbl][0]
                    c  = LABEL_COLORS[li]
                    st.markdown(
                        f"<span style='color:{c}'>{'█'*int(prob*30)}</span>"
                        f" **{lbl}**: {prob*100:.1f}%",
                        unsafe_allow_html=True)
            with c2:
                fig, ax = plt.subplots(figsize=(5, 3))
                labels = list(LABEL_MAP.values())
                vals   = [res["probs"][l] for l in labels]
                bars   = ax.barh(labels, vals,
                                 color=[LABEL_COLORS[i] for i in range(4)])
                ax.bar_label(bars, fmt=lambda x: f"{x*100:.1f}%", padding=3)
                ax.set_xlim(0, 1.15)
                ax.set_xlabel("Probability")
                ax.spines[["top", "right"]].set_visible(False)
                plt.tight_layout()
                st.pyplot(fig)
            with st.expander("🔍 Raw logits (debug)"):
                enc = tokenizer(
                    [clean_tweet(user_input)],
                    return_tensors="pt", truncation=True, max_length=MAX_LEN,
                ).to(DEVICE)
                with torch.no_grad():
                    raw = model(**enc).logits.cpu().numpy()[0]
                for i, lbl in LABEL_MAP.items():
                    st.write(f"{lbl}: logit = {raw[i]:.4f}")
                st.write(f"Temperature: {temperature:.4f}")
        else:
            st.warning("Please enter a tweet.")

# BATCH ───────────────────────────────────────────────────────────────────────
with tab_batch:
    st.subheader("📁 Batch Inference from CSV")
    up = st.file_uploader("Upload CSV with a 'tweet' column", type=["csv"])
    if up:
        df = pd.read_csv(up)
        if "tweet" not in df.columns:
            st.error("CSV must contain a 'tweet' column.")
        elif st.button("Run batch inference"):
            with st.spinner(f"Processing {len(df)} tweets …"):
                preds   = predict(df["tweet"].astype(str).tolist(),
                                  tokenizer, model, temperature)
            pred_df = pd.DataFrame(preds)
            out_df  = pd.concat(
                [df.reset_index(drop=True), pred_df.drop(columns=["text"])], axis=1
            )
            st.success(f"Done — {len(preds)} tweets processed.")
            st.dataframe(out_df.head(20))
            st.download_button(
                "📥 Download CSV",
                out_df.to_csv(index=False).encode(), "predictions.csv", "text/csv",
            )
            dist = out_df["label"].value_counts().reset_index()
            dist.columns = ["Sentiment", "Count"]
            fig = px.bar(
                dist, x="Sentiment", y="Count", color="Sentiment",
                color_discrete_map={v: LABEL_COLORS[k] for k, v in LABEL_MAP.items()},
            )
            st.plotly_chart(fig, use_container_width=True)

# TEMPORAL ────────────────────────────────────────────────────────────────────
with tab_temporal:
    st.subheader("📈 Temporal Sentiment Trends")
    st.caption("Upload a CSV with 'tweet' and 'date' columns")
    tf = st.file_uploader("Upload CSV", type=["csv"], key="temporal")
    if tf:
        df = pd.read_csv(tf)
        if not {"tweet", "date"}.issubset(df.columns):
            st.error("CSV must have 'tweet' and 'date' columns.")
        else:
            df["date"] = pd.to_datetime(df["date"])
            with st.spinner("Classifying …"):
                preds = predict(df["tweet"].astype(str).tolist(),
                                tokenizer, model, temperature)
            pred_df = pd.DataFrame(preds)
            df = pd.concat(
                [df.reset_index(drop=True), pred_df.drop(columns=["text"])], axis=1
            )
            df["month"] = df["date"].dt.to_period("M").dt.to_timestamp()
            monthly     = df.groupby(["month", "label"]).size().reset_index(name="count")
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
