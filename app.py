import os, json, re, requests, torch
from scipy.special import softmax
from transformers import AutoTokenizer, AutoModelForSequenceClassification

# ─────────────────────────────────────────────────────────────
# Google Drive file IDs (exactly what you saved)
# ─────────────────────────────────────────────────────────────
MODEL_FILES = {
    "config.json":            "1Mo5nLO0gwIrB0ph8DkfNcoOrzcWIpzJd",
    "model.safetensors":      "1P30sHMbC5FEQaW6gwSIlKHw9H7oaDXN1",
    "tokenizer_config.json":  "1llQJd9Fs2pHJZzhNwwaregCTBF2eQ2Tk",
    "tokenizer.json":         "1oIVw_fgSTazuGgc5JD6ovVxOxGlurM9c",
    "calibration.json":       "1WkuI5JHj6fNrJuRCOorQUwEIt73qhipW",
    "label_info.json":        "1u0noNzZU9dI0k01o_Z0jKEs3va-1X6ro",
}

MODEL_DIR = "model"
os.makedirs(MODEL_DIR, exist_ok=True)


# ─────────────────────────────────────────────────────────────
# Download helper
# ─────────────────────────────────────────────────────────────
import requests
import os

def download_from_drive(file_id, dest):
    URL = "https://docs.google.com/uc?export=download"
    session = requests.Session()

    response = session.get(URL, params={"id": file_id}, stream=True)
    token = None

    for key, value in response.cookies.items():
        if key.startswith("download_warning"):
            token = value

    if token:
        response = session.get(URL, params={"id": file_id, "confirm": token}, stream=True)

    with open(dest, "wb") as f:
        for chunk in response.iter_content(32768):
            if chunk:
                f.write(chunk)

    # 🔎 Validate file
    if dest.endswith(".safetensors"):
        if os.path.getsize(dest) < 100_000_000:   # should be ~500MB
            os.remove(dest)
            raise RuntimeError("Downloaded model.safetensors is corrupted (too small)")

# ─────────────────────────────────────────────────────────────
# Load model exactly as trained
# ─────────────────────────────────────────────────────────────
def load_model():
    for name, fid in MODEL_FILES.items():
        download_from_drive(fid, os.path.join(MODEL_DIR, name))

    tokenizer = AutoTokenizer.from_pretrained(MODEL_DIR, use_fast=True)
    model = AutoModelForSequenceClassification.from_pretrained(MODEL_DIR)
    model.eval()

    with open(os.path.join(MODEL_DIR, "calibration.json")) as f:
        T = json.load(f)["T"]

    with open(os.path.join(MODEL_DIR, "label_info.json")) as f:
        li = json.load(f)
    id2label = {int(k): v for k, v in li["id2label"].items()}

    return tokenizer, model, T, id2label


# ─────────────────────────────────────────────────────────────
# Same cleaning used in training
# ─────────────────────────────────────────────────────────────
def clean(t):
    t = str(t)
    t = re.sub(r'https?://\S+|@\w+|\bRT\b', '', t)
    t = re.sub(r'#(\w+)', r'\1', t)
    t = t.encode('ascii', 'ignore').decode()
    return re.sub(r'\s+', ' ', t).strip().lower()


# ─────────────────────────────────────────────────────────────
# Prediction with calibration
# ─────────────────────────────────────────────────────────────
def predict(text, tok, model, T, id2label):
    text = clean(text)
    enc = tok(text, return_tensors="pt", truncation=True, max_length=128)

    with torch.no_grad():
        logits = model(**enc).logits.numpy()[0]

    probs = softmax(logits / T)
    pred_id = int(probs.argmax())
    return id2label[pred_id], float(probs.max()) * 100


# ─────────────────────────────────────────────────────────────
# Sanity check suite
# ─────────────────────────────────────────────────────────────
def sanity_check(tok, model, T, id2label):
    tests = [
        ("Climate change is a hoax invented by China", "Skeptic/Denial"),
        ("Scientists warn about rising sea levels in IPCC", "News/Factual"),
        ("We must act NOW to save our planet #ClimateAction", "Pro-Climate"),
        ("I am not sure what to think about global warming", "Neutral"),
        ("climategate proves the data is manipulated", "Skeptic/Denial"),
    ]

    print("\n🧪 Sanity check …\n")
    print(f"{'Tweet':50} {'Predicted':15} {'Expected':15} {'Conf':6}")
    print("-" * 95)

    for t, exp in tests:
        pred, conf = predict(t, tok, model, T, id2label)
        ok = "✓" if pred == exp else "✗"
        print(f"{t[:50]:50} {pred:15} {exp:15} {conf:5.1f}%  {ok}")
        assert pred == exp, f"Sanity check failed for: {t}"

    print("\n✅ All sanity checks passed. Model is correct.\n")


# ─────────────────────────────────────────────────────────────
# Main
# ─────────────────────────────────────────────────────────────
if __name__ == "__main__":
    tok, model, T, id2label = load_model()
    sanity_check(tok, model, T, id2label)
