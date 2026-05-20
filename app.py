import os
import json
import re
import torch
import requests
from transformers import AutoTokenizer, AutoModelForSequenceClassification
from scipy.special import softmax

# ─────────────────────────────────────────────────────────────
# CONFIG — Google Drive file IDs for the 7 saved files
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
def download_file(file_id, dest):
    if os.path.exists(dest):
        return
    url = f"https://drive.google.com/uc?id={file_id}"
    r = requests.get(url, stream=True)
    with open(dest, "wb") as f:
        for chunk in r.iter_content(1024 * 1024):
            f.write(chunk)


# ─────────────────────────────────────────────────────────────
# Load model once (fast subsequent inference)
# ─────────────────────────────────────────────────────────────
def load_model():
    # Download files
    for fname, fid in MODEL_FILES.items():
        download_file(fid, os.path.join(MODEL_DIR, fname))

    # Load label map
    with open(os.path.join(MODEL_DIR, "label_info.json")) as f:
        li = json.load(f)
    id2label = {int(k): v for k, v in li["id2label"].items()}

    # Load calibration
    with open(os.path.join(MODEL_DIR, "calibration.json")) as f:
        T = json.load(f)["T"]

    # Load tokenizer (from tokenizer.json)
    tokenizer = AutoTokenizer.from_pretrained(MODEL_DIR, use_fast=True)

    # Load model
    model = AutoModelForSequenceClassification.from_pretrained(MODEL_DIR)
    model.eval()

    return model, tokenizer, id2label, T


model, tokenizer, ID2LABEL, TEMP = load_model()


# ─────────────────────────────────────────────────────────────
# Same cleaning used in training
# ─────────────────────────────────────────────────────────────
def clean(text: str) -> str:
    text = re.sub(r'https?://\S+|@\w+|\bRT\b', '', text)
    text = re.sub(r'#(\w+)', r'\1', text)
    text = text.encode('ascii', 'ignore').decode()
    return re.sub(r'\s+', ' ', text).strip().lower()


# ─────────────────────────────────────────────────────────────
# Inference
# ─────────────────────────────────────────────────────────────
@torch.no_grad()
def predict(text: str):
    text = clean(text)

    enc = tokenizer(
        text,
        return_tensors="pt",
        truncation=True,
        max_length=128
    )

    logits = model(**enc).logits[0].numpy()
    probs = softmax(logits / TEMP)

    pred_id = int(probs.argmax())
    return {
        "label": ID2LABEL[pred_id],
        "confidence": float(probs[pred_id]),
        "probabilities": {
            ID2LABEL[i]: float(p) for i, p in enumerate(probs)
        }
    }


# ─────────────────────────────────────────────────────────────
# Example usage (for testing without UI)
# ─────────────────────────────────────────────────────────────
if __name__ == "__main__":
    test = "We must act NOW to save our planet #ClimateAction"
    out = predict(test)
    print(json.dumps(out, indent=2))
