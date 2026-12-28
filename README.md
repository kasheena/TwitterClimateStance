# Twitter Climate Stance

An interactive Python/Streamlit web application for analyzing public climate change stance from a 2015–2018 Twitter dataset. The underlying NLP pipeline benchmarks a classical linear baseline (**TF-IDF bigrams + `LinearSVC`**) against a fine-tuned social-media transformer (**`vinai/bertweet-base`**) with temperature-scaled probability calibration and temporal trend visualization.

## What This Project Does

- **Interactive Stance Dashboard (`app.py`):** Serves an end-to-end Streamlit interface for exploring climate change stance predictions and temporal trends across 2015–2018 tweets.
- **Model Benchmarking:** Evaluates a fast, interpretable classical baseline (**TF-IDF bigrams + `LinearSVC`**) against a domain-adapted transformer (**`vinai/bertweet-base`**) on accuracy, macro-F1, and operational trade-offs.
- **Probability Calibration:** Applies **temperature scaling** to the transformer's logits so predicted probabilities reflect empirical confidence rather than overconfident raw softmax outputs.
- **Custom App Configuration (`.streamlit/config.toml`):** Configures theme and runtime settings for a clean Streamlit deployment.

## Key Learnings

1. **Classical baselines remain competitive on noisy short text:** Pairing TF-IDF bigrams with `LinearSVC` sets a fast, strong benchmark that clarifies where fine-tuned transformers genuinely add value versus compute overhead.
2. **Domain-adapted transformers handle Twitter quirks better:** Because `vinai/bertweet-base` is pre-trained on tweets, it captures informal phrasing, hashtags, and context-dependent stance better than generic text models.
3. **Accuracy alone hides calibration issues:** Fine-tuned transformers are often overconfident. Temperature scaling preserves prediction ranking while making confidence scores more trustworthy for downstream filtering and dashboard reporting.
4. **Repository hygiene matters for model artifacts:** Removing large local model directories (such as `bertweet_climate_final` in commit `9e8a1bb`) keeps the repository lightweight and deployable—load weights externally (e.g., via Hugging Face Hub or cloud storage) rather than committing binaries to Git.

## Repository Structure

```text
TwitterClimateStance/
├── .streamlit/
│   └── config.toml      # Streamlit configuration
├── app.py               # Main Streamlit dashboard application
└── requirements.txt     # Python dependencies
