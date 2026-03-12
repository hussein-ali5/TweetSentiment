"""
app.py
------
Flask web application for Twitter Sentiment Analysis.

Serves a web interface where users can enter text and receive
real-time sentiment predictions from a trained LSTM model.
"""

import logging
import sys

import torch
import torch.nn.functional as F
from flask import Flask, jsonify, render_template, request

from model_utils import load_trained_model, load_vectorizer
from processor import preprocess_tweet, clean_tweet

# ---------------------------------------------------------------------------
# Logging configuration
# ---------------------------------------------------------------------------
logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(name)s — %(message)s",
    handlers=[logging.StreamHandler(sys.stdout)],
)
logger = logging.getLogger(__name__)

# ---------------------------------------------------------------------------
# Application setup
# ---------------------------------------------------------------------------
app = Flask(__name__)

# Paths to the trained artefacts
MODEL_PATH = "model/trained_model2.pth"
VOCAB_PATH = "model/vocab.joblib"

# Sentiment label mapping
LABELS = {0: "Negative", 1: "Positive"}

# Load model and vocabulary once at startup
try:
    import sys
    from processor import Vocabulary
    # joblib expects Vocabulary to be in __main__
    sys.modules['__main__'].Vocabulary = Vocabulary
    
    vocab = load_vectorizer(VOCAB_PATH)
    vocab_size = len(vocab)
    model = load_trained_model(MODEL_PATH, vocab_size)
    logger.info("Application initialised successfully.")
except Exception as exc:
    logger.critical("Failed to initialise application: %s", exc, exc_info=True)
    sys.exit(1)


# ---------------------------------------------------------------------------
# Routes
# ---------------------------------------------------------------------------
@app.route("/")
def home():
    """Serve the main page."""
    return render_template("index.html")


@app.route("/predict", methods=["POST"])
def predict():
    """
    Accept JSON ``{"text": "..."}`` and return sentiment prediction.

    Response JSON:
        {
            "sentiment":      "Positive" | "Negative",
            "predicted_class": 0 | 1,
            "probabilities":  [neg_prob, pos_prob]
        }
    """
    # --- Input validation -------------------------------------------------
    data = request.get_json(silent=True)
    if data is None or not isinstance(data.get("text"), str):
        logger.warning("Invalid request body received.")
        return jsonify({"error": "Request must be JSON with a 'text' field."}), 400

    text = data["text"].strip()
    if not text:
        logger.warning("Empty text received.")
        return jsonify({"error": "No text provided."}), 400

    # --- Preprocessing ----------------------------------------------------
    try:
        input_tensor = preprocess_tweet(text, vocab, tokenizer=clean_tweet)
    except Exception as exc:
        logger.error("Preprocessing failed: %s", exc, exc_info=True)
        return jsonify({"error": "Text preprocessing failed."}), 500

    # --- Inference --------------------------------------------------------
    try:
        with torch.no_grad():
            # Model outputs raw logits of shape (1, 2)
            logits = model(input_tensor)

            # Convert logits → probabilities via softmax
            probabilities = F.softmax(logits, dim=1)

            # Predicted class: 0 = Negative, 1 = Positive
            predicted_class = torch.argmax(probabilities, dim=1).item()

            # Probability for each class as a plain Python list
            prob_list = probabilities.squeeze().tolist()
    except Exception as exc:
        logger.error("Inference failed: %s", exc, exc_info=True)
        return jsonify({"error": "Model inference failed."}), 500

    sentiment = LABELS[predicted_class]
    logger.info(
        "Text='%s' → %s (class=%d, probs=%s)",
        text[:80], sentiment, predicted_class, prob_list,
    )

    return jsonify({
        "sentiment": sentiment,
        "predicted_class": predicted_class,
        "probabilities": prob_list,
    })


# ---------------------------------------------------------------------------
# Entry point
# ---------------------------------------------------------------------------
if __name__ == "__main__":
    app.run(debug=True, port=5000)