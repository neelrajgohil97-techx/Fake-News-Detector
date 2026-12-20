"""Flask backend for the 3D Fake News Detector website.
Run locally:  python server.py   then open http://127.0.0.1:5000
Deploy (Render etc.):  gunicorn server:app
"""
import os
import re

import joblib
import pandas as pd
from flask import Flask, jsonify, request, send_from_directory

BASE = os.path.dirname(os.path.abspath(__file__))
app = Flask(__name__)

model = joblib.load(os.path.join(BASE, "model.joblib"))
vectorizer = joblib.load(os.path.join(BASE, "vectorizer.joblib"))
FEATURES = vectorizer.get_feature_names_out()


def clean(text: str) -> str:
    text = re.sub(r"^.{0,60}?\(reuters\)\s*-?\s*", "", text, flags=re.I)
    text = re.sub(r"http\S+|www\.\S+", " ", text)
    text = re.sub(r"[^a-zA-Z\s]", " ", text).lower()
    return re.sub(r"\s+", " ", text).strip()


@app.route("/")
def index():
    # Serve as a plain file (no Jinja), so CSS/JS braces are never misread as template syntax
    return send_from_directory(os.path.join(BASE, "templates"), "index.html")


@app.route("/predict", methods=["POST"])
def predict():
    data = request.get_json(silent=True) or {}
    text = clean(f"{data.get('title', '')} {data.get('text', '')}")
    if len(text) < 30:
        return jsonify(error="Please enter a longer article (at least a couple of sentences)."), 400

    vec = vectorizer.transform([text])
    fake_p, real_p = (float(p) for p in model.predict_proba(vec)[0])

    contrib = vec.toarray()[0] * model.coef_[0]
    order = contrib.argsort()
    fake_words = [FEATURES[i] for i in order[:8] if contrib[i] < 0]
    real_words = [FEATURES[i] for i in order[::-1][:8] if contrib[i] > 0]

    return jsonify(
        label="real" if real_p >= 0.5 else "fake",
        real=real_p,
        fake=fake_p,
        fake_words=fake_words,
        real_words=real_words,
    )


@app.route("/stats")
def stats():
    path = os.path.join(BASE, "class_counts.csv")
    if not os.path.exists(path):
        return jsonify(counts={})
    counts = pd.read_csv(path, index_col=0).iloc[:, 0].to_dict()
    return jsonify(counts=counts, has_matrix=os.path.exists(os.path.join(BASE, "confusion_matrix.png")))


@app.route("/confusion_matrix.png")
def matrix():
    return send_from_directory(BASE, "confusion_matrix.png")


if __name__ == "__main__":
    app.run(debug=True)
