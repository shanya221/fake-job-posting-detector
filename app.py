from flask import Flask, request, jsonify, send_file
import pickle
import re
import string
from scipy.sparse import hstack
import numpy as np
import json
# Load saved model and vectorizer
model = pickle.load(open("model.pkl", "rb"))
vectorizer = pickle.load(open("vectorizer.pkl", "rb"))

app = Flask(__name__)


# ==============================
# TEXT CLEANING FUNCTION
# ==============================

def clean_text(text):
    text = text.lower()
    text = re.sub(r'\n', ' ', text)
    text = re.sub(r'\d+', '', text)
    text = text.translate(str.maketrans('', '', string.punctuation))
    text = re.sub(r'\s+', ' ', text).strip()
    return text


# ==============================
# ROUTE FOR MAIN PAGE
# ==============================

@app.route("/")
def home():
    return send_file("index.html")


# ==============================
# PREDICTION ROUTE
# ==============================

@app.route("/predict", methods=["POST"])
def predict():
    data = request.json

    title = data["title"]
    description = data["description"]
    requirements = data["requirements"]
    telecommuting = int(data["telecommuting"])
    has_logo = int(data["has_logo"])
    has_questions = int(data["has_questions"])

    # Combine text (same as training)
    combined_text = title + " " + description + " " + requirements
    combined_text = clean_text(combined_text)

    # Vectorize text
    text_vector = vectorizer.transform([combined_text])

    # Add numeric features
    numeric_features = np.array([[telecommuting, has_logo, has_questions]])
    final_features = hstack([text_vector, numeric_features])

    # Predict
    prediction = model.predict(final_features)[0]
    probability = model.predict_proba(final_features)[0][prediction]

    result = "Real Job" if prediction == 0 else "Fake Job"

    return jsonify({
        "prediction": result,
        "confidence": round(float(probability) * 100, 2)
    })


# ==============================
@app.route("/evaluation")
def evaluation():
    with open("metrics.json", "r") as f:
        metrics = json.load(f)

    return jsonify(metrics)

@app.route("/evaluation_page")
def evaluation_page():
    return send_file("evaluation.html")


if __name__ == "__main__":
    app.run(debug=True)