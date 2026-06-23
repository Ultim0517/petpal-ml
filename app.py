"""
PetPal ML API
=============
Serves a Logistic Regression model that predicts adoption likelihood for a pet.
Run with:  python app.py   (port 5000)
The model is trained on synthetic data mirroring PetPal's schema; swap in real
data from your MySQL export by changing the `train_model()` function below.
"""

from flask import Flask, request, jsonify
from flask_cors import CORS
import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import LabelEncoder, StandardScaler
from sklearn.model_selection import train_test_split
from sklearn.metrics import accuracy_score, classification_report
import json

app = Flask(__name__)
CORS(app)  # Allow requests from your PHP site

# ── Training Data ────────────────────────────────────────────────────────────
# Replace / augment with real data from your MySQL export.
# Columns: species, age_months, favorites, adopted (0/1)
TRAINING_DATA = [
    # species,     age_months, favorites, adopted
    ("Dog",        12,         3,         1),
    ("Dog",        24,         5,         1),
    ("Dog",        48,         1,         0),
    ("Dog",        6,          4,         1),
    ("Dog",        60,         0,         0),
    ("Cat",        12,         2,         1),
    ("Cat",        36,         1,         0),
    ("Cat",        8,          3,         1),
    ("Cat",        48,         0,         0),
    ("Cat",        6,          5,         1),
    ("Rabbit",     6,          1,         1),
    ("Rabbit",     12,         0,         0),
    ("Rabbit",     18,         2,         1),
    ("Rabbit",     24,         0,         0),
    ("Other",      9,          1,         0),
    ("Other",      12,         2,         1),
    ("Other",      36,         0,         0),
    ("Dog",        3,          6,         1),
    ("Dog",        72,         0,         0),
    ("Cat",        3,          4,         1),
    ("Cat",        72,         0,         0),
    ("Rabbit",     3,          3,         1),
    ("Dog",        18,         2,         1),
    ("Cat",        18,         1,         0),
]

# ── Model Training ───────────────────────────────────────────────────────────
species_encoder = LabelEncoder()
scaler = StandardScaler()
model = LogisticRegression(random_state=42, max_iter=1000)

def train_model():
    species   = [row[0] for row in TRAINING_DATA]
    ages      = np.array([row[1] for row in TRAINING_DATA], dtype=float)
    favorites = np.array([row[2] for row in TRAINING_DATA], dtype=float)
    labels    = np.array([row[3] for row in TRAINING_DATA])

    enc_species = species_encoder.fit_transform(species).reshape(-1, 1)
    X = np.hstack([enc_species, ages.reshape(-1, 1), favorites.reshape(-1, 1)])
    X_scaled = scaler.fit_transform(X)

    X_train, X_test, y_train, y_test = train_test_split(
        X_scaled, labels, test_size=0.2, random_state=42
    )
    model.fit(X_train, y_train)

    y_pred = model.predict(X_test)
    acc = accuracy_score(y_test, y_pred)
    report = classification_report(y_test, y_pred, output_dict=True, zero_division=0)
    print(f"[PetPal ML] Model trained. Accuracy: {acc:.2f}")
    return acc, report

train_accuracy, train_report = train_model()

# ── Routes ───────────────────────────────────────────────────────────────────

@app.route('/health', methods=['GET'])
def health():
    return jsonify({"status": "ok", "model": "LogisticRegression"})


@app.route('/predict', methods=['POST'])
def predict():
    """
    Predict adoption likelihood for a single pet.
    Body (JSON):
      { "species": "Dog", "age_months": 12, "favorites": 3 }
    Returns:
      { "adopted": 1, "probability": 0.87, "label": "High Likelihood" }
    """
    data = request.get_json(force=True)

    required = ['species', 'age_months', 'favorites']
    for field in required:
        if field not in data:
            return jsonify({"error": f"Missing field: {field}"}), 400

    species_input = data['species']

    # Handle unseen species gracefully
    known_species = list(species_encoder.classes_)
    if species_input not in known_species:
        species_input = "Other"
        if "Other" not in known_species:
            species_encoder.classes_ = np.append(species_encoder.classes_, "Other")

    enc = species_encoder.transform([species_input])[0]
    age = float(data['age_months'])
    favs = float(data['favorites'])

    X = scaler.transform([[enc, age, favs]])
    pred = int(model.predict(X)[0])
    prob = float(model.predict_proba(X)[0][1])

    label = (
        "High Likelihood"   if prob >= 0.70 else
        "Moderate Likelihood" if prob >= 0.45 else
        "Low Likelihood"
    )

    return jsonify({
        "adopted":     pred,
        "probability": round(prob, 4),
        "label":       label,
        "inputs": {
            "species":    data['species'],
            "age_months": age,
            "favorites":  favs,
        }
    })


@app.route('/predict_batch', methods=['POST'])
def predict_batch():
    """
    Predict for multiple pets at once.
    Body: { "pets": [ {"id":1,"species":"Dog","age_months":12,"favorites":3}, ... ] }
    """
    data = request.get_json(force=True)
    pets = data.get('pets', [])
    results = []

    for pet in pets:
        species_input = pet.get('species', 'Other')
        known_species = list(species_encoder.classes_)
        if species_input not in known_species:
            species_input = "Other" if "Other" in known_species else known_species[0]

        enc  = species_encoder.transform([species_input])[0]
        age  = float(pet.get('age_months', 12))
        favs = float(pet.get('favorites', 0))

        X    = scaler.transform([[enc, age, favs]])
        pred = int(model.predict(X)[0])
        prob = float(model.predict_proba(X)[0][1])

        results.append({
            "id":          pet.get('id'),
            "name":        pet.get('name', ''),
            "adopted":     pred,
            "probability": round(prob, 4),
            "label":       (
                "High"     if prob >= 0.70 else
                "Moderate" if prob >= 0.45 else
                "Low"
            ),
        })

    return jsonify({"predictions": results})


@app.route('/model_info', methods=['GET'])
def model_info():
    """Returns model metadata and training performance."""
    return jsonify({
        "algorithm":       "Logistic Regression",
        "features":        ["species (encoded)", "age_months", "favorites"],
        "target":          "adopted (0 = not adopted, 1 = adopted)",
        "training_samples": len(TRAINING_DATA),
        "accuracy":        round(train_accuracy, 4),
        "classes":         list(species_encoder.classes_),
        "coefficients":    model.coef_[0].tolist(),
        "intercept":       float(model.intercept_[0]),
        "note":            "Trained on synthetic seed data. Replace TRAINING_DATA with real MySQL export for production."
    })


if __name__ == '__main__':
    app.run(debug=True, host='0.0.0.0', port=5000)
