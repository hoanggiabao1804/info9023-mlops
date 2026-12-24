"""Flask API for Iris predictions and an in-memory prediction history."""

from itertools import count
from math import isfinite
from threading import Lock

from flask import Flask, jsonify, render_template, request
from sklearn.datasets import load_iris
from sklearn.tree import DecisionTreeClassifier

app = Flask(__name__)

iris = load_iris()
model = DecisionTreeClassifier(max_depth=3, random_state=42)
model.fit(iris.data, iris.target)

past_predictions = {}
next_prediction_id = count(1)
history_lock = Lock()


def get_features():
    """Read and validate four numeric Iris measurements from a JSON request."""
    if not request.is_json:
        return None, (jsonify(error="Content-Type must be application/json"), 400)

    payload = request.get_json(silent=True)
    if not isinstance(payload, dict):
        return None, (jsonify(error="Expected a JSON object"), 400)

    features = payload.get("features")
    if not isinstance(features, list) or len(features) != 4:
        return None, (jsonify(error="features must be a list of four numbers"), 400)

    if any(type(value) not in (int, float) for value in features):
        return None, (jsonify(error="All features must be finite numbers"), 400)

    try:
        numeric_features = [float(value) for value in features]
    except OverflowError:
        return None, (jsonify(error="All features must be finite numbers"), 400)

    if not all(isfinite(value) for value in numeric_features):
        return None, (jsonify(error="All features must be finite numbers"), 400)

    return numeric_features, None


def make_prediction(prediction_id, features):
    class_id = int(model.predict([features])[0])
    return {
        "id": prediction_id,
        "features": features,
        "prediction": class_id,
        "species": str(iris.target_names[class_id]),
    }


@app.get("/")
def index():
    return render_template("index.html")


@app.post("/predict")
def predict():
    features, error = get_features()
    if error:
        return error

    with history_lock:
        prediction_id = next(next_prediction_id)
        result = make_prediction(prediction_id, features)
        past_predictions[prediction_id] = result

    return jsonify(result), 201


@app.get("/past_predictions")
def list_past_predictions():
    with history_lock:
        predictions = [record.copy() for record in past_predictions.values()]
    return jsonify(predictions=predictions)


@app.put("/past_predictions/<int:prediction_id>")
def update_past_prediction(prediction_id):
    with history_lock:
        if prediction_id not in past_predictions:
            return jsonify(error="Prediction not found"), 404

    features, error = get_features()
    if error:
        return error

    result = make_prediction(prediction_id, features)
    with history_lock:
        past_predictions[prediction_id] = result

    return jsonify(result)


if __name__ == "__main__":
    app.run(host="0.0.0.0", port=8080)
