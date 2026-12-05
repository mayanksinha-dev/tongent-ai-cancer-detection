import os

# Configure CPU usage before importing TensorFlow
os.environ["TF_CPP_MIN_LOG_LEVEL"] = "2"
os.environ["OMP_NUM_THREADS"] = "2"
os.environ["TF_NUM_INTRAOP_THREADS"] = "2"
os.environ["TF_NUM_INTEROP_THREADS"] = "1"

import threading
import numpy as np
import tensorflow as tf

from flask import Flask, request, jsonify
from flask_cors import CORS
from tensorflow.keras.models import load_model
from PIL import Image, ImageOps

app = Flask(__name__)
CORS(app)

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
MODEL_PATH = os.path.join(BASE_DIR, "keras_model.h5")
LABELS_PATH = os.path.join(BASE_DIR, "labels.txt")

# TensorFlow CPU configuration
tf.config.threading.set_intra_op_parallelism_threads(2)
tf.config.threading.set_inter_op_parallelism_threads(1)

# Read labels once
try:
    with open(LABELS_PATH, "r") as f:
        class_names = []

        for line in f:
            parts = line.strip().split(maxsplit=1)
            if parts:
                class_names.append(parts[-1].strip())

except FileNotFoundError:
    class_names = ["cancer", "non cancer"]

if len(class_names) != 2:
    class_names = ["cancer", "non cancer"]

# Lazy model loading
model = None
model_lock = threading.Lock()
prediction_lock = threading.Lock()


def get_model():
    global model

    if model is None:
        with model_lock:
            if model is None:
                if not os.path.exists(MODEL_PATH):
                    raise FileNotFoundError("keras_model.h5 not found")

                print("Loading TensorFlow model...", flush=True)

                model = load_model(
                    MODEL_PATH,
                    compile=False
                )

                print("TensorFlow model loaded successfully!", flush=True)

    return model


@app.route("/")
def home():
    return jsonify({
        "status": "online",
        "message": "Tongent AI Backend Running"
    })


@app.route("/health")
def health():
    return jsonify({
        "status": "healthy",
        "model_loaded": model is not None
    })


@app.route("/predict", methods=["POST"])
def predict():

    try:
        if "image" not in request.files:
            return jsonify({"error": "No image uploaded"}), 400

        file = request.files["image"]

        if not file.filename:
            return jsonify({"error": "Empty filename"}), 400

        # Load and preprocess image
        image = Image.open(file.stream).convert("RGB")

        image = ImageOps.fit(
            image,
            (224, 224),
            method=Image.Resampling.LANCZOS
        )

        image_array = np.asarray(image, dtype=np.float32)

        normalized_image = (image_array / 127.5) - 1

        data = np.expand_dims(normalized_image, axis=0)

        # Load model only once
        loaded_model = get_model()

        # Serialize inference to avoid concurrent model predictions
        with prediction_lock:
            prediction = loaded_model.predict(data, verbose=0)

        prediction = np.asarray(prediction).reshape(-1)

        if len(prediction) != 2:
            raise ValueError("Unexpected model output. Expected two classes.")

        index = int(np.argmax(prediction))
        class_name = class_names[index]

        confidence = float(prediction[index] * 100)

        normalized_name = class_name.lower().replace(" ", "_")
        is_cancer = (
            "cancer" in normalized_name
            and "non" not in normalized_name
        )

        cancer_score = float(prediction[
            next(
                i for i, label in enumerate(class_names)
                if "cancer" in label.lower().replace(" ", "_")
                and "non" not in label.lower().replace(" ", "_")
            )
        ] * 100)

        non_cancer_score = float(prediction[
            next(
                i for i, label in enumerate(class_names)
                if "non" in label.lower().replace(" ", "_")
            )
        ] * 100)

        return jsonify({
            "prediction": class_name,
            "confidence": round(confidence, 2),

            "risk": "High" if is_cancer else "Low",

            "condition": (
                "Potential concern flagged for clinical evaluation"
                if is_cancer
                else "No cancer flag from the experimental model"
            ),

            "recommendation": (
                "Seek evaluation from a qualified oral healthcare professional."
                if is_cancer
                else "This result cannot rule out cancer. Consult a qualified "
                     "professional if you have symptoms or concerns."
            ),

            "observations": [
                f"AI classified image as {class_name}",
                f"Prediction confidence: {round(confidence, 2)}%"
            ],

            "areas": [
                "Tongue Surface Analysis Complete"
            ],

            "all_predictions": {
                "cancer": round(cancer_score, 2),
                "non_cancer": round(non_cancer_score, 2)
            },

            "disclaimer": (
                "Experimental AI output only. This model is not a validated "
                "medical diagnostic tool."
            )
        })

    except Exception as e:
        app.logger.exception("Prediction failed")
        return jsonify({
            "error": str(e)
        }), 500


if __name__ == "__main__":
    app.run(host="0.0.0.0", port=5000, debug=False)
