import os
import threading
from pathlib import Path

# Keep TensorFlow CPU usage modest on small hosting instances.
os.environ.setdefault("TF_CPP_MIN_LOG_LEVEL", "2")
os.environ.setdefault("OMP_NUM_THREADS", "1")
os.environ.setdefault("TF_NUM_INTRAOP_THREADS", "1")
os.environ.setdefault("TF_NUM_INTEROP_THREADS", "1")

import numpy as np
from flask import Flask, jsonify, request, send_from_directory
from flask_cors import CORS
from PIL import Image, ImageOps, UnidentifiedImageError

BASE_DIR = Path(__file__).resolve().parent
MODEL_PATH = BASE_DIR / "keras_model.h5"
LABELS_PATH = BASE_DIR / "labels.txt"

app = Flask(__name__)
CORS(app)
app.config["MAX_CONTENT_LENGTH"] = 10 * 1024 * 1024

model = None
model_lock = threading.Lock()
prediction_lock = threading.Lock()

def read_labels():
    try:
        lines = LABELS_PATH.read_text(encoding="utf-8").splitlines()
        labels = []
        for line in lines:
            parts = line.strip().split(maxsplit=1)
            if parts:
                labels.append(parts[-1].strip())
        if len(labels) == 2:
            return labels
    except OSError:
        app.logger.warning("labels.txt could not be read; using fallback class labels")
    return ["cancer", "non cancer"]

class_names = read_labels()

def get_model():
    global model
    if model is None:
        with model_lock:
            if model is None:
                if not MODEL_PATH.is_file():
                    raise FileNotFoundError("keras_model.h5 is missing from the backend root")
                import tensorflow as tf
                tf.config.threading.set_intra_op_parallelism_threads(1)
                tf.config.threading.set_inter_op_parallelism_threads(1)
                from tensorflow.keras.models import load_model
                app.logger.info("Loading TensorFlow model on first prediction")
                model = load_model(str(MODEL_PATH), compile=False)
                app.logger.info("TensorFlow model loaded")
    return model

@app.get("/")
def home():
    return send_from_directory(BASE_DIR / "frontend", "index.html")


@app.get("/<path:filename>")
def frontend_files(filename):
    return send_from_directory(BASE_DIR / "frontend", filename)

@app.get("/health")
def health():
    return jsonify({"status": "healthy", "model_loaded": model is not None}), 200

@app.post("/predict")
def predict():
    if "image" not in request.files:
        return jsonify({"error": "No image uploaded. Expected multipart field 'image'."}), 400
    uploaded = request.files["image"]
    if not uploaded.filename:
        return jsonify({"error": "Empty filename"}), 400
    try:
        image = Image.open(uploaded.stream).convert("RGB")
        image = ImageOps.fit(image, (224, 224), method=Image.Resampling.LANCZOS)
    except (UnidentifiedImageError, OSError, ValueError):
        return jsonify({"error": "Please upload a valid image file."}), 400
    image_array = np.asarray(image, dtype=np.float32)
    data = np.expand_dims((image_array / 127.5) - 1.0, axis=0)
    try:
        loaded_model = get_model()
        with prediction_lock:
            prediction = np.asarray(loaded_model.predict(data, verbose=0)).reshape(-1)
        if prediction.size != 2:
            raise ValueError("Model output must contain exactly two class scores")
        index = int(np.argmax(prediction))
        predicted_label = class_names[index]
        normalized = [label.lower().replace("_", " ").strip() for label in class_names]
        cancer_index = next((i for i, label in enumerate(normalized) if "cancer" in label and "non" not in label), 0)
        non_cancer_index = next((i for i, label in enumerate(normalized) if "non" in label), 1)
        is_cancer_class = index == cancer_index
        confidence = float(prediction[index] * 100)
        cancer_score = float(prediction[cancer_index] * 100)
        non_cancer_score = float(prediction[non_cancer_index] * 100)
        return jsonify({
            "prediction": predicted_label,
            "confidence": round(confidence, 2),
            "risk": "Model flagged for review" if is_cancer_class else "No flag from experimental model",
            "condition": "Potential concern flagged for clinical evaluation" if is_cancer_class else "No cancer flag from the experimental model",
            "recommendation": "Arrange evaluation with a qualified oral healthcare professional." if is_cancer_class else "This experimental result cannot rule out cancer. Seek professional evaluation if you have symptoms or concerns.",
            "observations": [f"AI classified image as {predicted_label}", f"Prediction confidence: {round(confidence, 2)}%"],
            "areas": ["Tongue image analysis completed"],
            "all_predictions": {"cancer": round(cancer_score, 2), "non_cancer": round(non_cancer_score, 2)},
            "disclaimer": "Experimental AI output only. This model is not a validated medical diagnostic tool and cannot diagnose or exclude cancer."
        }), 200
    except Exception as exc:
        app.logger.exception("Prediction failed")
        return jsonify({"error": "Prediction could not be completed. Check backend logs."}), 500

@app.errorhandler(413)
def file_too_large(_error):
    return jsonify({"error": "Image is too large. Maximum upload size is 10 MB."}), 413

if __name__ == "__main__":
    app.run(host="0.0.0.0", port=int(os.environ.get("PORT", "5000")), debug=False)
