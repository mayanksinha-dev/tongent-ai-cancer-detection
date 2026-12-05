with open("labels.txt", "r") as f:
    class_names = [
        line.strip().split(" ", 1)[1]
        for line in f.readlines()
    ]
from flask import Flask, request, jsonify
from tensorflow.keras.models import load_model
from PIL import Image, ImageOps
from flask_cors import CORS
import numpy as np

app = Flask(__name__)
CORS(app)
@app.route("/")
def home():

    return "TongueAI Backend Running 🚀"

model = load_model("keras_model.h5")

class_names = [
    "cancer",
    "non cancer"
]

@app.route("/predict", methods=["POST"])
def predict():

    file = request.files["image"]

    data = np.ndarray(
        shape=(1,224,224,3),
        dtype=np.float32
    )

    image = Image.open(file).convert("RGB")

    image = ImageOps.fit(
        image,
        (224,224),
        Image.Resampling.LANCZOS
    )

    image_array = np.asarray(image)

    normalized_image_array = (
        image_array.astype(np.float32) / 127.5
    ) - 1

    data[0] = normalized_image_array

    prediction = model.predict(data)

    index = np.argmax(prediction)
    class_name = class_names[index]

    confidence = float(
        prediction[0][index] * 100
    )

    return jsonify({
    "prediction": class_name,
    "confidence": round(confidence, 2),

    "risk":
    "High" if class_name == "cancer"
    else "Low",

    "condition":
    "Oral Cancer Detected"
    if class_name == "cancer"
    else "No Oral Cancer Detected",

    "recommendation":
    "Consult an oral cancer specialist immediately."
    if class_name == "cancer"
    else "No significant oral cancer indicators detected.",

    "observations":[
        f"AI classified image as {class_name}",
        f"Prediction confidence: {round(confidence,2)}%"
    ],

    "areas":[
        "Tongue Surface Analysis Complete"
    ],

    "all_predictions":{
    "cancer":
    round(float(prediction[0][0] * 100), 2),

    "non_cancer":
    round(float(prediction[0][1] * 100), 2)
}
})

if __name__ == "__main__":
    app.run(debug=True)