
import os
import json
import numpy as np
from flask import Flask, render_template, request, jsonify
from PIL import Image
from tensorflow.keras.models import load_model

app = Flask(__name__)

# Project folders
BASE_DIR = os.path.dirname(os.path.abspath(__file__))
MODEL_DIR = os.path.join(BASE_DIR, "model")


#MODEL_PATH = os.path.join(MODEL_DIR, "plant_model.keras")
MODEL_PATH = os.path.join(MODEL_DIR, "plant_model.h5")
CLASS_NAMES_PATH = os.path.join(MODEL_DIR, "class_names.json")

# Maximum upload size: 10 MB
app.config["MAX_CONTENT_LENGTH"] = 10 * 1024 * 1024

# Load trained AI model
print("Loading FarmersAI model...")
model = load_model(MODEL_PATH, compile=False)
print("FarmersAI model loaded successfully!")

# Load disease class names
with open(CLASS_NAMES_PATH, "r") as file:
    class_names = json.load(file)

print("FarmersAI model loaded successfully!")


def get_advice(disease):
    """Return basic guidance based on the predicted class."""

    if "healthy" in disease.lower():
        return (
            "The leaf appears healthy. Continue regular watering, "
            "proper nutrition, and crop monitoring."
        )

    return (
        "A possible plant disease was detected. Remove severely "
        "affected leaves where appropriate, avoid unnecessary leaf "
        "wetness, and consult a local agricultural expert for "
        "confirmation and treatment advice."
    )


@app.route("/")
def home():
    return render_template("index.html")


@app.route("/predict", methods=["POST"])
def predict():

    if "image" not in request.files:
        return jsonify({"error": "Please upload a plant image."}), 400

    file = request.files["image"]

    if file.filename == "":
        return jsonify({"error": "No image selected."}), 400

    try:
        # Open image and convert to RGB
        image = Image.open(file.stream).convert("RGB")

        # Resize to the model's expected input size
        image = image.resize((224, 224))

        # Convert image to an array (0-255).
        # The model already contains its own Rescaling layer.
        image_array = np.array(image, dtype=np.float32)

        # Add batch dimension
        image_array = np.expand_dims(image_array, axis=0)

        # Predict
        predictions = model.predict(image_array, verbose=0)

        predicted_index = int(np.argmax(predictions[0]))
        confidence = float(predictions[0][predicted_index]) * 100

        disease = class_names[predicted_index]

        if confidence < 50:
            status = "Uncertain Prediction"
            advice = (
                "The model is not sufficiently confident. Please upload "
                "a clearer leaf image and seek expert confirmation."
            )
        elif "healthy" in disease.lower():
            status = "Healthy Plant"
            advice = get_advice(disease)
        else:
            status = "Possible Disease Detected"
            advice = get_advice(disease)

        return jsonify({
            "status": status,
            "disease": disease,
            "confidence": round(confidence, 2),
            "advice": advice
        })

    except Exception as e:
        print("Prediction error:", str(e))
        return jsonify({
            "error": "Could not analyze this image. Please try another image."
        }), 500


@app.errorhandler(413)
def file_too_large(error):
    return jsonify({
        "error": "Image is too large. Maximum allowed size is 10 MB."
    }), 413


if __name__ == "__main__":
    app.run(host="0.0.0.0", port=5000, debug=False)
