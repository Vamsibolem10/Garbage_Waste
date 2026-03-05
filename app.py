from flask import Flask, render_template, request, jsonify, url_for
import os
import tensorflow as tf
import numpy as np
from werkzeug.utils import secure_filename

from utils.preprocess import preprocess_image
from utils.mistral_ai import ask_mistral, chat_with_assistant, classify_image_with_mistral

app = Flask(__name__)

UPLOAD_FOLDER = "static/uploads"
os.makedirs(UPLOAD_FOLDER, exist_ok=True)
app.config["UPLOAD_FOLDER"] = UPLOAD_FOLDER

# Load trained model with fallback
MODEL_PATH = "model/waste_model.h5"
model = None
try:
    if os.path.exists(MODEL_PATH):
        model = tf.keras.models.load_model(MODEL_PATH)
        print("Model loaded successfully.")
    else:
        print(f"Warning: Model file not found at {MODEL_PATH}. Using fallback classification.")
except Exception as e:
    print(f"Error loading model: {e}")

# Dynamically detected classes from the dataset folder to ensure zero mismatch
DATASET_PATH = "dataset/original"
if os.path.exists(DATASET_PATH):
    classes = sorted([d for d in os.listdir(DATASET_PATH) if os.path.isdir(os.path.join(DATASET_PATH, d))])
    print(f"Detected {len(classes)} classes: {classes}")
else:
    print(f"CRITICAL WARNING: Dataset path {DATASET_PATH} not found. Using fallback classes.")
    classes = [
        "battery", "biological", "cardboard", "clothes", "glass", 
        "metal", "paper", "plastic", "shoes", "trash"
    ]

@app.route("/", methods=["GET"])
def index():
    return render_template("index.html")

@app.route("/classify", methods=["POST"])
def classify():
    print("\n--- NEW CLASSIFICATION REQUEST ---")
    if "image" not in request.files:
        print("ERROR: No image in request")
        return jsonify({"error": "No image uploaded"}), 400
    
    file = request.files["image"]
    if file.filename == "":
        print("ERROR: Empty filename")
        return jsonify({"error": "No selected file"}), 400

    filename = secure_filename(file.filename)
    filepath = os.path.join(app.config["UPLOAD_FOLDER"], filename)
    file.save(filepath)
    print(f"File saved to {filepath}")

    print("Running Mistral Vision inference...")
    prediction, confidence = classify_image_with_mistral(filepath)
    print(f"Result: {prediction} ({confidence:.2%})")
    
    print(f"Calling Mistral AI for recommendation on {prediction}...")
    recommendation = ask_mistral(prediction, confidence)
    
    response_data = {
        "prediction": prediction,
        "confidence": f"{confidence:.2%}",
        "recommendation": recommendation,
        "image_url": url_for('static', filename='uploads/' + filename)
    }
    print("Request completed successfully.")
    return jsonify(response_data)

@app.route("/chat", methods=["POST"])
def chat():
    data = request.json
    user_query = data.get("query")
    context_waste = data.get("context_waste")
    print(f"Chat request: '{user_query}' (Context: {context_waste})")

    if not user_query:
        return jsonify({"error": "No query provided"}), 400

    response = chat_with_assistant(user_query, context_waste)
    print(f"Chat response generated ({len(response)} chars)")
    return jsonify({"response": response})

if __name__ == "__main__":
    print(f"Starting EcoSense AI server on http://127.0.0.1:5000")
    print(f"Working Directory: {os.getcwd()}")
    app.run(debug=True, use_reloader=False, port=5000)
