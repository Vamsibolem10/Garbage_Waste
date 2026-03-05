import os
import tensorflow as tf
import numpy as np
from utils.preprocess import preprocess_image
from utils.mistral_ai import ask_mistral
from dotenv import load_dotenv

# Load env variables
load_dotenv()

print("--- DIAGNOSTIC TEST ---")

# 1. Test Mistral AI
print("\n[1/3] Testing Mistral AI...")
api_key = os.getenv("MISTRAL_API_KEY")
if not api_key:
    print("FAILED: MISTRAL_API_KEY not found in .env")
else:
    print(f"API Key exists: {api_key[:5]}...{api_key[-5:]}")
    try:
        response = ask_mistral("cardboard", 0.95)
        if "Error" in response:
            print(f"FAILED: {response}")
        else:
            print("SUCCESS: AI Responded accurately.")
    except Exception as e:
        print(f"FAILED: Exception during AI call: {e}")

# 2. Test Model Loading
print("\n[2/3] Testing Model Loading...")
model_path = "model/waste_model.h5"
if not os.path.exists(model_path):
    print(f"FAILED: {model_path} not found!")
else:
    try:
        model = tf.keras.models.load_model(model_path)
        print("SUCCESS: Model loaded.")
        
        # 3. Test dummy inference
        print("\n[3/3] Testing Inference...")
        dummy_input = np.random.rand(1, 224, 224, 3).astype(np.float32)
        prediction = model.predict(dummy_input, verbose=0)
        print(f"SUCCESS: Inference worked. Shape: {prediction.shape}")
        
    except Exception as e:
        print(f"FAILED: Exception during model load/inference: {e}")

print("\n--- DIAGNOSTICS COMPLETE ---")
