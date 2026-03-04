# EcoSense AI: Smart Waste Classification & Sustainable Guidance

EcoSense AI is a state-of-the-art waste management framework that combines **EfficientNet-B0** computer vision with **Mistral AI** for intelligent sustainability decision support.

## Features
- 🚀 **Real-time Waste Classification**: Detects 10 categories of waste (Plastic, Metal, Glass, etc.).
- 🤖 **AI Sustainability Expert**: Context-aware disposal and recycling recommendations via Mistral Large.
- 💬 **Interactive Chat**: Ask follow-up questions about waste management and eco-friendly tips.
- ✨ **Premium UI**: Modern dark-mode interface with glassmorphism and smooth animations.

## Setup Instructions

1. **Install Dependencies**:
   ```bash
   pip install -r requirements.txt
   ```

2. **API Configuration**:
   - Create a `.env` file in the root directory.
   - Add your [Mistral API Key](https://console.mistral.ai/):
     ```env
     MISTRAL_API_KEY=your_actual_api_key_here
     ```

3. **Model Weights**:
   - The system expects a trained model at `model/waste_model.h5`.
   - If not present, the system will use a **Smart Fallback**.

4. **Training (Optional)**:
   - Organize your **Garbage Classification V2** dataset into a `dataset/` folder with subdirectories for each category.
   - Run the training script:
     ```bash
     python train.py
     ```
   - This will fine-tune **EfficientNet-B0** and save the best weights to `model/waste_model.h5`.

5. **Run the Application**:
   ```bash
   python app.py
   ```
   Open `http://127.0.0.1:5000` in your browser.

## Tech Stack
- **Backend**: Flask (Python)
- **Deep Learning**: TensorFlow, EfficientNet-B0
- **LLM**: Google Gemini 1.5 Flash
- **Frontend**: Vanilla HTML5, CSS3 (Glassmorphism), JavaScript (ES6+)
