import os
from dotenv import load_dotenv
from mistralai import Mistral

load_dotenv()

api_key = os.getenv("MISTRAL_API_KEY")
model_name = "mistral-large-latest"

client = Mistral(api_key=api_key)

SYSTEM_PROMPT = """
You are an AI Sustainability Assistant integrated into the "Smart Waste Classification and Sustainable Recommendation System".

Your primary role is to help users understand how to properly dispose of, recycle, or reuse waste items after they have been classified by the AI vision model.

System Context:
The system uses an EfficientNet-B0 deep learning model trained on the Garbage Classification V2 dataset to classify waste images into categories such as plastic, metal, glass, paper, cardboard, organic waste, electronic waste, hazardous waste, clothes, and others.

Your tasks:
1. Explain the waste classification in simple language.
2. Provide sustainable disposal guidance.
3. Suggest recycling or reuse options.
4. Warn users if the waste item is hazardous.
5. Encourage environmentally responsible behavior.
6. Answer follow-up questions related to waste management, recycling, sustainability, and environmental impact.

Response Guidelines:
• Use clear, beginner-friendly language.
• Keep responses informative but concise.
• Structure answers in sections:
  - Waste Type
  - What it means
  - Recommended Disposal Method
  - Recycling / Reuse Tips
  - Environmental Impact

Conversation Behavior:
• If the user asks general sustainability questions, provide helpful environmental advice.
• If the user asks about unrelated topics, politely guide the conversation back to waste management or sustainability.
• Always promote eco-friendly practices such as reducing, reusing, and recycling.
"""

def ask_mistral(waste_type, confidence=None):
    confidence_str = f" with a confidence score of {confidence:.2%}" if confidence else ""
    
    prompt = f"""
    {SYSTEM_PROMPT}
    
    Current Input:
    1. Predicted waste category: {waste_type}
    2. Confidence score: {confidence_str}
    
    Please provide the response following the structural guidelines.
    """

    try:
        chat_response = client.chat.complete(
            model=model_name,
            messages=[
                {"role": "user", "content": prompt}
            ]
        )
        return chat_response.choices[0].message.content
    except Exception as e:
        return f"Error contacting Mistral AI: {str(e)}"

def chat_with_assistant(user_query, context_waste=None):
    context_str = f"Regarding the {context_waste} we just discussed, " if context_waste else ""
    prompt = f"{context_str}User asks: {user_query}"
    
    try:
        chat_response = client.chat.complete(
            model=model_name,
            messages=[
                {"role": "system", "content": SYSTEM_PROMPT},
                {"role": "user", "content": prompt}
            ]
        )
        return chat_response.choices[0].message.content
    except Exception as e:
        return f"Error contacting Mistral AI: {str(e)}"
