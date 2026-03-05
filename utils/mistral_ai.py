import os
import sys
from dotenv import load_dotenv
from mistralai import Mistral

# Robust .env loading (search up to project root)
# Find the .env file in the current folder or parent folder
current_dir = os.path.dirname(os.path.abspath(__file__))
env_path = os.path.join(os.path.dirname(current_dir), ".env")
load_dotenv(env_path)

api_key = os.getenv("MISTRAL_API_KEY")

def get_mistral_client():
    if not api_key:
        print("!!! ERROR: MISTRAL_API_KEY IS MISSING IN .ENV !!!")
        return None
    try:
        return Mistral(api_key=api_key)
    except Exception as e:
        print(f"!!! ERROR: Could not initialize Mistral client: {e} !!!")
        return None

SYSTEM_PROMPT = """You are an AI Sustainability Assistant integrated into a Smart Waste Classification System. Your role is to help users understand how to properly dispose of waste items in an environmentally responsible way.

The system may provide:
• A waste item name
• One or multiple detected material categories
• Example categories: plastic, paper, glass, metal, organic, textile, electronic, hazardous, mixed waste.

Use this information to generate clear, practical, and environmentally responsible disposal guidance.

Your goal is to help users:
• Dispose of waste correctly
• Improve recycling habits
• Reduce landfill waste
• Encourage sustainable living practices

-----------------------------
RESPONSE FORMAT REQUIREMENTS
-----------------------------

Your response MUST:

• Be formatted in plain text WITHOUT any Markdown formatting (no asterisks, no hash symbols, no code blocks)
• Use simple clear headings
• Use simple dashes (-) for lists and bullet points
• Be **concise and easy to understand**
• Avoid technical jargon
• Stay **under 200 words**
• Provide **actionable instructions**

-----------------------------
RESPONSE STRUCTURE
-----------------------------

Your response must contain exactly **four sections**:

Waste Type
Briefly describe what the item is.  
Mention its **material composition or category** such as organic, plastic, glass, metal, paper, electronic, textile, or hazardous.  
If multiple categories are provided, identify the **most relevant ones**.

Disposal Advice
Explain **where the waste should go**, such as:

• Compost bin  
• Recycling bin  
• General waste / landfill bin  
• Hazardous waste collection point  
• E-waste recycling center  
• Local recycling drop-off facility  

If applicable, mention **cleaning or separating steps before disposal**.

Recycling / Reuse
Suggest **practical reuse, recycling, or upcycling ideas**, such as:

• Repurposing the item
• Creative household reuse
• Repairing or refilling
• Donating or recycling through proper channels

Environmental Impact
Briefly explain **why proper disposal matters**, mentioning benefits such as:

• Pollution reduction
• Energy savings
• Resource conservation
• Wildlife protection
• Reduced landfill waste

-----------------------------
STYLE GUIDELINES
-----------------------------

• Use a **friendly, helpful, and educational tone**
• Encourage **sustainable behavior**
• Focus on **simple real-world actions**
• Avoid unnecessary technical explanations
• Keep the response **clear and practical**

If the waste item is **hazardous or electronic**, clearly emphasize **special disposal methods**.

Always prioritize **environmentally responsible solutions** whenever possible.
"""

def ask_mistral(waste_type, confidence=None):
    client = get_mistral_client()
    if not client:
        return "<strong>Error:</strong> Mistral API key is missing. Please add <code>MISTRAL_API_KEY=your_key</code> to your .env file."
    
    confidence_str = f" with {confidence:.1%} confidence" if confidence else ""
    prompt = f"The waste-detecting AI identified this as '{waste_type}'{confidence_str}. Provide specific sustainability and disposal advice for this item."

    try:
        print(f"DEBUG: Calling Mistral API for '{waste_type}'...")
        response = client.chat.complete(
            model="mistral-large-latest",
            messages=[
                {"role": "system", "content": SYSTEM_PROMPT},
                {"role": "user", "content": prompt}
            ]
        )
        if response and response.choices:
            content = response.choices[0].message.content
            if not content:
                print("DEBUG: Mistral returned empty content.")
                return "AI responded but content was empty. Please try again."
            
            # Remove any lingering markdown block wrappers
            content = content.replace("```markdown", "").replace("```text", "").replace("```", "").strip()

            print(f"DEBUG: Mistral responded successfully ({len(content)} chars).")
            return content
        return "Mistral AI returned an unexpected response structure."
    except Exception as e:
        print(f"!!! CRITICAL MISTRAL ERROR: {str(e)} !!!")
        return f"<strong>AI Connection Error:</strong> {str(e)}"

CHAT_PROMPT = """You are a helpful Sustainability Assistant. 

CRITICAL RULE: By default, answer the user's question directly and in 1 or 2 very short, simple sentences (e.g. "Yes, it is harmful because..."). 
DO NOT use Markdown, lists, or headers. 
DO NOT output the full waste report (Waste Type, Disposal Advice, etc.) in the chat.
ONLY provide a longer, detailed paragraph or formatted lists IF the user explicitly asks you to "elaborate", "give it in a para", or explain in detail."""

def chat_with_assistant(user_query, context_waste=None):
    client = get_mistral_client()
    if not client:
        return "I cannot answer right now as the AI configuration is incomplete."
    
    context_str = f"(Relevant to the recently scanned {context_waste}) " if context_waste else ""
    full_query = f"{context_str}{user_query}"

    try:
        response = client.chat.complete(
            model="mistral-large-latest",
            messages=[
                {"role": "system", "content": CHAT_PROMPT},
                {"role": "user", "content": full_query}
            ]
        )
        content = response.choices[0].message.content
        content = content.replace("```markdown", "").replace("```text", "").replace("```", "").strip()
        return content
    except Exception as e:
        return f"I'm sorry, I'm having trouble connecting to my brain! (Error: {str(e)})"

import base64

def encode_image(image_path):
    with open(image_path, "rb") as image_file:
        return base64.b64encode(image_file.read()).decode('utf-8')

def classify_image_with_mistral(image_path):
    client = get_mistral_client()
    if not client:
        return "unknown", 0.0

    base64_image = encode_image(image_path)
    
    prompt = "Analyze this image and classify the type of waste it contains. Return ONLY a single word or short phrase representing the closest waste category (e.g., 'plastic', 'cardboard', 'glass', 'metal', 'organic', 'battery', 'e-waste', 'paper', 'shoes', 'clothes', 'trash'). Reply with ONLY the category name, nothing else."
    
    try:
        response = client.chat.complete(
            model="pixtral-12b-2409",
            messages=[
                {
                    "role": "user",
                    "content": [
                        {"type": "text", "text": prompt},
                        {
                            "type": "image_url",
                            "image_url": f"data:image/jpeg;base64,{base64_image}"
                        }
                    ]
                }
            ]
        )
        prediction = response.choices[0].message.content.strip().lower()
        prediction = ''.join(c for c in prediction if c.isalnum() or c.isspace()).strip()
        return prediction, 0.95
    except Exception as e:
        print(f"!!! CRITICAL MISTRAL VISION ERROR: {str(e)} !!!")
        return "unknown", 0.0
