import requests
import base64
import json
import os

IMAGE_PATH = "inputs/question.png"
OUTPUT_PATH = "outputs/vision_result.json"

def analyze_image():
    print("Reading image...")
    
    # encode image to base64
    with open(IMAGE_PATH, "rb") as image_file:
        image_data = base64.b64encode(image_file.read()).decode("utf-8")
        
    print("Extracting math equation via Ollama vision...")
    
    # call local API
    response = requests.post(
        "http://localhost:11434/api/generate",
        json={
            "model": "qwen2.5vl:3b",
            "prompt": """
            Look at this physics question.
            Extract the exact displacement equation.
            What do we need to calculate?
            Return only valid JSON format:
            {
                "equation": "",
                "objective": ""
            }
            """,
            "images": [image_data],
            "stream": False
        }
    )
    
    result = response.json()
    ai_response = result.get("response", "")
    
    # extract json from raw text
    try:
        json_start = ai_response.find('{')
        json_end = ai_response.rfind('}') + 1
        parsed_result = json.loads(ai_response[json_start:json_end])
    except Exception as e:
        print("JSON parsing failed. Raw text:", ai_response)
        parsed_result = {"error": "Failed to parse"}
        
    # save output
    os.makedirs(os.path.dirname(OUTPUT_PATH), exist_ok=True)
    with open(OUTPUT_PATH, "w", encoding="utf-8") as f:
        json.dump(parsed_result, f, indent=4, ensure_ascii=False)
        
    print("Done! Saved vision data.")

if __name__ == "__main__":
    analyze_image()
