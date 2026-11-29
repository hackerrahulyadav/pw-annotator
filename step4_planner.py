import requests
import json
import os
import re

def generate_plan():
    print("Loading data...")

    with open("outputs/vision_result.json", "r") as f:
        vision_data = json.load(f)

    with open("outputs/timeline.json", "r") as f:
        timeline = json.load(f)

    transcript = " ".join(w.get("word", "") for w in timeline if w.get("word"))

    print("Building solution steps...")

    prompt = f"""
    Solve this physics problem step by step like a teacher on a board.
    Keep each line short (5-6 steps total): given equation, v = ds/dt, condition, solve for t, final answer.

    Question: {json.dumps(vision_data)}
    Transcript: {transcript}

    Return only JSON, no markdown:
    {{
        "annotations": [
            {{"content": "Given: s = 6t^2 - t^3"}},
            {{"content": "v = ds/dt = 12t - 3t^2"}},
            {{"content": "..."}}
        ]
    }}
    """

    response = requests.post(
        "http://localhost:11434/api/generate",
        json={
            "model": "qwen2.5:3b",
            "prompt": prompt,
            "stream": False
        }
    )

    ai_response = response.json().get("response", "").strip()
    # strip markdown fences if present
    cleaned = re.sub(r"^```(?:json)?\s*|\s*```$", "", ai_response, flags=re.MULTILINE).strip()

    plan = {"annotations": []}
    try:
        start = cleaned.find("{")
        end = cleaned.rfind("}") + 1
        if start != -1 and end > start:
            parsed = json.loads(cleaned[start:end])
            if isinstance(parsed.get("annotations"), list) and len(parsed["annotations"]) > 0:
                plan = parsed
            else:
                print("No steps returned:", ai_response)
        else:
            print("Bad JSON format:", ai_response)
    except Exception as e:
        print("Parse error:", e)
        print("Raw response:", ai_response)

    # save output plan
    output_path = "outputs/annotation_plan.json"
    os.makedirs(os.path.dirname(output_path), exist_ok=True)
    with open(output_path, "w", encoding="utf-8") as f:
        json.dump(plan, f, indent=4, ensure_ascii=False)

    print(f"Saved {len(plan['annotations'])} steps.")

if __name__ == "__main__":
    generate_plan()
