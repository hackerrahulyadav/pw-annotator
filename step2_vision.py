import cv2
import pytesseract
import json
import os

def run_ocr(image, config):
    data = pytesseract.image_to_data(
        image,
        config=config,
        output_type=pytesseract.Output.DICT
    )

    results = []
    for i in range(len(data["text"])):
        word = data["text"][i].strip()

        try:
            confidence = float(data["conf"][i])
        except (ValueError, TypeError):
            continue

        if word and confidence >= 30:
            results.append({
                "word": word,
                "confidence": confidence,
                "x": int(data["left"][i]),
                "y": int(data["top"][i]),
                "width": int(data["width"][i]),
                "height": int(data["height"][i])
            })
    return results

def extract_coordinates(image_path, output_json, debug_image):
    print("Reading image...")
    img = cv2.imread(image_path)

    if img is None:
        raise FileNotFoundError(f"Image not found: {image_path}")

    gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)

    # apply clahe for contrast
    enhanced = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8, 8)).apply(gray)
    inverted = cv2.bitwise_not(enhanced)

    print("Running OCR...")
    config = "--oem 3 --psm 11"
    normal_results = run_ocr(enhanced, config)
    inverted_results = run_ocr(inverted, config)

    # pick the better ocr result
    normal_score = sum(x["confidence"] for x in normal_results) / len(normal_results) if normal_results else 0
    inverted_score = sum(x["confidence"] for x in inverted_results) / len(inverted_results) if inverted_results else 0

    if inverted_score > normal_score:
        words_spatial = inverted_results
        print("Using inverted OCR")
    else:
        words_spatial = normal_results
        print("Using normal OCR")

    # save json
    os.makedirs(os.path.dirname(output_json), exist_ok=True)
    with open(output_json, "w", encoding="utf-8") as f:
        json.dump(words_spatial, f, indent=4, ensure_ascii=False)

    # draw debug boxes
    debug = img.copy()
    for item in words_spatial:
        x, y, w, h = item["x"], item["y"], item["width"], item["height"]
        cv2.rectangle(debug, (x, y), (x + w, y + h), (0, 255, 0), 2)

    cv2.imwrite(debug_image, debug)
    print(f"Done. Found {len(words_spatial)} words.")

if __name__ == "__main__":
    extract_coordinates("inputs/question.png", "outputs/spatial.json", "outputs/debug_boxes.png")
