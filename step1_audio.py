import json
import os
from faster_whisper import WhisperModel

def extract_timestamps(audio_path, output_json):
    print("Loading whisper model...")
    # init model on cpu
    model = WhisperModel("base", device="cpu", compute_type="int8")

    print("Extracting timestamps...")
    # run transcription
    segments, _ = model.transcribe(audio_path, word_timestamps=True)

    words_data = []
    for segment in segments:
        if segment.words:
            for word in segment.words:
                words_data.append({
                    "word": word.word.strip(),
                    "start": round(word.start, 2),
                    "end": round(word.end, 2)
                })

    # save output
    os.makedirs(os.path.dirname(output_json), exist_ok=True)
    with open(output_json, "w", encoding="utf-8") as f:
        json.dump(words_data, f, indent=4, ensure_ascii=False)

    print(f"Done. Saved {len(words_data)} words.")

if __name__ == "__main__":
    extract_timestamps("inputs/audio.wav", "outputs/timeline.json")
