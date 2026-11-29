# PW Annotator

Automated physics video generation pipeline that extracts audio word timestamps, OCR spatial coordinates, equation/objective context via local vision/LLM models (`qwen2.5vl:3b` and `qwen2.5:3b` via Ollama), and renders an annotated video with audio.

## Pipeline Steps

1. `step1_audio.py` — Transcribes `inputs/audio.wav` with word timestamps into `outputs/timeline.json`.
2. `step2_vision.py` — Extracts word coordinates from `inputs/question.png` via OpenCV and Tesseract into `outputs/spatial.json`.
3. `step3_ai_vision.py` — Analyzes `inputs/question.png` using `qwen2.5vl:3b` into `outputs/vision_result.json`.
4. `step4_planner.py` — Generates step-by-step board annotations using `qwen2.5:3b` into `outputs/annotation_plan.json`.
5. `step5_dynamic_video.py` — Renders word highlights and progressive solution text, then merges audio into `outputs/PW_Fully_Automated.mp4`.

## Setup & Usage

- **Ollama is required:** Video generation will not run without Ollama installed and running locally, along with `qwen2.5vl:3b` and `qwen2.5:3b` pulled (`ollama pull qwen2.5vl:3b` and `ollama pull qwen2.5:3b`).
- Install Python dependencies in your virtual environment (`faster-whisper`, `opencv-python`, `pytesseract`, `requests`) and ensure `ffmpeg` and `tesseract` are available.
- Place `question.png` and `audio.wav` inside `inputs/`.

Run the pipeline in order:

```bash
python3 step1_audio.py
python3 step2_vision.py
python3 step3_ai_vision.py
python3 step4_planner.py
python3 step5_dynamic_video.py