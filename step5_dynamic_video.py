import cv2
import json
import subprocess
import os

def create_video():
    print("Rendering video...")
    img = cv2.imread("inputs/question.png")
    height, width, _ = img.shape
    
    with open("outputs/timeline.json", "r") as f:
        timeline = json.load(f)
    with open("outputs/spatial.json", "r") as f:
        spatial = json.load(f)
    with open("outputs/annotation_plan.json", "r") as f:
        plan = json.load(f)

    fourcc = cv2.VideoWriter_fourcc(*'mp4v')
    temp_video = "outputs/temp_silent.mp4"
    fps = 30
    
    # rough guess when question reading ends
    image_words = {
        sw['word'].strip(",.").lower()
        for sw in spatial
        if len(sw['word'].strip(",.")) > 1
    }
    
    question_end_time = 0.0
    last_match_end = 0.0
    
    for time_word in timeline:
        clean_audio = time_word['word'].strip(",.").lower()
        if clean_audio in image_words:
            # break after long gap once past 18s
            if last_match_end > 0 and (time_word['start'] - last_match_end) > 4.5 and question_end_time >= 18.0:
                break
            question_end_time = time_word['end']
            last_match_end = time_word['end']
            
    print(f"Reading ends at {question_end_time:.2f}s")
    
    # start writing 0.5s after reading ends
    current_write_time = question_end_time + 0.5 
    writing_speed = 15.0 
    
    for ann in plan["annotations"]:
        ann["real_start"] = current_write_time
        time_needed = len(ann["content"]) / writing_speed 
        print(f"Writing: {ann['content']} at {current_write_time:.2f}s")
        current_write_time += time_needed + 2.5 
        
    audio_end = timeline[-1]['end'] if timeline else 0.0
    total_time = max(audio_end, current_write_time) + 3.0
    total_frames = int(total_time * fps)
    
    out = cv2.VideoWriter(temp_video, fourcc, fps, (width, height))
    solution_x = 50
    solution_y = int(height * 0.45) 
    
    for frame_num in range(total_frames):
        current_time = frame_num / fps
        frame = img.copy()
        
        # underline matched words
        for time_word in timeline:
            if current_time >= time_word['start'] and current_time <= (time_word['end'] + 0.5):
                clean_audio = time_word['word'].strip(",.").lower()
                for space_word in spatial:
                    clean_image = space_word['word'].strip(",.").lower()
                    if clean_audio == clean_image:
                        x, y, w, h = space_word['x'], space_word['y'], space_word['width'], space_word['height']
                        progress = 1.0 if current_time >= time_word['end'] else (current_time - time_word['start']) / (time_word['end'] - time_word['start'])
                        cv2.line(frame, (x, y + h + 2), (x + int(w * progress), y + h + 2), (0, 255, 255), 4)
                        break 
        
        # type solution lines
        current_y = solution_y
        for ann in plan["annotations"]:
            start_t = ann["real_start"]
            if current_time >= start_t:
                chars_to_draw = int((current_time - start_t) * writing_speed)
                text = ann["content"]
                if chars_to_draw > len(text):
                    chars_to_draw = len(text)
                visible_text = text[:chars_to_draw]
                cv2.putText(frame, visible_text, (solution_x, current_y), cv2.FONT_HERSHEY_COMPLEX, 1.0, (0, 0, 255), 2)
            current_y += 50 
                        
        out.write(frame)
        
    out.release()
    print("Merging audio...")
    
    final_video = "outputs/PW_Fully_Automated.mp4"
    if os.path.exists(final_video):
        os.remove(final_video)
        
    subprocess.call([
        'ffmpeg', '-y', '-i', temp_video, '-i', 'inputs/audio.wav',
        '-filter_complex', '[1:a]apad[a]', 
        '-map', '0:v:0', '-map', '[a]',
        '-c:v', 'copy', '-c:a', 'aac',
        '-t', str(total_time),
        final_video
    ], stdout=subprocess.DEVNULL, stderr=subprocess.STDOUT)
    
    os.remove(temp_video)
    print("Done. Video saved.")

if __name__ == "__main__":
    create_video()
