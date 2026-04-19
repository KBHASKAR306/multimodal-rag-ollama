# multimodal/video.py
import cv2
from multimodal.image import analyze_image
from multimodal.audio import transcribe_audio

def extract_frames(video_path, step=60):

    cap = cv2.VideoCapture(video_path)
    frames = []

    i = 0
    while cap.isOpened():
        ret, frame = cap.read()
        if not ret:
            break
        if i % step == 0:
            fname = f"frame_{i}.jpg"
            cv2.imwrite(fname, frame)
            frames.append(fname)
        i += 1

    cap.release()
    return frames

def analyze_video(video_path):

    frames = extract_frames(video_path)
    captions = [analyze_image(f) for f in frames[:5]]

    audio_summary = transcribe_audio(video_path)

    return "\n".join(captions) + "\nAudio:\n" + audio_summary
