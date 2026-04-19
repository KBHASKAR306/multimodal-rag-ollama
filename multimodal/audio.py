# multimodal/audio.py
from common import client

def transcribe_audio(file_path):

    with open(file_path, "rb") as audio:
        transcript = client.audio.transcriptions.create(
            model="gpt-4o-mini-transcribe",
            file=audio
        )

    return transcript.text
