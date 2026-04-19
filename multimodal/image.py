# multimodal/image.py
from common import client

def analyze_image(image_url):

    resp = client.responses.create(
        model="gpt-4.1",
        input=[{
            "role": "user",
            "content": [
                {"type": "input_text", "text": "Describe and analyze this image."},
                {"type": "input_image", "image_url": image_url}
            ]
        }]
    )

    return resp.output_text
