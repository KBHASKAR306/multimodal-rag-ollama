# router.py
from multimodal.text import chunk_text, embed_text
from multimodal.image import analyze_image
from multimodal.video import analyze_video
from multimodal.audio import transcribe_audio
from multimodal.pdf import analyze_pdf, extract_pdf_metadata

def route(modality, data):

    if modality == "text":
        return chunk_text(data)

    if modality == "image":
        return analyze_image(data)

    if modality == "video":
        return analyze_video(data)

    if modality == "audio":
        return transcribe_audio(data)

    if modality == "pdf":
        return analyze_pdf(data)

    return "Unsupported modality"

def get_pdf_metadata(file_path):
    """Get PDF metadata"""
    return extract_pdf_metadata(file_path)
