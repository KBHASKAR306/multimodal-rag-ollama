# app.py
from fastapi import FastAPI, File, UploadFile
from router import route, get_pdf_metadata
import tempfile
import os

app = FastAPI()

@app.post("/process/{modality}")
async def process(modality: str, file: UploadFile = File(...)):
    """
    Process files by modality type.
    Supported modalities: pdf, image, audio, video, text
    """
    
    # Save uploaded file to temporary location
    with tempfile.NamedTemporaryFile(delete=False, suffix=f".{file.filename.split('.')[-1]}") as tmp:
        contents = await file.read()
        tmp.write(contents)
        tmp_path = tmp.name
    
    try:
        # Route based on modality
        result = route(modality, tmp_path)
        
        # Get additional metadata for PDF
        if modality == "pdf":
            metadata = get_pdf_metadata(tmp_path)
            return {
                "result": result,
                "metadata": metadata,
                "modality": modality
            }
        
        return {
            "result": result,
            "modality": modality,
            "filename": file.filename
        }
    finally:
        # Clean up temporary file
        if os.path.exists(tmp_path):
            os.remove(tmp_path)

@app.get("/health")
async def health():
    """Health check endpoint"""
    return {"status": "ok", "supported_modalities": ["pdf", "image", "audio", "video", "text"]}
