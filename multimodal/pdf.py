import os
import tempfile
from common import client

def extract_pdf_text(file_path):
    """Extract text from PDF using PyPDF2"""
    try:
        import PyPDF2
    except ImportError:
        return "Error: PyPDF2 not installed. Install with: pip install PyPDF2"
    
    text = ""
    try:
        with open(file_path, 'rb') as pdf_file:
            pdf_reader = PyPDF2.PdfReader(pdf_file)
            for page_num in range(len(pdf_reader.pages)):
                page = pdf_reader.pages[page_num]
                text += page.extract_text()
    except Exception as e:
        return f"Error extracting PDF: {str(e)}"
    
    return text

def analyze_pdf(file_path):
    """Analyze PDF document using OpenAI client"""
    text = extract_pdf_text(file_path)
    
    if text.startswith("Error"):
        return text
    
    # Chunk text if too long
    max_chars = 4000
    if len(text) > max_chars:
        text = text[:max_chars] + "...(truncated)"
    
    try:
        resp = client.messages.create(
            model="gpt-4o-mini",
            messages=[{
                "role": "user",
                "content": f"Analyze and summarize this PDF document:\n\n{text}"
            }]
        )
        return resp.content[0].text
    except Exception as e:
        return f"Error analyzing PDF: {str(e)}"

def extract_pdf_metadata(file_path):
    """Extract metadata from PDF"""
    try:
        import PyPDF2
    except ImportError:
        return {"error": "PyPDF2 not installed"}
    
    metadata = {}
    try:
        with open(file_path, 'rb') as pdf_file:
            pdf_reader = PyPDF2.PdfReader(pdf_file)
            metadata['pages'] = len(pdf_reader.pages)
            if pdf_reader.metadata:
                metadata['title'] = pdf_reader.metadata.get('/Title', 'N/A')
                metadata['author'] = pdf_reader.metadata.get('/Author', 'N/A')
                metadata['subject'] = pdf_reader.metadata.get('/Subject', 'N/A')
    except Exception as e:
        metadata['error'] = str(e)
    
    return metadata
