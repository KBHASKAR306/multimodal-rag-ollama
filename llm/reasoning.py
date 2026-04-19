"""
Multimodal answer generation via gemma4:e2b (native Ollama API — streaming).
Falls back to text-only if vision call fails.
"""
import base64
import io
from PIL import Image

from common import ollama_chat
from config import VISION_MODEL, MAX_IMAGES_IN_ANSWER

_SYSTEM_CONTENT = (
    "You are an expert AI assistant specializing in distributed computing, "
    "parallel computing, and deep learning. "
    "Answer the user's question using ONLY the provided context. "
    "Be precise, cite page numbers when relevant, and explain code clearly."
)

_NO_CONTEXT = "I could not find relevant information in the document to answer this question."


def _shrink_image(b64: str, ext: str, max_side: int = 768) -> str:
    """Resize image for vision model to keep prompt small."""
    try:
        data = base64.b64decode(b64)
        img = Image.open(io.BytesIO(data)).convert("RGB")
        w, h = img.size
        if max(w, h) > max_side:
            ratio = max_side / max(w, h)
            img = img.resize((int(w * ratio), int(h * ratio)), Image.LANCZOS)
        buf = io.BytesIO()
        img.save(buf, format="PNG")
        return base64.b64encode(buf.getvalue()).decode()
    except Exception:
        return b64


def _build_messages(query: str, chunks: list[dict]) -> list[dict]:
    context = "\n\n".join(
        f"[Chunk {i} | Page {c.get('page','?')}]\n{c['text']}"
        for i, c in enumerate(chunks, 1)
    )
    return [
        {"role": "user", "content": (
            f"System: {_SYSTEM_CONTENT}\n\n"
            f"Context from document:\n\n{context}\n\n"
            f"Question: {query}\n\n"
            "Provide a detailed, accurate answer. "
            "If the context contains code, explain it clearly."
        )}
    ]


def stream_answer(
    query: str,
    chunks: list[dict],
    images: list[dict] | None = None,
):
    """
    Generator — yields string tokens as they arrive from gemma4:e2b.
    Tries with images first; falls back to text-only on error.
    """
    if not chunks:
        yield _NO_CONTEXT
        return

    messages = _build_messages(query, chunks)
    img_b64s = []
    if images:
        for img in images[:MAX_IMAGES_IN_ANSWER]:
            img_b64s.append(_shrink_image(img["data"], img.get("ext", "png")))

    # First attempt: with images (if any)
    try:
        gen = ollama_chat(
            model=VISION_MODEL,
            messages=messages,
            images=img_b64s if img_b64s else None,
            stream=True,
            max_tokens=1024,
            temperature=0.2,
        )
        yielded = False
        for token in gen:
            yield token
            yielded = True
        if yielded:
            return
        # Empty stream — fall through to text-only retry
    except Exception:
        pass

    # Fallback: text-only
    try:
        gen = ollama_chat(
            model=VISION_MODEL,
            messages=messages,
            images=None,
            stream=True,
            max_tokens=1024,
            temperature=0.2,
        )
        for token in gen:
            yield token
    except Exception as e:
        yield f"\n\n⚠️ Generation error: {e}"
