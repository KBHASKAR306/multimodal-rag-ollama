"""
PDF ingestion with:
- Code block detection via font inspection (Courier/mono → ``` fences)
- Image extraction with PIL-based resize + format normalisation
- Local vision captioning via gemma4:e2b (native Ollama API)
"""
import fitz  # PyMuPDF
import base64
import io
import tiktoken
from PIL import Image

from common import ollama_chat
from config import CHUNK_SIZE, CHUNK_OVERLAP, VISION_MODEL, CAPTION_IMAGES

_enc = tiktoken.get_encoding("cl100k_base")

# Fonts that indicate code / monospace content
_CODE_FONT_KEYWORDS = ("courier", "mono", "code", "consol", "inconsolata",
                        "source", "menlo", "fira", "cascadia", "terminal", "fixed")

_CAPTION_MESSAGES = [{
    "role": "user",
    "content": (
        "This image is from a technical PDF about distributed and parallel computing "
        "for deep learning. Describe what it shows in 2–3 sentences: "
        "architecture diagrams, graphs, tables, pseudocode, or formulas."
    )
}]


# ── helpers ──────────────────────────────────────────────────────────────────

def _is_code_font(font_name: str) -> bool:
    f = font_name.lower()
    return any(k in f for k in _CODE_FONT_KEYWORDS)


def _resize_image_bytes(img_bytes: bytes, max_side: int = 1024) -> tuple[bytes, str]:
    """Resize image so its longest side ≤ max_side, return (png_bytes, 'png')."""
    try:
        img = Image.open(io.BytesIO(img_bytes)).convert("RGB")
        w, h = img.size
        if max(w, h) > max_side:
            ratio = max_side / max(w, h)
            img = img.resize((int(w * ratio), int(h * ratio)), Image.LANCZOS)
        buf = io.BytesIO()
        img.save(buf, format="PNG")
        return buf.getvalue(), "png"
    except Exception:
        return img_bytes, "png"


def _extract_page_text(page) -> str:
    """
    Extract text preserving structure.
    Blocks whose majority spans use a monospace font are wrapped in ``` fences.
    """
    page_dict = page.get_text("dict", flags=0)
    result_blocks: list[str] = []

    for block in page_dict.get("blocks", []):
        if block.get("type") != 0:          # skip image blocks
            continue

        all_spans = [s for line in block.get("lines", []) for s in line.get("spans", [])]
        if not all_spans:
            continue

        code_count = sum(1 for s in all_spans if _is_code_font(s.get("font", "")))
        is_code = code_count / len(all_spans) > 0.45

        lines = []
        for line in block.get("lines", []):
            line_text = "".join(s.get("text", "") for s in line.get("spans", []))
            lines.append(line_text)

        block_text = "\n".join(lines).strip()
        if not block_text:
            continue

        if is_code:
            result_blocks.append(f"```\n{block_text}\n```")
        else:
            result_blocks.append(block_text)

    return "\n\n".join(result_blocks)


def _caption_image(b64: str) -> str:
    """Caption an image using gemma4:e2b via native Ollama API."""
    try:
        return ollama_chat(
            model=VISION_MODEL,
            messages=_CAPTION_MESSAGES,
            images=[b64],
            stream=False,
            max_tokens=150,
            temperature=0.1,
        )
    except Exception:
        return "[Image from this page]"


# ── chunking ──────────────────────────────────────────────────────────────────

def _chunk_tokens(tokens: list, size: int = CHUNK_SIZE, overlap: int = CHUNK_OVERLAP) -> list:
    chunks = []
    start = 0
    while start < len(tokens):
        end = min(start + size, len(tokens))
        chunks.append(tokens[start:end])
        if end == len(tokens):
            break
        start += size - overlap
    return chunks


# ── public API ────────────────────────────────────────────────────────────────

def extract_pdf_content(pdf_path: str, caption: bool = CAPTION_IMAGES) -> list[dict]:
    """
    Return per-page dicts: {page, text (with code fences), images [{data,ext,caption,page}]}
    """
    doc = fitz.open(pdf_path)
    pages = []

    for page_num, page in enumerate(doc):
        text = _extract_page_text(page)

        images = []
        seen_xrefs: set[int] = set()
        for img_info in page.get_images(full=True):
            xref = img_info[0]
            if xref in seen_xrefs:
                continue
            seen_xrefs.add(xref)
            try:
                raw = doc.extract_image(xref)
                img_bytes = raw["image"]
                if len(img_bytes) < 2000:           # skip tiny decorative images
                    continue
                img_bytes, ext = _resize_image_bytes(img_bytes, max_side=1024)
                b64 = base64.b64encode(img_bytes).decode()
                cap = _caption_image(b64) if caption else "[Image]"
                images.append({"data": b64, "ext": ext, "caption": cap, "page": page_num + 1})
            except Exception:
                continue

        pages.append({"page": page_num + 1, "text": text, "images": images})

    doc.close()
    return pages


def build_chunks(pages: list[dict]) -> list[dict]:
    """Chunk pages into overlapping token windows. Each chunk carries page images."""
    chunks, chunk_id = [], 0
    for page_data in pages:
        text = page_data["text"].strip()
        if not text:
            continue
        tokens = _enc.encode(text)
        for tc in _chunk_tokens(tokens):
            chunks.append({
                "chunk_id": chunk_id,
                "text": _enc.decode(tc),
                "page": page_data["page"],
                "images": page_data["images"],
            })
            chunk_id += 1
    return chunks
