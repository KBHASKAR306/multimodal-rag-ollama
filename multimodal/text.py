# multimodal/text.py
import tiktoken
from common import client

def chunk_text(text, max_tokens=400):
    enc = tiktoken.encoding_for_model("gpt-4.1")
    tokens = enc.encode(text)

    return [
        enc.decode(tokens[i:i+max_tokens])
        for i in range(0, len(tokens), max_tokens)
    ]

def embed_text(text):
    emb = client.embeddings.create(
        model="text-embedding-3-large",
        input=text
    )
    return emb.data[0].embedding
