# rag/rerank.py
from common import client

def rerank(query, docs):

    prompt = f"""
Query: {query}

Rank the documents by relevance:

{docs}
"""

    resp = client.responses.create(
        model="gpt-4.1-mini",
        input=prompt
    )

    return resp.output_text
