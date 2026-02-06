from typing import List, Dict, Any, Tuple
from openai import OpenAI

# ----------------------------
# OpenAI: embeddings + answering
# ----------------------------
def embed_texts(client: OpenAI, texts: List[str], model: str) -> List[List[float]]:
    # Batch in chunks to be safe
    embeddings: List[List[float]] = []
    batch_size = 64
    for i in range(0, len(texts), batch_size):
        batch = texts[i:i + batch_size]
        resp = client.embeddings.create(model=model, input=batch)
        # resp.data preserves order
        embeddings.extend([d.embedding for d in resp.data])
    return embeddings
