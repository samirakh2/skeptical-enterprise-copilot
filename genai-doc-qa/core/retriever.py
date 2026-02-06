import os
import re
import argparse
from typing import List, Dict, Any, Tuple

import chromadb
from pypdf import PdfReader
import tiktoken
from openai import OpenAI



def retrieve_top_k(collection, query_embedding: List[float], k: int) -> List[Dict[str, Any]]:
    res = collection.query(
        query_embeddings=[query_embedding],
        n_results=k,
        include=["documents", "metadatas", "distances"],
    )
    docs = res["documents"][0]
    metas = res["metadatas"][0]
    dists = res["distances"][0]

    retrieved = []
    for doc, meta, dist in zip(docs, metas, dists):
        retrieved.append({
            "text": doc,
            "page": meta.get("page"),
            "chunk_index": meta.get("chunk_index"),
            "distance": dist,
        })
    return retrieved