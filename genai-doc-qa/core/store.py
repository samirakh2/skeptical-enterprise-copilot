import os
import re
import argparse
from typing import List, Dict, Any, Tuple

import chromadb
from pypdf import PdfReader
import tiktoken
from openai import OpenAI
# ----------------------------
# Chroma: store + retrieve
# ----------------------------
def get_collection(persist_dir: str, name: str = "pdf_chunks"):
    client = chromadb.PersistentClient(path=persist_dir)
    return client.get_or_create_collection(name=name)


def upsert_chunks(collection, chunks: List[Dict[str, Any]], embeddings: List[List[float]]):
    ids = [c["id"] for c in chunks]
    docs = [c["text"] for c in chunks]
    metas = [{"page": c["page"], "chunk_index": c["chunk_index"]} for c in chunks]
    collection.upsert(ids=ids, documents=docs, metadatas=metas, embeddings=embeddings)
