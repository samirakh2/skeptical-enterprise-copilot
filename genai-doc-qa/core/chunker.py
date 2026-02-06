import os
import re
import argparse
from typing import List, Dict, Any, Tuple

import chromadb
from pypdf import PdfReader
import tiktoken
from openai import OpenAI
# ----------------------------
# Helpers: chunking (token-based)
# ----------------------------
def chunk_text(
    text: str,
    tokenizer,
    chunk_tokens: int = 450,
    overlap_tokens: int = 75,
) -> List[str]:
    tokens = tokenizer.encode(text)
    chunks = []
    start = 0
    while start < len(tokens):
        end = min(start + chunk_tokens, len(tokens))
        chunk = tokenizer.decode(tokens[start:end]).strip()
        if chunk:
            chunks.append(chunk)
        if end == len(tokens):
            break
        start = max(0, end - overlap_tokens)
    return chunks


def build_chunks(pages: List[Dict[str, Any]], chunk_tokens: int, overlap_tokens: int) -> List[Dict[str, Any]]:
    enc = tiktoken.get_encoding("cl100k_base")
    out = []
    for p in pages:
        page_num = p["page"]
        page_text = p["text"]
        page_chunks = chunk_text(page_text, enc, chunk_tokens=chunk_tokens, overlap_tokens=overlap_tokens)
        for j, ch in enumerate(page_chunks):
            out.append({
                "id": f"p{page_num}_c{j}",
                "page": page_num,
                "chunk_index": j,
                "text": ch
            })
    return out

