from typing import List, Dict, Any
from openai import OpenAI

def make_prompt(question: str, retrieved: List[Dict[str, Any]]) -> str:
    # Build compact context + citations
    context_lines = []
    for r in retrieved:
        cite = f"[p{r['page']}-c{r['chunk_index']}]"
        # keep each chunk from being gigantic in the prompt
        snippet = r["text"]
        if len(snippet) > 1200:
            snippet = snippet[:1200] + "…"
        context_lines.append(f"{cite} {snippet}")

    context = "\n\n".join(context_lines)

    return f"""You are answering questions using ONLY the provided PDF context.
If the context is insufficient, say you don't know.

Question:
{question}

Context:
{context}

Instructions:
- Provide a direct answer.
- After the answer, include a short "Citations:" section listing which citations support your claims (e.g., [p2-c1], [p3-c0]).
"""

