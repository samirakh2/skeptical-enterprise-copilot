import os
import argparse
from openai import OpenAI

from core.loader import load_pdf_pages
from core.chunker import build_chunks
from core.embedder import embed_texts
from core.store import get_collection, upsert_chunks
from core.retriever import retrieve_top_k
from core.reasoner import make_prompt
#, answer_question


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--pdf", required=True, help="Path to PDF file")
    parser.add_argument("--q", required=True, help="Question to ask")
    parser.add_argument("--k", type=int, default=5, help="Top-k chunks to retrieve")
    parser.add_argument("--persist", default="./vectorstore", help="Chroma persistence directory")
    parser.add_argument("--reindex", action="store_true", help="Force re-embed + re-upsert")
    parser.add_argument("--chunk_tokens", type=int, default=450)
    parser.add_argument("--overlap_tokens", type=int, default=75)
    parser.add_argument("--embed_model", default="text-embedding-3-small")
    parser.add_argument("--llm_model", default="gpt-4.1-mini")
    args = parser.parse_args()

    if not os.getenv("OPENAI_API_KEY"):
        raise RuntimeError("Missing OPENAI_API_KEY. Set it with: export OPENAI_API_KEY='...'")

    oai = OpenAI()

    collection = get_collection(args.persist)

    # If collection is empty or user forces reindex -> ingest + embed + store
    count = collection.count()
    if count == 0 or args.reindex:
        print(f"Indexing PDF (existing vectors: {count}, reindex={args.reindex}) ...")
        pages = load_pdf_pages(args.pdf)
        if not pages:
            raise RuntimeError("No extractable text found in PDF. (Scanned PDFs need OCR.)")

        chunks = build_chunks(pages, args.chunk_tokens, args.overlap_tokens)
        texts = [c["text"] for c in chunks]
        embs = embed_texts(oai, texts, args.embed_model)
        upsert_chunks(collection, chunks, embs)
        print(f"Done. Stored {len(chunks)} chunks in {args.persist}.")

    # Retrieve
    q_emb = embed_texts(oai, [args.q], args.embed_model)[0]
    retrieved = retrieve_top_k(collection, q_emb, args.k)

    # Answer
    prompt = make_prompt(args.q, retrieved)
    resp = oai.responses.create(
        model=args.llm_model,
        input=prompt,
    )

    answer_text = resp.output_text

    print("\n" + "=" * 60)
    print("ANSWER")
    print("=" * 60)
    print(answer_text.strip())

    print("\n" + "=" * 60)
    print("TOP-K SOURCES (for your sanity check)")
    print("=" * 60)
    for i, r in enumerate(retrieved, 1):
        preview = r["text"].replace("\n", " ")
        if len(preview) > 220:
            preview = preview[:220] + "…"
        print(f"{i}. [p{r['page']}-c{r['chunk_index']}] dist={r['distance']:.4f} :: {preview}")


if __name__ == "__main__":
    main()
