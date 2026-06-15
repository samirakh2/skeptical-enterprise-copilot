# PDF RAG (Retrieval-Augmented Generation) Q&A

A command-line tool that lets you ask natural-language questions about a PDF document. It chunks and embeds the PDF, stores the embeddings in a local Chroma vector database, retrieves the most relevant chunks for a question, and uses an OpenAI LLM to generate a grounded, cited answer.

## Project Structure

```
.
├── rag_pdf.py            # Main CLI entry point — index a PDF and ask a question
├── eval_rag.py           # Evaluation script — runs a test question set and scores results
├── rag_eval_results.csv  # Output of the latest evaluation run
├── app.py                # (placeholder / app entry point)
├── requirements.txt      # Python dependencies
└── core/
    ├── __init__.py
    ├── loader.py         # Extracts text from PDF pages
    ├── chunker.py         # Splits page text into token-based chunks
    ├── embedder.py        # Generates embeddings via OpenAI
    ├── store.py           # Chroma vector store (create/persist/upsert)
    ├── retriever.py        # Top-k similarity retrieval from the vector store
    └── reasoner.py         # Builds the LLM prompt with retrieved context + citations
```

## How It Works

1. **Load** — `loader.py` extracts and cleans text from each page of a PDF using `pypdf`.
2. **Chunk** — `chunker.py` splits each page's text into overlapping token-based chunks (default 450 tokens, 75 overlap) using `tiktoken`.
3. **Embed** — `embedder.py` batches chunks through OpenAI's embeddings API (default model: `text-embedding-3-small`).
4. **Store** — `store.py` upserts chunks and embeddings into a persistent Chroma collection.
5. **Retrieve** — `retriever.py` embeds the user's question and retrieves the top-k most similar chunks.
6. **Reason** — `reasoner.py` builds a prompt instructing the LLM to answer using only the retrieved context and cite chunks like `[p2-c1]`.
7. **Answer** — The LLM (default: `gpt-4.1-mini`) generates an answer with citations, printed alongside the source chunks used.

## Setup

```bash
pip install -r requirements.txt
export OPENAI_API_KEY="your-api-key"
```

## Usage

Ask a question about a PDF (auto-indexes on first run):

```bash
python rag_pdf.py --pdf path/to/document.pdf --q "Where do yaks live?"
```

### Options

| Flag | Default | Description |
|---|---|---|
| `--pdf` | *required* | Path to the PDF file |
| `--q` | *required* | Question to ask |
| `--k` | `5` | Number of chunks to retrieve |
| `--persist` | `./vectorstore` | Chroma persistence directory |
| `--reindex` | off | Force re-chunk, re-embed, and re-upsert the PDF |
| `--chunk_tokens` | `450` | Tokens per chunk |
| `--overlap_tokens` | `75` | Token overlap between chunks |
| `--embed_model` | `text-embedding-3-small` | OpenAI embedding model |
| `--llm_model` | `gpt-4.1-mini` | OpenAI chat model used to answer |

## Evaluation

`eval_rag.py` runs a fixed set of test questions (based on a sample "animals" PDF) against the indexed vector store and reports three metrics:

- **Retrieval Accuracy** — did the retrieved chunks contain the expected answer text?
- **Answer Accuracy** — did the generated answer contain the expected answer text?
- **Citation Validity** — did the answer cite a chunk that actually contains the expected answer?

```bash
python eval_rag.py
```

Results are printed to the console and saved to `rag_eval_results.csv`. The latest run scored 100% retrieval accuracy, ~83% answer accuracy, and 100% citation validity across 12 test questions.

## Notes

- Requires a valid `OPENAI_API_KEY` environment variable.
- The vector store persists between runs in `./vectorstore`; use `--reindex` if you update the source PDF.
- `app.py` is currently empty and reserved for a future application interface (e.g., web UI).
