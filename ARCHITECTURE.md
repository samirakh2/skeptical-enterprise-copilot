## 1. Define the Problem & Persona

**Goal:** Make it clear this is not “just chat with PDFs”.

* **Business Problem:**
  People in regulated / complex domains (finance, legal, policy, etc.) waste time digging through docs and risk making wrong decisions based on partial info.

* **Solution:**
  A **skeptical, auditable decision copilot** that:

  * answers questions using documents,
  * always cites its sources,
  * flags uncertainty, risks, and contradictions,
  * and logs *why* it answered the way it did.

* **Key Principles:**

  * Evidence > vibes
  * “I don’t know” is allowed 
  * Every answer is traceable and reproducible

## 2. High-Level Architecture

Main components:

* **Document Loader** → turns raw files (PDF/DOCX) into pages/text
* **Chunker** → splits text into overlapping chunks with metadata
* **Embedder** → turns chunks into vectors
* **Vector Store** → stores vectors + metadata and supports similarity search
* **Retriever** → given a query → returns top-k relevant chunks
* **Reasoner (LLM)** → builds an answer from those chunks
* **Skeptical Layer** → adds confidence, risks, contradictions, missing info
* **Interface** → API + UI (Streamlit/FastAPI)
* **Evaluator + Logger** → measures accuracy/latency and logs decisions

## 3. Project Structure

Decide on a clean folder layout so it’s extendable:

```text
genai-doc-copilot/
  core/
    loaders/        # pdf_loader.py, docx_loader.py
    chunking/       # chunker.py
    embeddings/     # embedder.py
    vectorstore/    # chroma_store.py
    rag/            # retriever.py, answerer.py, prompts.py
    skepticism/     # risk_analyzer.py, contradiction_checker.py
    eval/           # eval_runner.py, datasets/
    utils/          # config, logging
  api/              # fastapi_app.py
  app/              # streamlit_app.py
  data/
    docs/           # sample documents
    index/          # vector store files
  scripts/
    build_index.py
    query_cli.py
  README.md
```

Even if you don’t implement *all* yet, this structure shows intent.

---

## 4. Environment & Dependencies

**Step 4.1 – Create virtual environment**

```bash
python -m venv .venv
source .venv/bin/activate  # mac/linux
```

**Step 4.2 – Install core packages**

```bash
pip install openai chromadb pypdf python-docx tiktoken streamlit fastapi uvicorn python-dotenv
```

**Step 4.3 – Configure API key**

* Add `.env` with `OPENAI_API_KEY=...`
* Load it in code with `python-dotenv` or environment variables.

---

## 5. Implement the Core RAG Pipeline (Single Script First)

This is what you’re doing right now.

**Step 5.1 – Load and extract text from one document**

* Write a simple PDF loader:

  * returns list of `{page_num, text, source_file}`.
* Optional: add DOCX loader too using `python-docx`.

**Step 5.2 – Chunk the text**

* Decide chunk size: e.g. **500–800 tokens** with **100–150 overlap**.
* Write a `chunk_text(pages)` function that:

  * preserves which page and file each chunk came from
  * returns list of `{chunk_id, chunk_text, metadata}`.

**Step 5.3 – Create embeddings + store in Chroma**

* Initialize Chroma with a collection name.
* For each chunk:

  * compute embedding using OpenAI embedding model,
  * add to Chroma with metadata (`source_file`, `page`, etc.).

**Step 5.4 – Query pipeline**

* Write a function:

  * embed the question,
  * retrieve top-k chunks (e.g. k=5),
  * pass question + chunks to LLM with a prompt like:
    “Use only the provided context. If the answer isn’t clearly supported, say you don’t know.”

**Step 5.5 – Print answer + citations (still in the script)**

* Show:

  * Final answer text
  * For each citation: file name, page, snippet

Once this works end-to-end from terminal, you’ve got the skeleton.

---

## 6. Modularize the Core Components

Now take that single script and break it into re-usable modules under `core/`.

**Step 6.1 – `core/loaders`**

* `pdf_loader.py` with `load_pdf(path) -> List[Page]`
* `docx_loader.py` with `load_docx(path) -> List[Page]`

**Step 6.2 – `core/chunking/chunker.py`**

* `chunk_pages(pages, chunk_size, overlap) -> List[Chunk]`

**Step 6.3 – `core/embeddings/embedder.py`**

* `get_embeddings(texts: List[str]) -> List[List[float]]`

**Step 6.4 – `core/vectorstore/chroma_store.py`**

* `index_chunks(chunks) -> None`
* `query_similar(query: str, top_k: int) -> List[Chunk]`

**Step 6.5 – `core/rag/answerer.py`**

* `answer_question(question, retrieved_chunks) -> Answer`
* `Answer` includes:

  * `answer_text`
  * `citations: List[ChunkMetadata]`

This makes everything plug-and-play.

---

## 7. Add the Skeptical / Risk-Aware Layer

This is your originality.

**Step 7.1 – Design the skeptical output schema**

Every answer should include:

* `answer_text`
* `citations`
* `confidence` (low/medium/high + explanation)
* `risks` (list of bullet points)
* `unknowns` / “missing info”
* `contradictions` (if any docs disagree)

**Step 7.2 – Extend the LLM prompt**

Prompt structure:

1. **System message**:

   * You are a skeptical analyst.
   * Use only the provided documents.
   * If unsure, say so explicitly.
   * Return answer in a strict JSON schema.

2. **User message**:

   * question
   * context chunks (with source + page labels)

**Step 7.3 – Implement `core/skepticism/risk_analyzer.py` (optional)**

You can either:

* have the LLM produce all skeptical info in one shot, or
* run a second pass: “Given the answer + sources, analyze risks/uncertainty.”

Either way, you now have a **skeptical decision copilot**, not just Q&A.

---

## 8. Build an Evaluation Pipeline

Even a small eval makes this look professional.

**Step 8.1 – Create a small eval dataset**

Under `core/eval/datasets/qa_examples.json`:

* 10–30 objects like:

  ```json
  {
    "question": "...",
    "expected_keywords": ["rent", "1200"],
    "must_cite": ["Lease_Agreement.pdf"]
  }
  ```

**Step 8.2 – Eval script**

`eval_runner.py` should:

* Loop through each question
* Run full RAG pipeline
* Score:

  * Did answer contain expected keywords?
  * Did citations include the required document?
  * How long did it take?

**Step 8.3 – Aggregate metrics**

Compute and show:

* “Approx retrieval accuracy”
* “Citation correctness”
* Average latency

You’ll put screenshots of this in README.

---

## 9. Logging & Traceability

**Step 9.1 – Design log format**

For each query, log:

* timestamp
* question
* retrieved document IDs + pages
* full prompt (or hash of prompt version)
* model name
* answer
* citations
* confidence / risk info

**Step 9.2 – Implement simple logging**

* Use a JSONL file (`logs/queries.jsonl`) or SQLite.
* This lets you say:
  “Every answer is auditable and reproducible.”

---

## 10. API Layer (FastAPI)

Now you expose this as a service.

**Step 10.1 – Create `api/fastapi_app.py`**

Endpoints:

* `POST /ingest`

  * body: list of file paths or uploaded files
  * action: load → chunk → embed → index

* `POST /query`

  * body: `{ "question": "...", "top_k": 5 }`
  * action: retrieval → skeptical answer
  * response: your full `Answer` schema (answer, citations, risks, etc.)

**Step 10.2 – Run locally**

```bash
uvicorn api.fastapi_app:app --reload
```

This is what you’d deploy later if needed.

---

## 11. UI Layer (Streamlit)

**Step 11.1 – Create `app/streamlit_app.py`**

UI sections:

* **Sidebar**:

  * Upload area for documents
  * “Build index” button
  * Mode selector:

    * Quick Answer
    * Evidence First
    * Risk Review

* **Main Area**:

  * Chat-style input for questions
  * Answer display:

    * main answer
    * confidence badge
    * risks / unknowns box
    * citations with file + page snippets

**Step 11.2 – Connect to API or directly to core**

* For simplicity: call core functions directly from Streamlit at first.
* Later: switch to hitting FastAPI endpoints.

**Step 11.3 – Polish UX**

* Loading spinners
* Clear error messages
* Highlighted citation text

---

## 12. Documentation & Storytelling

Finally, make it *look* as good as it is.

**Step 12.1 – README sections**

* Problem + motivation
* Features (especially skeptical/risk-aware stuff)
* Architecture diagram (can be simple)
* Setup & run instructions
* Example queries + screenshots
* Evaluation results
* Limitations & future work

**Step 12.2 – Positioning / tagline**

Something like:

> **Skeptical Enterprise Intelligence Copilot**
> An auditable, risk-aware RAG system that answers questions from complex documents, provides citations, flags uncertainty, and logs every decision.

