# Enterprise Document Intelligence and Knowledge Assistant (RAG)

An AI-powered document assistant that answers natural-language questions across **multiple PDF documents**. It retrieves the most relevant passages with semantic search, then asks Google Gemini to answer using only those passages. Every answer comes with **document names, page numbers and text snippets** as citations. If the answer is not in the documents, the assistant says so instead of guessing.

## Key features

- **End-to-end RAG pipeline:** PDF extraction, recursive text splitting, Hugging Face embeddings and FAISS semantic retrieval.
- **Source-grounded answers:** Google Gemini receives only the retrieved context and returns inline citations such as `[1]`, plus a source panel with file, page and snippet.
- **Hallucination guard:** questions that the documents cannot answer get a clear "could not find this" response.
- **FastAPI REST backend:** document processing (`/upload`) and question answering (`/ask`) are separated from the Streamlit user interface.
- **MLflow evaluation:** tracks experiment parameters, retrieval hit-rate and answer quality across chunking settings.
- **Docker support:** Dockerfile and Docker Compose configuration for consistent local deployment (see the Docker section for status).

## Architecture

```mermaid
flowchart TB
    USER(["User"])

    subgraph FRONT["Presentation layer"]
        UI["Streamlit UI<br/>PDF upload and chat"]
    end

    subgraph BACK["Service layer"]
        API["FastAPI REST backend<br/>POST /upload, POST /ask, GET /health"]
    end

    subgraph RAG["LangChain RAG pipeline"]
        direction LR
        LOAD["PDF extraction<br/>PyPDFLoader"]
        SPLIT["Recursive text splitting<br/>chunk size and overlap"]
        EMB["Hugging Face embeddings<br/>all-MiniLM-L6-v2"]
        IDX[("FAISS vector index<br/>saved on disk")]
        LOAD --> SPLIT --> EMB --> IDX
    end

    LLM["Google Gemini<br/>context-grounded answers"]

    subgraph OPS["Evaluation and packaging"]
        EVAL["evaluate.py<br/>10-question test set"]
        MLF["MLflow<br/>parameters, metrics, artifacts"]
        DOCK["Docker Compose<br/>api and ui containers"]
        EVAL --> MLF
    end

    USER --> UI
    UI -->|"HTTP and JSON"| API
    API -->|"upload: ingest PDF"| LOAD
    API -->|"ask: embed question, search top-k"| IDX
    IDX -->|"chunks with file and page"| API
    API -->|"prompt with numbered context"| LLM
    LLM -->|"answer with citations"| API
    EVAL -.->|"runs the same pipeline"| RAG
    DOCK -.->|"packages"| FRONT
    DOCK -.->|"packages"| BACK

    classDef ui fill:#dbeafe,stroke:#2563eb,color:#0f172a
    classDef api fill:#dcfce7,stroke:#16a34a,color:#0f172a
    classDef rag fill:#fef9c3,stroke:#ca8a04,color:#0f172a
    classDef ext fill:#fae8ff,stroke:#a21caf,color:#0f172a
    classDef ops fill:#f1f5f9,stroke:#475569,color:#0f172a
    class UI ui
    class API api
    class LOAD,SPLIT,EMB,IDX rag
    class LLM ext
    class EVAL,MLF,DOCK ops
```

### How a question is answered

```mermaid
sequenceDiagram
    actor User
    participant UI as Streamlit UI
    participant API as FastAPI
    participant VS as FAISS index
    participant LLM as Google Gemini

    User->>UI: Ask a question
    UI->>API: POST /ask with question and top_k
    API->>VS: Embed the question and search for top-k chunks
    VS-->>API: Chunks with file, page and distance
    API->>LLM: Prompt with rules, numbered context and question
    LLM-->>API: Answer with citations
    API-->>UI: Answer, sources and timings
    UI-->>User: Answer and expandable sources
```

1. **Ingest:** each PDF is split into overlapping chunks, embedded locally and stored in a FAISS index. Re-uploading a file replaces its old chunks, so nothing is duplicated.
2. **Retrieve:** the question is embedded the same way, and the `top_k` closest chunks are returned (a lower distance means a closer match).
3. **Generate:** Gemini is told to use only the numbered context, to cite it, and to refuse when the answer is missing.
4. **Return:** the API sends back the answer, the sources (file, page, snippet, distance) and timings.

## Tech stack

| Layer | Tools |
|---|---|
| User interface | Streamlit |
| API | FastAPI, Uvicorn, Pydantic |
| RAG | LangChain, pypdf, `RecursiveCharacterTextSplitter` |
| Embeddings | Hugging Face `sentence-transformers` (`all-MiniLM-L6-v2`, runs locally) |
| Vector search | FAISS (CPU) |
| LLM | Google Gemini (model name set in `.env`) |
| Evaluation | MLflow |
| Packaging | Docker, Docker Compose |

## Project structure

```text
Enterprise-Doc-Assistant-RAG/
├── app/
│   ├── config.py            # settings read from .env
│   ├── rag.py               # load -> split -> embed -> FAISS -> Gemini
│   └── main.py              # FastAPI: /health, /upload, /ask
├── ui/
│   └── streamlit_app.py     # chat interface
├── eval/
│   └── eval_questions.json  # evaluation questions with expected facts
├── evaluate.py              # runs the test set and logs to MLflow
├── samples/                 # fictional PDFs for testing (4 documents, 20 pages)
├── scripts/                 # Gemini diagnostics and MLflow results table
├── docs/                    # screenshots used in this README
├── Dockerfile
├── docker-compose.yml
├── requirements.txt         # full local environment (includes MLflow)
├── requirements-docker.txt  # slimmer list used inside the Docker image
├── requirements-lock.txt    # exact versions that were tested
└── .env.example             # template for your own settings
```

## Quick start

Requires Python 3.11 or 3.12 and a free Gemini API key from https://aistudio.google.com/apikey

```powershell
git clone https://github.com/harithanija07-ajh/Enterprise-Doc-Assistant-RAG.git
cd Enterprise-Doc-Assistant-RAG
python -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install -r requirements.txt
copy .env.example .env
```

Open `.env` and paste your key into `GOOGLE_API_KEY`. On macOS or Linux, activate with `source .venv/bin/activate` and copy with `cp`.

Run the backend and the UI in two terminals (both from the project folder, with the virtual environment active):

```powershell
python -m uvicorn app.main:app --reload
```

```powershell
python -m streamlit run ui/streamlit_app.py
```

Open http://localhost:8501, upload one or more PDFs from `samples/` and start asking questions. Interactive API docs are at http://127.0.0.1:8000/docs.

## API reference

| Method | Path | Purpose |
|---|---|---|
| GET | `/health` | Service status, whether an index is loaded, and the Gemini model in use |
| POST | `/upload` | Upload a PDF (multipart form field `file`). It is split, embedded and added to the index |
| POST | `/ask` | Ask a question and receive an answer with sources |

Request to `/ask`:

```json
{"question": "What is the warranty period of the TerraSense T4?", "top_k": 4}
```

Response (shortened):

```json
{
  "answer": "The TerraSense T4 carries a 24-month warranty from the purchase date [1].",
  "sources": [
    {"id": 1, "file": "terrasense_t4_user_manual.pdf", "page": 6, "score": 0.74, "snippet": "Warranty: the TerraSense T4 carries..."}
  ],
  "retrieval_seconds": 0.05,
  "generation_seconds": 2.1
}
```

Calling it from Python:

```python
import requests

r = requests.post("http://127.0.0.1:8000/ask", json={"question": "What is the password policy?"})
print(r.json()["answer"])
```

## Sample documents

`samples/` holds four fictional PDFs about an invented company, so answers can only come from the retrieval pipeline and not from the model's general knowledge. Together they let you test cross-document questions.

| File | Pages | Content |
|---|---|---|
| `zorvia_handbook.pdf` | 3 | Company facts, working hours, leave, expenses, security basics, product specification |
| `zorvia_annual_report_2025.pdf` | 6 | Financial results, sales, regions, risks, 2026 outlook, governance |
| `terrasense_t4_user_manual.pdf` | 6 | Installation, LED meanings, battery and radio details, troubleshooting, warranty |
| `zorvia_it_security_policy.pdf` | 5 | Access control, devices, incident response, backups and retention |

Example questions:

- "What does a solid amber LED mean?"
- "What was the revenue in 2025 and how much did it grow?"
- "What is the password policy?" (answered from two documents)
- "How many T4 units were sold in 2025 and what warranty do they carry?" (annual report and manual)
- "Who won the 2022 FIFA World Cup?" (not in the documents, so the assistant should decline)

## Evaluation with MLflow

`evaluate.py` builds a temporary index from a sample PDF, asks the questions in `eval/eval_questions.json` (nine answerable, one deliberately unanswerable) and logs the parameters, the metrics and a per-question CSV to MLflow.

```powershell
python evaluate.py
python evaluate.py --chunk-size 500 --chunk-overlap 50 --top-k 3
python evaluate.py --chunk-size 1500 --chunk-overlap 200 --top-k 6
python -m mlflow ui --backend-store-uri sqlite:///mlflow.db --port 5000
```

Open http://127.0.0.1:5000 and compare the runs in the **pdf-rag-evaluation** experiment.

| Metric | Meaning |
|---|---|
| `retrieval_hit_rate` | The page that holds the answer was among the retrieved chunks |
| `answer_accuracy` | The answer contains the expected facts |
| `refusal_accuracy` | The assistant declines when the documents have no answer |
| `overall_accuracy` | All questions combined |
| `avg_retrieval_seconds`, `avg_generation_seconds` | Latency of each stage |

Retrieval and generation are scored separately, so a failure can be traced to the right stage.

## Docker

```powershell
docker compose up --build
```

This starts the API on http://localhost:8000 and the UI on http://localhost:8501. The image uses CPU-only PyTorch to stay small, and the Gemini key is passed in from `.env` at start-up, so it is never baked into the image. Uploaded PDFs and the index live in named Docker volumes.


## Design decisions

- **Grounded prompt:** the model may use only the retrieved context and must refuse otherwise, which limits hallucination.
- **Local embeddings:** free, private and fast enough on a CPU.
- **Idempotent uploads:** re-uploading a file replaces its old chunks instead of duplicating them.
- **Settings in `.env`:** chunk size, overlap, top-k and the model name change without any code edits.
- **Separate evaluation:** retrieval and generation are measured separately.
- **API-first design:** the UI only calls HTTP endpoints, so another client (for example a mobile app) could reuse the same backend.

## Limitations and roadmap

- One shared index for all users, with no authentication.
- No OCR, so scanned PDFs are not supported.
- Broad questions such as "summarize everything" only see `top_k` chunks and can miss parts of long documents. Raise `top_k` for those.
- Evaluation uses keyword matching, which is simple but is not a full measure of answer quality.
- Gemini model names change over time. If a model is retired, update `GEMINI_MODEL` in `.env`.

Planned improvements: OCR for scanned files, per-document filtering, per-user indexes with authentication, hybrid search with re-ranking, and an LLM-based answer grader for evaluation.

## Author

Built by [@harithanija07-ajh](https://github.com/harithanija07-ajh).
