# PDF Question Answering with RAG

Upload a PDF, ask questions in plain language, and get answers grounded in the document, with page-level source references. Built with Streamlit, FastAPI, LangChain, Hugging Face embeddings, FAISS and Google Gemini, with MLflow experiment tracking.

## Architecture

```mermaid
flowchart TD
    UI["Streamlit UI<br/>PDF upload and user questions"] --> API["FastAPI backend<br/>/upload and /ask"]
    API --> RAG["LangChain RAG pipeline<br/>PDF splitting → Hugging Face embeddings → FAISS retrieval"]
    RAG --> LLM["Google Gemini<br/>Context-grounded answer generation"]
    EVAL["evaluate.py<br/>10-question test set"] --> RAG
    EVAL --> MLF["MLflow<br/>Experiments and evaluation results"]
```

**How a question is answered**
1. The PDF is split into overlapping chunks, embedded locally with `all-MiniLM-L6-v2`, and stored in a FAISS index.
2. A question is embedded the same way and the `top_k` most similar chunks are retrieved.
3. Gemini receives only those chunks, with instructions to answer from them, cite them as `[1]`, `[2]`, and say so when the answer is not in the document.
4. The API returns the answer, the source chunks (file, page, distance) and timings.

## Tech stack

| Layer | Tool |
|---|---|
| UI | Streamlit |
| API | FastAPI + Uvicorn |
| RAG | LangChain, Hugging Face `sentence-transformers`, FAISS |
| LLM | Google Gemini (configurable in `.env`) |
| Tracking | MLflow |
| Packaging | Docker, Docker Compose |

## Project structure

```text
rag-pdf-qa/
├── app/
│   ├── config.py        # settings read from .env
│   ├── rag.py           # load -> split -> embed -> FAISS -> Gemini
│   └── main.py          # FastAPI: /health, /upload, /ask
├── ui/streamlit_app.py  # chat interface
├── eval/eval_questions.json
├── evaluate.py          # runs the test set and logs to MLflow
├── samples/zorvia_handbook.pdf   # fictional PDF for testing
├── scripts/             # Gemini connectivity diagnostics
├── Dockerfile, docker-compose.yml, requirements-docker.txt
├── requirements.txt
└── .env.example
```

## Setup (Windows PowerShell)

Requires Python 3.11 or 3.12 and a Gemini API key from https://aistudio.google.com/apikey

```powershell
git clone https://github.com/<your-username>/rag-pdf-qa.git
cd rag-pdf-qa
python -m venv .venv
.venv\Scripts\Activate.ps1
python -m pip install -r requirements.txt
copy .env.example .env      # then paste your key into .env
```
On macOS/Linux, activate with `source .venv/bin/activate` and copy with `cp`.

## Run

Terminal 1 (API):
```powershell
python -m uvicorn app.main:app --reload
```
Terminal 2 (UI):
```powershell
python -m streamlit run ui/streamlit_app.py
```
Open http://localhost:8501, upload `samples/zorvia_handbook.pdf` and ask a question. Interactive API docs are at http://127.0.0.1:8000/docs.

### API example

`POST /ask`
```json
{"question": "How many days of annual leave can be carried over?", "top_k": 4}
```
Response (shortened):
```json
{
  "answer": "Up to 8 days can be carried over; the rest expire on 31 March [1].",
  "sources": [{"id": 1, "file": "zorvia_handbook.pdf", "page": 2, "score": 0.91, "snippet": "..."}],
  "retrieval_seconds": 0.05,
  "generation_seconds": 2.1
}
```

## Evaluation with MLflow

`evaluate.py` builds a temporary index, asks the 10 questions in `eval/eval_questions.json` (9 answerable, 1 deliberately unanswerable) and logs parameters, metrics and a per-question CSV.

```powershell
python evaluate.py
python evaluate.py --chunk-size 500 --chunk-overlap 50 --top-k 3
python -m mlflow ui --backend-store-uri sqlite:///mlflow.db --port 5000
```

| Metric | Meaning |
|---|---|
| `retrieval_hit_rate` | The correct page was among the retrieved chunks |
| `answer_accuracy` | The answer contains the expected facts |
| `refusal_accuracy` | The model declines when the document has no answer |
| `overall_accuracy` | All questions combined |

### Results

| Run | chunk_size | overlap | top_k | retrieval_hit_rate | answer_accuracy | refusal_accuracy | overall_accuracy |
|---|---|---|---|---|---|---|---|
| baseline | 1000 | 150 | 4 | _fill in_ | _fill in_ | _fill in_ | _fill in_ |
| small chunks | 500 | 50 | 3 | _fill in_ | _fill in_ | _fill in_ | _fill in_ |
| large chunks | 1500 | 200 | 6 | _fill in_ | _fill in_ | _fill in_ | _fill in_ |

## Docker

```powershell
docker compose up --build
```
Runs the API on port 8000 and the UI on port 8501, using CPU-only PyTorch to keep the image small. The API key is passed in from `.env` at start-up and is never baked into the image.

> Status: the Docker files are provided but have not yet been verified on the author's machine.

## Design decisions

- **Grounded prompt:** the model may only use the retrieved context and must refuse otherwise, which limits hallucination.
- **Local embeddings:** free, private and fast enough on CPU.
- **Idempotent uploads:** re-uploading a file replaces its old chunks instead of duplicating them.
- **Separate evaluation:** retrieval and generation are scored separately so failures can be traced to the right stage.
- **Settings in `.env`:** chunk size, overlap, top-k and model name can change without code edits.

## Limitations

- One shared index for all users, with no authentication.
- No OCR, so scanned PDFs are not supported.
- Broad questions such as "summarize everything" only see `top_k` chunks, so they can miss parts of long documents. Raise `top_k` for those.
- Evaluation uses keyword matching, which is simple but not a full measure of answer quality.
- Gemini model names change over time; if a model is retired, update `GEMINI_MODEL`.