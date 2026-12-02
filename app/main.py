"""FastAPI backend: /health, /upload (add a PDF), /ask (answer a question)."""
from contextlib import asynccontextmanager
from pathlib import Path

from fastapi import FastAPI, File, HTTPException, UploadFile
from pydantic import BaseModel, Field

from app import config
from app.rag import RAGPipeline

pipeline: RAGPipeline | None = None


@asynccontextmanager
async def lifespan(app: FastAPI):
    # Load the embedding model and any saved index ONCE at startup, not per request.
    global pipeline
    pipeline = RAGPipeline()
    yield


app = FastAPI(title="PDF Question Answering API",
              version="1.0.0", lifespan=lifespan)


class AskRequest(BaseModel):
    question: str = Field(..., min_length=3, examples=[
                          "What is the main conclusion?"])
    top_k: int | None = Field(None, ge=1, le=20)


class Source(BaseModel):
    id: int
    file: str | None
    page: int | None
    score: float
    snippet: str


class AskResponse(BaseModel):
    answer: str
    sources: list[Source]
    retrieval_seconds: float
    generation_seconds: float


@app.get("/health")
def health():
    return {
        "status": "ok",
        "index_ready": pipeline.has_index,
        "model": config.GEMINI_MODEL,
    }


@app.post("/upload")
def upload_pdf(file: UploadFile = File(...)):
    if not file.filename or not file.filename.lower().endswith(".pdf"):
        raise HTTPException(
            status_code=400, detail="Only .pdf files are accepted.")

    # strips any folder parts from the name
    safe_name = Path(file.filename).name
    save_path = config.UPLOAD_DIR / safe_name
    save_path.write_bytes(file.file.read())

    try:
        return pipeline.ingest_pdf(save_path)
    except ValueError as e:
        raise HTTPException(status_code=422, detail=str(e))


@app.post("/ask", response_model=AskResponse)
def ask(req: AskRequest):
    if not pipeline.has_index:
        raise HTTPException(status_code=400, detail="Upload a PDF first.")
    try:
        return pipeline.ask(req.question, req.top_k)
    except Exception as e:  # Gemini/network/quota errors
        raise HTTPException(
            status_code=502, detail=f"LLM or retrieval error: {e}")
