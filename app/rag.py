"""Core RAG logic:
PDF -> split into chunks -> Hugging Face embeddings -> FAISS index
question -> retrieve top-k chunks -> Gemini answers using only those chunks.
"""
import time
from pathlib import Path

from langchain_community.document_loaders import PyPDFLoader
from langchain_community.vectorstores import FAISS
from langchain_google_genai import ChatGoogleGenerativeAI
from langchain_huggingface import HuggingFaceEmbeddings
from langchain_text_splitters import RecursiveCharacterTextSplitter

from app import config

PROMPT_TEMPLATE = """You are a careful assistant answering questions about the user's PDF documents.

Rules:
1. Use ONLY the context below. Do not use outside knowledge.
2. If the answer is not in the context, say: "I could not find this in the uploaded document."
3. Cite the numbered context blocks you used, like [1] or [2][3], right after the claim they support.

Context:
{context}

Question: {question}

Answer:"""


def _to_text(content) -> str:
    """Gemini 3 models may return a list of content blocks instead of a plain string."""
    if isinstance(content, str):
        return content
    parts = []
    for block in content:
        if isinstance(block, str):
            parts.append(block)
        elif isinstance(block, dict) and block.get("type") == "text":
            parts.append(block.get("text", ""))
    return "".join(parts).strip()


class RAGPipeline:
    def __init__(
        self,
        index_dir=None,
        chunk_size=None,
        chunk_overlap=None,
        top_k=None,
        model=None,
        temperature=None,
    ):
        # Every setting defaults to config.py, but can be overridden (MLflow experiments do this).
        self.index_dir = Path(index_dir) if index_dir else config.INDEX_DIR
        self.index_dir.mkdir(parents=True, exist_ok=True)
        self.chunk_size = chunk_size or config.CHUNK_SIZE
        self.chunk_overlap = config.CHUNK_OVERLAP if chunk_overlap is None else chunk_overlap
        self.top_k = top_k or config.TOP_K
        self.model_name = model or config.GEMINI_MODEL
        self.temperature = config.TEMPERATURE if temperature is None else temperature

        self.embeddings = HuggingFaceEmbeddings(
            model_name=config.EMBEDDING_MODEL,
            encode_kwargs={"normalize_embeddings": True},
        )
        self.splitter = RecursiveCharacterTextSplitter(
            chunk_size=self.chunk_size,
            chunk_overlap=self.chunk_overlap,
        )
        self.llm = ChatGoogleGenerativeAI(
            model=self.model_name,
            temperature=self.temperature,
            timeout=60,      # give up on one Gemini call after 60 seconds
            max_retries=1,   # don't silently retry for minutes
        )
        self.vectorstore = None
        self._load_index_if_exists()

    # ---------- index management ----------
    def _load_index_if_exists(self):
        if (self.index_dir / "index.faiss").exists():
            # We created this file ourselves, so loading it (pickle-based) is safe.
            self.vectorstore = FAISS.load_local(
                str(self.index_dir),
                self.embeddings,
                allow_dangerous_deserialization=True,
            )

    @property
    def has_index(self) -> bool:
        return self.vectorstore is not None

    @property
    def chunk_count(self) -> int:
        return self.vectorstore.index.ntotal if self.vectorstore else 0

    def _remove_source(self, filename: str) -> int:
        """Delete all chunks that came from `filename`, so re-uploading never duplicates."""
        ids = [
            doc_id
            for doc_id, doc in self.vectorstore.docstore._dict.items()
            if doc.metadata.get("source") == filename
        ]
        if ids:
            self.vectorstore.delete(ids)
        return len(ids)

    def ingest_pdf(self, pdf_path: Path) -> dict:
        """Load a PDF, split it, embed the chunks and add them to the FAISS index."""
        pages = PyPDFLoader(str(pdf_path)).load()
        for page in pages:
            page.metadata["source"] = pdf_path.name
            page.metadata["page"] = int(page.metadata.get("page", 0)) + 1  # 1-based

        chunks = self.splitter.split_documents(pages)
        if not chunks:
            raise ValueError("No extractable text found (scanned PDFs need OCR).")

        replaced = 0
        if self.vectorstore is None:
            self.vectorstore = FAISS.from_documents(chunks, self.embeddings)
        else:
            replaced = self._remove_source(pdf_path.name)
            self.vectorstore.add_documents(chunks)
        self.vectorstore.save_local(str(self.index_dir))

        return {
            "file": pdf_path.name,
            "pages": len(pages),
            "chunks": len(chunks),
            "replaced_chunks": replaced,
        }

    # ---------- question answering ----------
    def ask(self, question: str, top_k: int | None = None) -> dict:
        k = top_k or self.top_k

        t0 = time.perf_counter()
        results = self.vectorstore.similarity_search_with_score(question, k=k)
        retrieval_s = time.perf_counter() - t0

        context = "\n\n".join(
            f"[{i}] (file: {doc.metadata.get('source')}, page: {doc.metadata.get('page')})\n"
            f"{doc.page_content}"
            for i, (doc, _) in enumerate(results, start=1)
        )

        t1 = time.perf_counter()
        response = self.llm.invoke(
            PROMPT_TEMPLATE.format(context=context, question=question)
        )
        generation_s = time.perf_counter() - t1

        sources = [
            {
                "id": i,
                "file": doc.metadata.get("source"),
                "page": doc.metadata.get("page"),
                "score": round(float(score), 4),  # FAISS distance: LOWER = more similar
                "snippet": doc.page_content[:300],
            }
            for i, (doc, score) in enumerate(results, start=1)
        ]

        return {
            "answer": _to_text(response.content),
            "sources": sources,
            "retrieval_seconds": round(retrieval_s, 3),
            "generation_seconds": round(generation_s, 3),
        }