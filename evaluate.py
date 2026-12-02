"""Runs the evaluation questions through the RAG pipeline and logs everything to MLflow.

Examples:
    python evaluate.py
    python evaluate.py --chunk-size 500 --chunk-overlap 50 --top-k 3
"""
import argparse
import json
import shutil
import tempfile
import time
from pathlib import Path

import mlflow
import pandas as pd

from app import config
from app.rag import RAGPipeline

REFUSAL_PHRASE = "could not find"


def keywords_ok(answer: str, keywords: list[str]) -> bool:
    a = answer.lower()
    return all(k.lower() in a for k in keywords)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--pdf", default=str(config.BASE_DIR / "samples" / "zorvia_handbook.pdf"))
    ap.add_argument("--questions", default=str(config.BASE_DIR / "eval" / "eval_questions.json"))
    ap.add_argument("--chunk-size", type=int, default=config.CHUNK_SIZE)
    ap.add_argument("--chunk-overlap", type=int, default=config.CHUNK_OVERLAP)
    ap.add_argument("--top-k", type=int, default=config.TOP_K)
    ap.add_argument("--model", default=config.GEMINI_MODEL)
    ap.add_argument("--run-name", default=None)
    ap.add_argument("--sleep", type=float, default=1.0, help="pause between questions (rate limits)")
    args = ap.parse_args()

    pdf_path = Path(args.pdf)
    if not pdf_path.exists():
        raise SystemExit(f"PDF not found: {pdf_path}. Upload it in the UI first, or pass --pdf.")
    questions = json.loads(Path(args.questions).read_text(encoding="utf-8"))

    # Build a throwaway index so experiments never touch your real vectorstore/ folder.
    tmp_index = tempfile.mkdtemp(prefix="rag_eval_")
    pipeline = RAGPipeline(
        index_dir=tmp_index,
        chunk_size=args.chunk_size,
        chunk_overlap=args.chunk_overlap,
        top_k=args.top_k,
        model=args.model,
    )
    ingest_info = pipeline.ingest_pdf(pdf_path)
    print("Indexed:", ingest_info)

    mlflow.set_tracking_uri("sqlite:///mlflow.db")
    mlflow.set_experiment("pdf-rag-evaluation")
    run_name = args.run_name or f"chunk{args.chunk_size}_ov{args.chunk_overlap}_k{args.top_k}"

    with mlflow.start_run(run_name=run_name):
        # ---- parameters: everything that defines this experiment ----
        mlflow.log_params({
            "embedding_model": config.EMBEDDING_MODEL,
            "gemini_model": args.model,
            "temperature": pipeline.temperature,
            "chunk_size": args.chunk_size,
            "chunk_overlap": args.chunk_overlap,
            "top_k": args.top_k,
            "pdf": pdf_path.name,
            "num_questions": len(questions),
            "chunks_indexed": pipeline.chunk_count,
        })

        rows = []
        for q in questions:
            error, answer, pages, r_s, g_s = "", "", [], None, None
            try:
                res = pipeline.ask(q["question"])
                answer = res["answer"]
                pages = [s["page"] for s in res["sources"]]
                r_s, g_s = res["retrieval_seconds"], res["generation_seconds"]
            except Exception as e:
                error = str(e)[:200]

            if q["answerable"]:
                retrieval_hit = q["expected_page"] in pages
                correct = bool(answer) and keywords_ok(answer, q["expected_keywords"])
            else:
                retrieval_hit = None
                correct = REFUSAL_PHRASE in answer.lower()

            rows.append({
                "id": q["id"], "question": q["question"], "answerable": q["answerable"],
                "retrieved_pages": pages, "retrieval_hit": retrieval_hit,
                "correct": correct, "answer": answer,
                "retrieval_s": r_s, "generation_s": g_s, "error": error,
            })
            print(f"[{q['id']:>2}] correct={correct!s:5} hit={retrieval_hit!s:5} {error}")
            time.sleep(args.sleep)

        df = pd.DataFrame(rows)
        ans = df[df["answerable"]]
        unans = df[~df["answerable"]]

        metrics = {
            "retrieval_hit_rate": float(ans["retrieval_hit"].astype(bool).mean()),
            "answer_accuracy": float(ans["correct"].mean()),
            "refusal_accuracy": float(unans["correct"].mean()) if len(unans) else 1.0,
            "overall_accuracy": float(df["correct"].mean()),
            "avg_retrieval_seconds": float(df["retrieval_s"].dropna().mean()),
            "avg_generation_seconds": float(df["generation_s"].dropna().mean()),
            "error_count": int((df["error"] != "").sum()),
        }
        mlflow.log_metrics(metrics)

        out_dir = Path(tempfile.mkdtemp(prefix="rag_eval_out_"))
        csv_path = out_dir / "evaluation_results.csv"
        df.to_csv(csv_path, index=False)
        mlflow.log_artifact(str(csv_path))

        print("\n=== RESULTS:", run_name, "===")
        for k, v in metrics.items():
            print(f"{k:26} {v:.3f}")

    shutil.rmtree(tmp_index, ignore_errors=True)


if __name__ == "__main__":
    main()