from pathlib import Path
import re

import chromadb
from dotenv import load_dotenv
from google import genai
from google.genai import errors
from rank_bm25 import BM25Okapi
from sentence_transformers import CrossEncoder, SentenceTransformer


def tokenize(text: str) -> list[str]:
    """Lowercase alphanumeric tokenizer used for BM25 indexing and queries."""
    return re.findall(r"\w+", text.lower())


class RAGEngine:
    """Reusable hybrid RAG engine (ChromaDB + BM25 + RRF + CrossEncoder + Gemini)."""

    def __init__(
        self,
        db_path: str | Path | None = None,
        collection_name: str = "pdf_notes",
        embed_model: str = "all-MiniLM-L6-v2",
        rerank_model: str = "cross-encoder/ms-marco-MiniLM-L6-v2",
        llm_models: tuple[str, ...] = (
            "gemini-3.5-flash-lite",
            "gemini-2.5-flash",
            "gemini-2.5-flash-lite",
        ),
    ) -> None:
        load_dotenv()

        resolved_db = str(db_path or Path(__file__).with_name("rag_db"))
        self.chroma_client = chromadb.PersistentClient(path=resolved_db)
        self.collection = self.chroma_client.get_collection(name=collection_name)

        stored = self.collection.get(include=["documents", "metadatas"])
        self.all_ids: list[str] = stored["ids"]
        self.all_docs: list[str] = stored["documents"]
        self.all_metas: list[dict] = stored["metadatas"]

        self.doc_lookup: dict[str, tuple[str, dict]] = {
            doc_id: (doc, meta)
            for doc_id, doc, meta in zip(self.all_ids, self.all_docs, self.all_metas)
        }
        self.bm25 = BM25Okapi([tokenize(doc) for doc in self.all_docs])

        self.embedder = SentenceTransformer(embed_model)
        self.reranker = CrossEncoder(rerank_model)
        self.llm_client = genai.Client()
        self.llm_models = llm_models

    def hybrid_retrieve(
        self, question: str, fetch_k: int = 15, rrf_k: int = 60
    ) -> list[tuple[str, dict]]:
        """Retrieve candidate chunks via dense vector search + BM25 fused with RRF."""
        q_vector = self.embedder.encode([question]).tolist()
        vec_results = self.collection.query(query_embeddings=q_vector, n_results=fetch_k)
        vector_ids = vec_results["ids"][0]

        bm25_scores = self.bm25.get_scores(tokenize(question))
        top_bm25_idx = sorted(
            range(len(self.all_docs)), key=lambda i: bm25_scores[i], reverse=True
        )[:fetch_k]
        bm25_ids = [self.all_ids[i] for i in top_bm25_idx if bm25_scores[i] > 0]

        rrf_scores: dict[str, float] = {}
        for rank, doc_id in enumerate(vector_ids, start=1):
            rrf_scores[doc_id] = rrf_scores.get(doc_id, 0.0) + 1.0 / (rrf_k + rank)
        for rank, doc_id in enumerate(bm25_ids, start=1):
            rrf_scores[doc_id] = rrf_scores.get(doc_id, 0.0) + 1.0 / (rrf_k + rank)

        fused_ids = sorted(
            rrf_scores, key=lambda doc_id: rrf_scores[doc_id], reverse=True
        )[:fetch_k]
        return [self.doc_lookup[doc_id] for doc_id in fused_ids]

    def rerank(
        self, question: str, candidates: list[tuple[str, dict]], top_k: int = 5
    ) -> list[tuple[float, str, dict]]:
        """Score hybrid candidates with a CrossEncoder and return the top_k matches."""
        if not candidates:
            return []
        pairs = [(question, chunk) for chunk, _ in candidates]
        scores = self.reranker.predict(pairs)
        ranked = sorted(
            zip(scores, (c[0] for c in candidates), (c[1] for c in candidates)),
            key=lambda item: float(item[0]),
            reverse=True,
        )[:top_k]
        return [(float(score), chunk, meta) for score, chunk, meta in ranked]

    def retrieve(
        self, question: str, top_k: int = 5, fetch_k: int = 15
    ) -> list[dict]:
        """Run hybrid retrieval and reranking, returning structured match dicts."""
        candidates = self.hybrid_retrieve(question, fetch_k=fetch_k)
        ranked = self.rerank(question, candidates, top_k=top_k)
        return [
            {
                "source": (meta or {}).get("source", "unknown"),
                "page": (meta or {}).get("page", "?"),
                "text": chunk,
                "score": score,
                "rank": rank,
            }
            for rank, (score, chunk, meta) in enumerate(ranked, start=1)
        ]

    def generate_answer(
        self, question: str, ranked: list[tuple[float, str, dict]]
    ) -> str:
        """Build a grounded citation prompt and call Gemini with fallback on API errors."""
        formatted_chunks = []
        for _, chunk, meta in ranked:
            source = (meta or {}).get("source", "unknown")
            page = (meta or {}).get("page", "?")
            formatted_chunks.append(f"[{source}, page {page}]\n{chunk}")

        context = "\n\n".join(formatted_chunks)
        prompt = (
            "Answer the question using ONLY the context below. "
            "Cite both the file name and page number like (attention.pdf, Page 3) for every claim.\n"
            'If the answer is not in the context, say "I cannot find that in the provided documents."\n'
            f"Context:\n{context}\n"
            f"Question: {question}"
        )

        last_error: Exception | None = None
        for model_name in self.llm_models:
            try:
                response = self.llm_client.models.generate_content(
                    model=model_name,
                    contents=prompt,
                )
                return response.text
            except errors.APIError as err:
                last_error = err

        raise last_error  # type: ignore[misc]

    def ask(
        self, question: str, top_k: int = 5, fetch_k: int = 15
    ) -> tuple[str, list[tuple[float, str, dict]]]:
        """Run full hybrid retrieval, reranking, and grounded answer generation."""
        candidates = self.hybrid_retrieve(question, fetch_k=fetch_k)
        ranked = self.rerank(question, candidates, top_k=top_k)
        answer = self.generate_answer(question, ranked)
        return answer, ranked
