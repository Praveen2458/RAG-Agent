import logging
from pathlib import Path
import re

import chromadb
from dotenv import load_dotenv
from google import genai
from google.genai import errors, types
from rank_bm25 import BM25Okapi
from sentence_transformers import CrossEncoder, SentenceTransformer

logger = logging.getLogger(__name__)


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
            "gemini-3.5-flash",
            "gemini-3.6-flash",
        ),
    ) -> None:
        load_dotenv()

        resolved_db = str(db_path or Path(__file__).with_name("rag_db"))
        self.chroma_client = chromadb.PersistentClient(path=resolved_db)
        self.collection = self.chroma_client.get_or_create_collection(
            name=collection_name,
            metadata={"hnsw:space": "cosine"},
        )

        self.all_ids: list[str] = []
        self.all_docs: list[str] = []
        self.all_metas: list[dict] = []
        self.doc_lookup: dict[str, tuple[str, dict]] = {}
        self.bm25: BM25Okapi | None = None
        self.refresh_index()

        self.embedder = SentenceTransformer(embed_model)
        self.reranker = CrossEncoder(rerank_model)
        self.llm_client = genai.Client()
        self.llm_models = llm_models

    def refresh_index(self) -> None:
        """Reload documents and metadata from ChromaDB and rebuild the BM25 index."""
        stored = self.collection.get(include=["documents", "metadatas"])
        self.all_ids = stored.get("ids") or []
        self.all_docs = stored.get("documents") or []
        self.all_metas = stored.get("metadatas") or []

        self.doc_lookup = {
            doc_id: (doc, meta)
            for doc_id, doc, meta in zip(self.all_ids, self.all_docs, self.all_metas)
        }
        self.bm25 = (
            BM25Okapi([tokenize(doc) for doc in self.all_docs])
            if self.all_docs
            else None
        )

    def _hybrid_rrf_ranked(
        self, question: str, fetch_k: int = 15, rrf_k: int = 60
    ) -> list[tuple[float, str, dict]]:
        """Run dense + BM25 retrieval fused via RRF and return (rrf_score, doc, meta)."""
        if not self.all_docs:
            return []

        n_results = min(fetch_k, len(self.all_docs))
        q_vector = self.embedder.encode([question]).tolist()
        vec_results = self.collection.query(query_embeddings=q_vector, n_results=n_results)
        vector_ids = vec_results["ids"][0]

        bm25_ids: list[str] = []
        if self.bm25 is not None:
            bm25_scores = self.bm25.get_scores(tokenize(question))
            top_bm25_idx = sorted(
                range(len(self.all_docs)), key=lambda i: bm25_scores[i], reverse=True
            )[:n_results]
            bm25_ids = [self.all_ids[i] for i in top_bm25_idx if bm25_scores[i] > 0]

        rrf_scores: dict[str, float] = {}
        for rank, doc_id in enumerate(vector_ids, start=1):
            rrf_scores[doc_id] = rrf_scores.get(doc_id, 0.0) + 1.0 / (rrf_k + rank)
        for rank, doc_id in enumerate(bm25_ids, start=1):
            rrf_scores[doc_id] = rrf_scores.get(doc_id, 0.0) + 1.0 / (rrf_k + rank)

        fused_ids = sorted(
            rrf_scores, key=lambda doc_id: rrf_scores[doc_id], reverse=True
        )[:n_results]
        return [
            (rrf_scores[doc_id], *self.doc_lookup[doc_id])
            for doc_id in fused_ids
        ]

    def hybrid_retrieve(
        self, question: str, fetch_k: int = 15, rrf_k: int = 60
    ) -> list[tuple[str, dict]]:
        """Retrieve candidate chunks via dense vector search + BM25 fused with RRF."""
        return [
            (doc, meta)
            for _, doc, meta in self._hybrid_rrf_ranked(
                question, fetch_k=fetch_k, rrf_k=rrf_k
            )
        ]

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

    @staticmethod
    def _format_matches(ranked: list[tuple[float, str, dict]]) -> list[dict]:
        """Format ranked (score, chunk, meta) tuples into structured match dicts."""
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

    def retrieve(
        self,
        question: str,
        top_k: int = 5,
        fetch_k: int = 15,
        mode: str = "hybrid_rerank",
    ) -> list[dict]:
        """Retrieve top_k chunks using 'dense', 'hybrid', or 'hybrid_rerank'."""
        if not self.all_docs:
            return []

        if mode == "dense":
            n_results = min(top_k, len(self.all_docs))
            q_vector = self.embedder.encode([question]).tolist()
            results = self.collection.query(
                query_embeddings=q_vector,
                n_results=n_results,
                include=["documents", "metadatas", "distances"],
            )
            ranked = [
                (1.0 - float(dist), doc, meta)
                for doc, meta, dist in zip(
                    results["documents"][0],
                    results["metadatas"][0],
                    results["distances"][0],
                )
            ]
            return self._format_matches(ranked)

        if mode == "hybrid":
            rrf_ranked = self._hybrid_rrf_ranked(
                question, fetch_k=max(fetch_k, top_k)
            )[:top_k]
            return self._format_matches(rrf_ranked)

        if mode == "hybrid_rerank":
            candidates = self.hybrid_retrieve(question, fetch_k=fetch_k)
            ranked = self.rerank(question, candidates, top_k=top_k)
            return self._format_matches(ranked)

        raise ValueError(
            f"Unsupported retrieve mode {mode!r}; expected 'dense', 'hybrid', or 'hybrid_rerank'."
        )

    def generate_answer(
        self, question: str, ranked: list[tuple[float, str, dict]]
    ) -> str:
        """Build a grounded citation prompt and call Gemini with fallback on API errors."""
        if not self.llm_models:
            raise ValueError("llm_models must not be empty")

        formatted_chunks = []
        for _, chunk, meta in ranked:
            source = (meta or {}).get("source", "unknown")
            page = (meta or {}).get("page", "?")
            formatted_chunks.append(f"[{source}, page {page}]\n{chunk}")

        context = "\n\n".join(formatted_chunks)
        prompt = (
            "Answer the question using ONLY the context below. "
            "Cite both the file name and page number like (document.pdf, Page 3) for every claim.\n"
            'If the answer is not in the context, say "I cannot find that in the provided documents."\n'
            f"Context:\n{context}\n"
            f"Question: {question}"
        )

        config = types.GenerateContentConfig(temperature=0.0)
        last_error: Exception | None = None
        for model_name in self.llm_models:
            try:
                response = self.llm_client.models.generate_content(
                    model=model_name,
                    contents=prompt,
                    config=config,
                )
                return response.text
            except errors.APIError as err:
                logger.warning(
                    "Gemini model %s failed (%s); falling back.", model_name, err
                )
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
