from pathlib import Path
import chromadb
from dotenv import load_dotenv
from google import genai
from sentence_transformers import SentenceTransformer, CrossEncoder
import re
from rank_bm25 import BM25Okapi

load_dotenv()

db_path = str(Path(__file__).with_name("rag_db"))
chroma_client = chromadb.PersistentClient(path=db_path)
collection = chroma_client.get_collection(name="pdf_notes")

#BM25
def tokenize(text: str) -> list[str]:
    return re.findall(r"\w+", text.lower())

stored = collection.get(include=["documents", "metadatas"])
all_ids = stored["ids"]
all_docs = stored["documents"]
all_metas = stored["metadatas"]

doc_lookup = {
    doc_id: (doc, meta)
    for doc_id, doc, meta in zip(all_ids, all_docs, all_metas)
}
bm25 = BM25Okapi([tokenize(doc) for doc in all_docs])

embedder = SentenceTransformer("all-MiniLM-L6-v2")
reranker = CrossEncoder("cross-encoder/ms-marco-MiniLM-L6-v2")
llm_client = genai.Client()

def hybrid_retrieve(question: str, fetch_k: int = 15, rrf_k: int = 60) -> list[tuple[str, dict]]:
    q_vector = embedder.encode([question]).tolist()
    vec_results = collection.query(query_embeddings=q_vector, n_results=fetch_k)
    vector_ids = vec_results["ids"][0]

    bm25_scores = bm25.get_scores(tokenize(question))
    top_bm25_idx = sorted(
        range(len(all_docs)), key=lambda i: bm25_scores[i], reverse=True
    )[:fetch_k]
    bm25_ids = [all_ids[i] for i in top_bm25_idx if bm25_scores[i] > 0]

    #Reciprocal Rank fusion
    rrf_scores: dict[str, float] = {}
    for rank, doc_id in enumerate(vector_ids, start=1):
        rrf_scores[doc_id] = rrf_scores.get(doc_id, 0.0) + 1.0 / (rrf_k + rank)
    for rank, doc_id in enumerate(bm25_ids, start=1):
        rrf_scores[doc_id] = rrf_scores.get(doc_id, 0.0) + 1.0 / (rrf_k + rank)
    
    fused_ids = sorted(rrf_scores, key=lambda doc_id: rrf_scores[doc_id], reverse=True)[:fetch_k]
    return [doc_lookup[doc_id] for doc_id in fused_ids]

def ask_pdf(question: str, top_k: int = 5, fetch_k: int = 15) -> str:
    candidates = hybrid_retrieve(question, fetch_k=fetch_k)
    chunks = [c[0] for c in candidates]
    metadatas = [c[1] for c in candidates]

    pairs = [(question, chunk) for chunk in chunks]
    rerank_scores = reranker.predict(pairs)

    ranked = sorted(
        zip(rerank_scores, chunks, metadatas),
        key=lambda item: item[0],
        reverse=True,
    )[:top_k]

    print("\n Hybrid Search + Reranked Top Matches")
    formatted_chunks = []
    for score, chunk, meta in ranked:
        source = meta.get("source", "unknown")
        page = meta.get("page", "?")
        print(f" [rerank: {score:.3f}] [{source}, Page {page}] {chunk[:100]}...")
        formatted_chunks.append(f"[{source}, page {page}]\n{chunk}")

    context = "\n\n".join(formatted_chunks)
    prompt = f"""Answer the question using ONLY the context below. Cite both the file name and page number like (attention.pdf, Page 3) for every claim.
    If the answer is not in the context, say "I cannot find that in the provided documents."
    Context:{context}
    Question:{question}"""   

    response = llm_client.models.generate_content(
        model="gemini-3.5-flash-lite",
        contents=prompt,
    )
    return response.text

if __name__ == "__main__":
    while True:
        user_query = input("\nAsk a question (or 'exit'): ").strip()
        if user_query.lower() == "exit":
            break
        if user_query:
            print("\nAnswer: ", ask_pdf(user_query))