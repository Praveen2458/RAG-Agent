from pathlib import Path
import chromadb
from dotenv import load_dotenv
from google import genai
from sentence_transformers import SentenceTransformer, CrossEncoder

load_dotenv()

db_path = str(Path(__file__).with_name("rag_db"))
chroma_client = chromadb.PersistentClient(path=db_path)
collection = chroma_client.get_collection(name="pdf_notes")

embedder = SentenceTransformer("all-MiniLM-L6-v2")
reranker = CrossEncoder("cross-encoder/ms-marco-MiniLM-L6-v2")
llm_client = genai.Client()

def ask_pdf(question: str, top_k: int = 3, fetch_k: int = 15) -> str:
    q_vector = embedder.encode([question]).tolist()
    results = collection.query(
        query_embeddings=q_vector,
        n_results=fetch_k,
        include=["documents", "metadatas"],
    )

    chunks = results["documents"][0]
    metadatas = results["metadatas"][0]

    pairs = [(question, chunk) for chunk in chunks]
    rerank_scores = reranker.predict(pairs)

    ranked = sorted(
        zip(rerank_scores, chunks, metadatas),
        key=lambda item: item[0],
        reverse=True,
    )[:top_k]

    print("\n Reranked Top Matches")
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