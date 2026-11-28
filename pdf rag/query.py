from pathlib import Path
import chromadb
from dotenv import load_dotenv
from google import genai
from sentence_transformers import SentenceTransformer

load_dotenv()

db_path = str(Path(__file__).with_name("rag_db"))
chroma_client = chromadb.PersistentClient(path=db_path)
collection = chroma_client.get_collection(name="pdf_notes")

embedder = SentenceTransformer("all-MiniLM-L6-v2")
llm_client = genai.Client()

def ask_pdf(question: str, top_k: int = 3) -> str:
    q_vector = embedder.encode([question]).tolist()
    results = collection.query(
        query_embeddings=q_vector,
        n_results=top_k,
        include=["documents", "metadatas", "distances"],
    )

    chunks = results["documents"][0]
    metadatas = results["metadatas"][0]
    distances = results["distances"][0]

    print("\nTop Matches")
    formatted_chunks = []
    for chunk, meta, dist in zip(chunks, metadatas, distances):
        source = meta.get("source", "unknown")
        page = meta.get("page", "?")
        print(f" [similarity: {1 - dist:.3f}] [{source}, Page {page}] {chunk[:100]}...")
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