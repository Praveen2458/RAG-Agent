from pathlib import Path
import re
from pypdf import PdfReader
import chromadb
from sentence_transformers import SentenceTransformer

def load_pdf(pdf_path: Path) -> str:
    reader = PdfReader(pdf_path)
    pages_text = []
    for page in reader.pages:
        raw = page.extract_text() or ""
        cleaned = re.sub(r"\s+", " ", raw).strip()
        if cleaned:
            pages_text.append(cleaned) 
    return " ".join(pages_text)

def chunk_text(text: str, chunk_size: int = 200, overlap: int = 40) -> list[str]:
    words = text.split()
    chunks = []
    step = chunk_size - overlap
    for i in range(0, len(words), step):
        chunk = " ".join(words[i : i + chunk_size])
        if chunk:
            chunks.append(chunk)
    return chunks  

if __name__ == "__main__":
    pdf_file = Path(__file__).with_name("notes.pdf")
    print("1. Extracting text from pdf...")
    full_text = load_pdf(pdf_file)

    print("2. Chunking text...")
    chunks = chunk_text(full_text, chunk_size=200, overlap=40)
    print(f" Created {len(chunks)} chunks.")

    print("3. Generating embeddings")
    embedder = SentenceTransformer("all-MiniLM-L6-v2")
    embeddings = embedder.encode(chunks).tolist()

    print("4. Saving to ChromaDB...")
    db_path = str(Path(__file__).with_name("rag_db"))
    chroma_client = chromadb.PersistentClient(path=db_path)
    collection = chroma_client.get_or_create_collection(
        name="pdf_notes",
        metadata={"hnsw:space": "cosine"},
    )

    collection.upsert(
        ids=[f"chunk_{i}" for i in range(len(chunks))],
        documents=chunks,
        embeddings=embeddings,
    )
    print("Done! Database saved to ./rag_db")