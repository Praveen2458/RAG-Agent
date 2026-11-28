from pathlib import Path
import re
from pypdf import PdfReader
import chromadb
from sentence_transformers import SentenceTransformer

def load_and_chunk_pdf(pdf_path: Path, chunk_size: int = 200, overlap: int = 40) -> tuple[list[str], list[dict]]:
    reader = PdfReader(pdf_path)
    all_chunks, all_metadatas = [], []
    for page_num, page in enumerate(reader.pages, start=1):
        cleaned = re.sub(r"\s+", " ", page.extract_text() or "").strip()
        if not cleaned:
            continue
        for chunk in chunk_text(cleaned, chunk_size, overlap):
            all_chunks.append(chunk)
            all_metadatas.append({"source": pdf_path.name, "page": page_num})
    return all_chunks, all_metadatas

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
    pdfs_dir = Path(__file__).with_name("pdfs")
    all_chunks, all_metadatas = [], []

    print("1. Scanning and chunking PDFs...")
    for pdf_file in sorted(pdfs_dir.glob("*.pdf")):
        chunks, metadatas = load_and_chunk_pdf(pdf_file, chunk_size=200, overlap=40)
        print(f"  - {pdf_file.name}: {len(chunks)} chunks")
        all_chunks.extend(chunks)
        all_metadatas.extend(metadatas)

    print(f"2. Generating embeddings for {len(all_chunks)} total chunks...")
    embedder = SentenceTransformer("all-MiniLM-L6-v2")
    if not all_chunks:
        raise SystemExit(f"No PDFs found in {pdfs_dir}")
    embeddings = embedder.encode(all_chunks).tolist()

    print("3. Saving to ChromaDB with metadata...")
    db_path = str(Path(__file__).with_name("rag_db"))
    chroma_client = chromadb.PersistentClient(path=db_path)

    #delete old chromadb if it exists
    try:
        chroma_client.delete_collection(name="pdf_notes")
    except Exception:
        pass

    collection = chroma_client.create_collection(
        name="pdf_notes",
        metadata={"hnsw:space": "cosine"},
    )

    collection.upsert(
        ids=[f"chunk_{i}" for i in range(len(all_chunks))],
        documents=all_chunks,
        embeddings=embeddings,
        metadatas=all_metadatas, 
    )
    print("Done! Saved multiple PDFs to chunks with page metadata to ./rag_db")