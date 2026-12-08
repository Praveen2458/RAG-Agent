from pathlib import Path
import re

import chromadb
from pypdf import PdfReader
from sentence_transformers import SentenceTransformer


def chunk_text(text: str, chunk_size: int = 200, overlap: int = 40) -> list[str]:
    """Split text into overlapping word chunks."""
    if overlap >= chunk_size:
        raise ValueError("overlap must be smaller than chunk_size")
    words = text.split()
    chunks = []
    step = chunk_size - overlap
    for i in range(0, len(words), step):
        chunk = " ".join(words[i : i + chunk_size])
        if chunk:
            chunks.append(chunk)
    return chunks


def load_and_chunk_pdf(
    pdf_path: Path, chunk_size: int = 200, overlap: int = 40
) -> tuple[list[str], list[str], list[dict]]:
    """Extract, clean, and chunk a PDF per page with deterministic IDs and metadata."""
    reader = PdfReader(pdf_path)
    all_ids, all_chunks, all_metadatas = [], [], []
    for page_num, page in enumerate(reader.pages, start=1):
        cleaned = re.sub(r"\s+", " ", page.extract_text() or "").strip()
        if not cleaned:
            continue
        for chunk_idx, chunk in enumerate(
            chunk_text(cleaned, chunk_size, overlap), start=1
        ):
            all_ids.append(f"{pdf_path.stem}_p{page_num}_c{chunk_idx}")
            all_chunks.append(chunk)
            all_metadatas.append({"source": pdf_path.name, "page": page_num})
    return all_ids, all_chunks, all_metadatas


def _get_default_collection(
    db_path: Path | None = None, collection_name: str = "pdf_notes"
):
    resolved_db = str(db_path or Path(__file__).with_name("rag_db"))
    chroma_client = chromadb.PersistentClient(path=resolved_db)
    return chroma_client.get_or_create_collection(
        name=collection_name,
        metadata={"hnsw:space": "cosine"},
    )


def ingest_pdf(
    pdf_path: str | Path,
    collection=None,
    embedder=None,
    chunk_size: int = 200,
    overlap: int = 40,
) -> int:
    """Incrementally index a single PDF into ChromaDB and return chunks added."""
    path = Path(pdf_path)
    if collection is None:
        collection = _get_default_collection()
    if embedder is None:
        embedder = SentenceTransformer("all-MiniLM-L6-v2")

    ids, chunks, metadatas = load_and_chunk_pdf(
        path, chunk_size=chunk_size, overlap=overlap
    )

    collection.delete(where={"source": path.name})
    if not chunks:
        return 0

    embeddings = embedder.encode(chunks).tolist()
    collection.upsert(
        ids=ids,
        documents=chunks,
        embeddings=embeddings,
        metadatas=metadatas,
    )
    return len(chunks)


def main() -> None:
    """Incrementally ingest all PDFs in ./pdfs into ./rag_db without wiping it."""
    pdfs_dir = Path(__file__).with_name("pdfs")
    pdf_files = sorted(pdfs_dir.glob("*.pdf"))
    if not pdf_files:
        raise SystemExit(f"No PDFs found in {pdfs_dir}")

    collection = _get_default_collection()
    embedder = SentenceTransformer("all-MiniLM-L6-v2")

    print("1. Incrementally indexing PDFs into ChromaDB...")
    total_chunks = 0
    for pdf_file in pdf_files:
        count = ingest_pdf(pdf_file, collection=collection, embedder=embedder)
        print(f"  - {pdf_file.name}: {count} chunks")
        total_chunks += count

    print(f"Done! Indexed {total_chunks} chunks into ./rag_db (collection total: {collection.count()})")


if __name__ == "__main__":
    main()
