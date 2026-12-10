from pathlib import Path
import re

import chromadb
from pypdf import PdfReader
from sentence_transformers import SentenceTransformer

_ABBREV_RE = re.compile(
    r"(?:\b(?:e\.g|i\.e|et\s+al|fig|figs|eq|eqs|sec|secs|tab|ref|refs|vs|etc|dr|prof|mr|ms|no|vol|pp|approx)\.$)",
    re.IGNORECASE,
)


def clean_pdf_text(raw: str) -> str:
    """Clean arXiv PDF extraction artifacts (hyphenated wraps, banners, whitespace)."""
    if not raw:
        return ""
    text = raw.replace("\r\n", "\n").replace("\r", "\n")
    # Rejoin words hyphenated across line breaks (e.g., "atten-\ntion" -> "attention")
    text = re.sub(r"([A-Za-z])-\s*\n\s*([A-Za-z])", r"\1\2", text)
    # Strip decorative banner lines / separator runs (====, ----, ____)
    text = re.sub(r"[=\-_]{4,}", " ", text)
    return re.sub(r"\s+", " ", text).strip()


def _split_sentences(text: str) -> list[str]:
    """Split text into sentences while avoiding common academic abbreviations."""
    if not text:
        return []
    parts = re.split(r"(?<=[.!?])(?:[\"'\)\]]+)?\s+(?=[A-Z0-9(\[\"'])", text.strip())
    sentences: list[str] = []
    for part in parts:
        part = part.strip()
        if not part:
            continue
        if sentences and _ABBREV_RE.search(sentences[-1]):
            sentences[-1] = f"{sentences[-1]} {part}"
        else:
            sentences.append(part)
    return sentences


def _split_oversized_sentence(sentence: str, chunk_size: int, overlap: int) -> list[str]:
    """Word-level sliding-window fallback when a single sentence exceeds chunk_size."""
    words = sentence.split()
    step = chunk_size - overlap
    return [
        " ".join(words[i : i + chunk_size])
        for i in range(0, len(words), step)
        if words[i : i + chunk_size]
    ]


def chunk_text(text: str, chunk_size: int = 220, overlap: int = 40) -> list[str]:
    """Split text into sentence-aware overlapping chunks of ~200-250 words."""
    if overlap < 0 or overlap >= chunk_size:
        raise ValueError("overlap must be non-negative and smaller than chunk_size")

    sentences = _split_sentences(text)
    if not sentences:
        return []

    chunks: list[str] = []
    current: list[str] = []
    current_words = 0

    for sent in sentences:
        sent_words = len(sent.split())
        if sent_words > chunk_size:
            if current:
                chunks.append(" ".join(current))
                current, current_words = [], 0
            chunks.extend(_split_oversized_sentence(sent, chunk_size, overlap))
            continue

        if current and current_words + sent_words > chunk_size:
            chunks.append(" ".join(current))
            # Carry over 1-2 trailing sentences up to ~overlap words that fit with sent
            tail: list[str] = []
            tail_words = 0
            for prev in reversed(current):
                pw = len(prev.split())
                if tail and (tail_words + pw > overlap or len(tail) >= 2):
                    break
                if tail_words + pw + sent_words > chunk_size:
                    break
                tail.insert(0, prev)
                tail_words += pw
            current = tail
            current_words = tail_words

        current.append(sent)
        current_words += sent_words

    if current:
        chunks.append(" ".join(current))
    return chunks


def load_and_chunk_pdf(
    pdf_path: Path, chunk_size: int = 220, overlap: int = 40
) -> tuple[list[str], list[str], list[dict]]:
    """Extract, clean, and sentence-chunk a PDF per page with deterministic IDs."""
    reader = PdfReader(pdf_path)
    all_ids, all_chunks, all_metadatas = [], [], []
    for page_num, page in enumerate(reader.pages, start=1):
        cleaned = clean_pdf_text(page.extract_text() or "")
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
    chunk_size: int = 220,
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
