from rag_engine import RAGEngine


def main() -> None:
    """Interactive CLI loop for querying indexed PDFs via RAGEngine."""
    engine = RAGEngine()

    while True:
        user_query = input("\nAsk a question (or 'exit'): ").strip()
        if user_query.lower() == "exit":
            break
        if not user_query:
            continue

        answer, matches = engine.ask(user_query)

        print("\nHybrid Search + Reranked Top Matches")
        for score, chunk, meta in matches:
            source = (meta or {}).get("source", "unknown")
            page = (meta or {}).get("page", "?")
            print(f" [rerank: {score:.3f}] [{source}, Page {page}] {chunk[:100]}...")

        print("\nAnswer:", answer)


if __name__ == "__main__":
    main()
