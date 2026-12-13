import re

from langchain_community.retrievers import BM25Retriever

from basic_rag.text_splitter import split_hr_documents


# Matches alphanumeric tokens, keeping internal decimals/times/comma-numbers (e.g., 9:15, 5,00,000, 1.2)
_BM25_TOKEN_RE = re.compile(r"[a-z0-9]+(?:[.:,][a-z0-9]+)*")
_POSSESSIVE_RE = re.compile(r"(?:'|\u2019)s?\b")


def normalize_bm25_tokens(text: str) -> list[str]:
    """Normalize text into consistent lowercase tokens for BM25 indexing and querying.

    - Lowercases text so 'OVERTIME', 'Overtime', and 'overtime' share one token.
    - Strips trailing possessives and surrounding punctuation ('overtime?' -> 'overtime').
    - Preserves meaningful numbers, times (9:15), and formatted amounts (5,00,000).
    - Splits hyphenated/slashed terms ('15-minute', 'half-day', 'work-from-home') so parts match naturally.
    - Returns [] safely on empty or punctuation-only input.
    """
    if not text or not isinstance(text, str):
        return []

    normalized = _POSSESSIVE_RE.sub("", text.lower())
    return _BM25_TOKEN_RE.findall(normalized)


def get_bm25_retriever(k=3, documents=None):
    """Create a normalized keyword-based BM25 retriever from the HR policy chunks."""

    # Step 1: Load and split the HR policy documents into chunks (unless provided)
    chunks = list(documents) if documents is not None else split_hr_documents()
    if not chunks:
        raise ValueError("Cannot build BM25Retriever from an empty chunk list.")

    # Step 2: Build the BM25 retriever with shared query/document normalization
    bm25_retriever = BM25Retriever.from_documents(
        chunks,
        preprocess_func=normalize_bm25_tokens,
    )
    bm25_retriever.k = k

    return bm25_retriever


if __name__ == "__main__":
    query = "What is the 15-minute grace period?"
    retriever = get_bm25_retriever(k=3)

    results = retriever.invoke(query)

    print("=" * 60)
    print("BM25 KEYWORD SEARCH TEST")
    print("=" * 60)
    print("Query:", query)

    for i, doc in enumerate(results, start=1):
        print(f"\nResult {i}")
        print("-" * 40)
        print("Source:", doc.metadata.get("source"))
        print("Section:", doc.metadata.get("section_id"), "-", doc.metadata.get("section_title"))
        print("Content:")
        print(doc.page_content)
