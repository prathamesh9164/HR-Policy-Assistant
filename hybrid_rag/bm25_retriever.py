from langchain_community.retrievers import BM25Retriever

from basic_rag.text_splitter import split_hr_documents


def get_bm25_retriever(k=3):
    """Create a keyword-based BM25 retriever from the HR policy chunks."""

    # Step 1: Load and split the HR policy documents into chunks
    chunks = split_hr_documents()

    # Step 2: Build the BM25 retriever from those chunks
    bm25_retriever = BM25Retriever.from_documents(chunks)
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
        print("Content:")
        print(doc.page_content)
