from langchain_classic.retrievers import EnsembleRetriever

from basic_rag.vector_store import load_vector_store
from hybrid_rag.bm25_retriever import get_bm25_retriever
from hybrid_rag.query_decomposer import DecomposingHybridRetriever


def get_hybrid_retriever(k=3, bm25_weight=0.5, semantic_weight=0.5, decompose=False):
    """Combine ChromaDB semantic search and BM25 keyword search using RRF.

    When decompose=True, wraps the semantic-first EnsembleRetriever with
    DecomposingHybridRetriever to handle multi-clause questions.
    """

    # Step 1: Load the ChromaDB vector store and create the semantic retriever
    vector_store = load_vector_store()
    semantic_retriever = vector_store.as_retriever(search_kwargs={"k": k})

    # Step 2: Create the keyword-based retriever (BM25)
    bm25_retriever = get_bm25_retriever(k=k)

    # Step 3: Combine both retrievers using EnsembleRetriever (Reciprocal Rank Fusion).
    # Semantic candidates enter first so exact equal-weight RRF ties resolve semantically.
    hybrid_retriever = EnsembleRetriever(
        retrievers=[semantic_retriever, bm25_retriever],
        weights=[semantic_weight, bm25_weight],
    )

    if decompose:
        return DecomposingHybridRetriever(base_retriever=hybrid_retriever, top_k=k)

    return hybrid_retriever


if __name__ == "__main__":
    query = "What is the 15-minute grace period?"
    retriever = get_hybrid_retriever(k=3)

    results = retriever.invoke(query)

    print("=" * 60)
    print("HYBRID RETRIEVER TEST (BM25 + ChromaDB)")
    print("=" * 60)
    print("Query:", query)
    print(f"Total combined results: {len(results)}")

    for i, doc in enumerate(results[:3], start=1):
        print(f"\nResult {i}")
        print("-" * 40)
        print("Source:", doc.metadata.get("source"))
        print("Content:")
        print(doc.page_content)
