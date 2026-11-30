import shutil
from pathlib import Path

from langchain_chroma import Chroma

from basic_rag.embedding_model import get_embedding_model
from basic_rag.text_splitter import split_hr_documents


# Location to save ChromaDB database
VECTOR_STORE_PATH = Path(__file__).resolve().parent / "chroma_db"
COLLECTION_NAME = "hr_policies"


def build_vector_store():
    """Create and save a ChromaDB vector database."""

    print("Loading HR policy chunks...")
    chunks = split_hr_documents()
    print(f"Total chunks: {len(chunks)}")

    print("\nLoading embedding model...")
    embedding_model = get_embedding_model()

    # Clear existing ChromaDB folder so re-running does not duplicate chunks
    if VECTOR_STORE_PATH.exists():
        shutil.rmtree(VECTOR_STORE_PATH)

    print("\nCreating ChromaDB vector store...")
    vector_store = Chroma.from_documents(
        documents=chunks,
        embedding=embedding_model,
        collection_name=COLLECTION_NAME,
        persist_directory=str(VECTOR_STORE_PATH),
    )

    print("\nChromaDB vector store created successfully!")
    print(f"Saved at: {VECTOR_STORE_PATH}")

    return vector_store


def load_vector_store():
    """Load previously saved ChromaDB vector database."""

    embedding_model = get_embedding_model()

    vector_store = Chroma(
        collection_name=COLLECTION_NAME,
        embedding_function=embedding_model,
        persist_directory=str(VECTOR_STORE_PATH),
    )

    return vector_store


def search_hr_policies(query, k=3):
    """Retrieve the most relevant HR policy chunks."""

    vector_store = load_vector_store()
    results = vector_store.similarity_search(query, k=k)

    print("\nSEARCH QUERY:", query)
    print("=" * 60)

    for i, doc in enumerate(results, start=1):
        print(f"\nResult {i}")
        print("-" * 40)
        print("Content:")
        print(doc.page_content)
        print("\nMetadata:")
        print(doc.metadata)


if __name__ == "__main__":
    build_vector_store()

    search_hr_policies(
        "How many casual leave days can an employee take annually?",
        k=3,
    )
