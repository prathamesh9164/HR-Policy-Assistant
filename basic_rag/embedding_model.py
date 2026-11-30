
from langchain_huggingface import HuggingFaceEmbeddings

def get_embedding_model():

    embedding_model = HuggingFaceEmbeddings(
        model_name="sentence-transformers/all-MiniLM-L6-v2",
        model_kwargs={"device": "cpu"},
        encode_kwargs={"normalize_embeddings": True}
    )

    return embedding_model


if __name__ == "__main__":

    model = get_embedding_model()

    sample_text = [
        "Employees receive 12 casual leave days per year.",
        "Employees receive 10 sick leave days per year.",
        "The company provides internet reimbursement."
    ]

    embeddings = model.embed_documents(sample_text)

    print("=" * 50)
    print("EMBEDDING MODEL TEST")
    print("=" * 50)

    print("Number of sentences:", len(sample_text))
    print("Embedding dimensions:", len(embeddings[0]))
    print("First embedding preview:", embeddings[0][:10])

    print("\nEmbedding generation successful.")
