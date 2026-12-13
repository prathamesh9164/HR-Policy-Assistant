from pathlib import Path

from langchain_community.document_loaders import TextLoader


# Locate the data directory
DATA_DIR = Path(__file__).resolve().parent.parent / "data"


def load_hr_documents():

    documents = []

    # Find all TXT files in deterministic order
    file_paths = sorted(DATA_DIR.glob("*.txt"))

    for file_path in file_paths:

        # Load document
        loader = TextLoader(
            str(file_path),
            encoding="utf-8"
        )

        loaded_docs = loader.load()

        documents.extend(loaded_docs)

    return documents


if __name__ == "__main__":

    docs = load_hr_documents()

    print("=" * 50)
    print("HR DOCUMENT LOADING RESULTS")
    print("=" * 50)

    print(f"Total documents loaded: {len(docs)}")

    for index, doc in enumerate(docs, start=1):

        print(f"\nDocument {index}")
        print("Source:", doc.metadata.get("source"))
        print("Characters:", len(doc.page_content))
        print("Preview:", doc.page_content[:150])

    print("\nDocument loading completed.")