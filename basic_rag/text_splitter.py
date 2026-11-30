
from basic_rag.document_loader import load_hr_documents
from langchain_text_splitters import RecursiveCharacterTextSplitter


def split_hr_documents():
    # Step 1: Load original documents
    documents = load_hr_documents()

    # Step 2: Initialize text splitter
    text_splitter = RecursiveCharacterTextSplitter(
        chunk_size=500,
        chunk_overlap=100,
        separators=["\n\n", "\n", " ", ""]
    )

    # Step 3: Split documents into chunks
    chunks = text_splitter.split_documents(documents)

    return chunks


if __name__ == "__main__":
    chunks = split_hr_documents()

    print("=" * 50)
    print("TEXT SPLITTING RESULTS")
    print("=" * 50)

    print(f"Original documents: 6")
    print(f"Total chunks generated: {len(chunks)}")

    for index, chunk in enumerate(chunks, start=1):
        print(f"\nCHUNK {index}")
        print("Source:", chunk.metadata.get("source"))
        print("Characters:", len(chunk.page_content))
        print("Content:")
        print(chunk.page_content)
        print("-" * 50)
