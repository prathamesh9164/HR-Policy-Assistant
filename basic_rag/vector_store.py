import gc
import hashlib
import json
import shutil
import uuid
from pathlib import Path

from langchain_chroma import Chroma

from basic_rag.embedding_model import get_embedding_model
from basic_rag.text_splitter import (
    CHUNKING_STRATEGY_VERSION,
    DEFAULT_CHUNK_OVERLAP,
    DEFAULT_CHUNK_SIZE,
    split_hr_documents,
)


# Location to save ChromaDB database
VECTOR_STORE_PATH = Path(__file__).resolve().parent / "chroma_db"
COLLECTION_NAME = "hr_policies"
MANIFEST_FILENAME = ".chroma_manifest.json"


def compute_index_manifest(
    chunks,
    chunk_size: int = DEFAULT_CHUNK_SIZE,
    chunk_overlap: int = DEFAULT_CHUNK_OVERLAP,
    embedding_model_name: str = "sentence-transformers/all-MiniLM-L6-v2",
) -> dict:
    """Compute a deterministic fingerprint for the chunking config and source chunks."""
    source_hashes: dict[str, list[str]] = {}
    chunk_ids: list[str] = []

    for idx, chunk in enumerate(chunks):
        src_name = str(chunk.metadata.get("source_name") or Path(str(chunk.metadata.get("source", "Unknown"))).name)
        chunk_id = str(chunk.metadata.get("chunk_id") or f"chunk_{idx}")
        chunk_ids.append(chunk_id)
        content_sig = hashlib.sha256(chunk.page_content.encode("utf-8")).hexdigest()[:16]
        source_hashes.setdefault(src_name, []).append(f"{chunk_id}:{content_sig}")

    payload = {
        "chunking_strategy": CHUNKING_STRATEGY_VERSION,
        "chunk_size": chunk_size,
        "chunk_overlap": chunk_overlap,
        "embedding_model": embedding_model_name,
        "chunk_count": len(chunks),
        "chunk_ids": chunk_ids,
        "sources": {k: source_hashes[k] for k in sorted(source_hashes)},
    }
    manifest_hash = hashlib.sha256(
        json.dumps(payload, sort_keys=True).encode("utf-8")
    ).hexdigest()
    payload["manifest_hash"] = manifest_hash
    return payload


def _read_manifest(store_path: Path) -> dict | None:
    """Load the saved index manifest if present and valid."""
    manifest_file = store_path / MANIFEST_FILENAME
    if not manifest_file.exists():
        return None
    try:
        return json.loads(manifest_file.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError):
        return None


def _release_chroma_handles(db_instance) -> None:
    """Safely close a ChromaDB client so refcounts and Windows SQLite handles release cleanly."""
    if db_instance is None:
        return
    try:
        client = getattr(db_instance, "_client", None)
        if client is not None and hasattr(client, "close"):
            client.close()
    except Exception:
        pass
    finally:
        gc.collect()


def _is_index_up_to_date(store_path: Path, expected_manifest: dict, collection_name: str, embedding_model) -> bool:
    """Verify manifest hash and ChromaDB collection count/IDs match expected chunks."""
    if not store_path.exists():
        return False

    saved = _read_manifest(store_path)
    if not saved or saved.get("manifest_hash") != expected_manifest.get("manifest_hash"):
        return False

    existing_db = None
    try:
        existing_db = Chroma(
            collection_name=collection_name,
            embedding_function=embedding_model,
            persist_directory=str(store_path),
        )
        stored_count = existing_db._collection.count()
        if stored_count != expected_manifest["chunk_count"]:
            return False
        if stored_count > 0:
            stored_ids = existing_db._collection.get(include=[])["ids"]
            if set(stored_ids) != set(expected_manifest["chunk_ids"]):
                return False
        return True
    except Exception:
        return False
    finally:
        _release_chroma_handles(existing_db)
        del existing_db
        gc.collect()


def build_vector_store(
    chunks=None,
    persist_directory: Path | str | None = None,
    embedding_model=None,
    collection_name: str = COLLECTION_NAME,
    chunk_size: int = DEFAULT_CHUNK_SIZE,
    chunk_overlap: int = DEFAULT_CHUNK_OVERLAP,
    force_rebuild: bool = False,
):
    """Safely create or update the ChromaDB vector store via staging and atomic swap.

    Preserves any existing working index until the new staging index is built and verified.
    """
    target_path = Path(persist_directory) if persist_directory is not None else VECTOR_STORE_PATH
    target_path.parent.mkdir(parents=True, exist_ok=True)

    if chunks is None:
        print("Loading HR policy chunks...")
        chunks = split_hr_documents(chunk_size=chunk_size, chunk_overlap=chunk_overlap)
        print(f"Total chunks: {len(chunks)}")

    if not chunks:
        raise ValueError("Cannot build vector store from an empty chunk list.")

    if embedding_model is None:
        print("\nLoading embedding model...")
        embedding_model = get_embedding_model()

    expected_manifest = compute_index_manifest(
        chunks,
        chunk_size=chunk_size,
        chunk_overlap=chunk_overlap,
    )

    if not force_rebuild and _is_index_up_to_date(target_path, expected_manifest, collection_name, embedding_model):
        print(f"\nChromaDB vector store is already up to date at: {target_path}")
        return Chroma(
            collection_name=collection_name,
            embedding_function=embedding_model,
            persist_directory=str(target_path),
        )

    suffix = uuid.uuid4().hex[:8]
    staging_path = target_path.parent / f".{target_path.name}_staging_{suffix}"
    backup_path = target_path.parent / f".{target_path.name}_backup_{suffix}"

    chunk_ids = [
        str(chunk.metadata.get("chunk_id") or f"chunk_{idx}")
        for idx, chunk in enumerate(chunks)
    ]

    try:
        print("\nCreating ChromaDB vector store in staging directory...")
        staged_db = Chroma.from_documents(
            documents=chunks,
            embedding=embedding_model,
            ids=chunk_ids,
            collection_name=collection_name,
            persist_directory=str(staging_path),
        )

        # Verify staging integrity before touching the live index
        if staged_db._collection.count() != len(chunks):
            raise RuntimeError(
                f"Staging index count mismatch: expected {len(chunks)}, got {staged_db._collection.count()}"
            )

        (staging_path / MANIFEST_FILENAME).write_text(
            json.dumps(expected_manifest, indent=2),
            encoding="utf-8",
        )

        # Release SQLite/Chroma handles in staging before moving directories on Windows
        _release_chroma_handles(staged_db)
        del staged_db
        gc.collect()

        # Swap existing -> backup, staging -> target, then delete backup
        if target_path.exists():
            shutil.move(str(target_path), str(backup_path))

        try:
            shutil.move(str(staging_path), str(target_path))
        except Exception:
            if backup_path.exists() and not target_path.exists():
                shutil.move(str(backup_path), str(target_path))
            raise

        if backup_path.exists():
            shutil.rmtree(backup_path, ignore_errors=True)

        print("\nChromaDB vector store created successfully!")
        print(f"Saved at: {target_path}")

        return Chroma(
            collection_name=collection_name,
            embedding_function=embedding_model,
            persist_directory=str(target_path),
        )

    except Exception:
        if staging_path.exists():
            shutil.rmtree(staging_path, ignore_errors=True)
        raise


def load_vector_store(
    persist_directory: Path | str | None = None,
    embedding_model=None,
    collection_name: str = COLLECTION_NAME,
    auto_sync: bool = True,
    chunk_size: int = DEFAULT_CHUNK_SIZE,
    chunk_overlap: int = DEFAULT_CHUNK_OVERLAP,
):
    """Load the saved ChromaDB vector database, safely syncing if chunks or config changed."""
    target_path = Path(persist_directory) if persist_directory is not None else VECTOR_STORE_PATH

    if embedding_model is None:
        embedding_model = get_embedding_model()

    if auto_sync and persist_directory is None:
        chunks = split_hr_documents(chunk_size=chunk_size, chunk_overlap=chunk_overlap)
        expected_manifest = compute_index_manifest(
            chunks,
            chunk_size=chunk_size,
            chunk_overlap=chunk_overlap,
        )
        if not _is_index_up_to_date(target_path, expected_manifest, collection_name, embedding_model):
            return build_vector_store(
                chunks=chunks,
                persist_directory=target_path,
                embedding_model=embedding_model,
                collection_name=collection_name,
                chunk_size=chunk_size,
                chunk_overlap=chunk_overlap,
            )

    return Chroma(
        collection_name=collection_name,
        embedding_function=embedding_model,
        persist_directory=str(target_path),
    )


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
