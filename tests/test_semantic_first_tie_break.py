import hashlib
import shutil
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from langchain_classic.retrievers import EnsembleRetriever
from langchain_core.documents import Document
from langchain_core.embeddings import Embeddings
from langchain_core.retrievers import BaseRetriever

from basic_rag.text_splitter import split_hr_documents
from basic_rag.vector_store import _release_chroma_handles, build_vector_store
from hybrid_rag.bm25_retriever import get_bm25_retriever
from hybrid_rag.hybrid_retriever import get_hybrid_retriever


class DeterministicTestEmbeddings(Embeddings):
    """Lightweight deterministic embeddings for offline ChromaDB unit tests."""

    def _embed(self, text: str) -> list[float]:
        vec = [0.0] * 16
        for word in text.lower().split():
            idx = int(hashlib.md5(word.encode("utf-8")).hexdigest(), 16) % 16
            vec[idx] += 1.0
        norm = sum(v * v for v in vec) ** 0.5
        return [v / norm for v in vec] if norm > 0 else [1.0] + [0.0] * 15

    def embed_documents(self, texts: list[str]) -> list[list[float]]:
        return [self._embed(t) for t in texts]

    def embed_query(self, text: str) -> list[float]:
        return self._embed(text)


class StaticListRetriever(BaseRetriever):
    """Minimal deterministic retriever returning preselected Document objects."""

    docs: list[Document]

    def _get_relevant_documents(self, query: str, *, run_manager) -> list[Document]:
        return list(self.docs)


def _find_chunk(chunks: list[Document], source_name: str, section_id: str) -> Document:
    for doc in chunks:
        if (
            doc.metadata.get("source_name") == source_name
            and doc.metadata.get("section_id") == section_id
        ):
            return doc
    raise KeyError(f"Chunk not found: {source_name} sec={section_id}")


class TestSemanticFirstTieBreak(unittest.TestCase):
    def test_get_hybrid_retriever_orders_semantic_before_bm25_with_aligned_weights(self):
        sem_ret = StaticListRetriever(docs=[])
        bm25_ret = StaticListRetriever(docs=[])

        class _FakeStore:
            def __init__(self):
                self.received_kwargs = None

            def as_retriever(self, **kwargs):
                self.received_kwargs = kwargs
                return sem_ret

        fake_store = _FakeStore()
        with (
            patch("hybrid_rag.hybrid_retriever.load_vector_store", return_value=fake_store),
            patch("hybrid_rag.hybrid_retriever.get_bm25_retriever", return_value=bm25_ret) as mock_bm25,
        ):
            hybrid = get_hybrid_retriever(k=3, bm25_weight=0.45, semantic_weight=0.55)

        self.assertIsInstance(hybrid, EnsembleRetriever)
        self.assertIs(hybrid.retrievers[0], sem_ret)
        self.assertIs(hybrid.retrievers[1], bm25_ret)
        self.assertEqual(hybrid.weights, [0.55, 0.45])
        self.assertEqual(fake_store.received_kwargs, {"search_kwargs": {"k": 3}})
        mock_bm25.assert_called_once_with(k=3)

    def test_q9_semantic_first_breaks_equal_rrf_tie_deterministically(self):
        chunks = split_hr_documents()
        bm25_ret = get_bm25_retriever(k=3, documents=chunks)
        sem_docs = [
            _find_chunk(chunks, "Code_of_Conduct.txt", "3"),
            _find_chunk(chunks, "Work_From_Home_Policy.txt", "5"),
            _find_chunk(chunks, "Code_of_Conduct.txt", "4"),
        ]
        sem_ret = StaticListRetriever(docs=sem_docs)

        class _FakeStore:
            def as_retriever(self, **kwargs):
                return sem_ret

        with (
            patch("hybrid_rag.hybrid_retriever.load_vector_store", return_value=_FakeStore()),
            patch("hybrid_rag.hybrid_retriever.get_bm25_retriever", return_value=bm25_ret),
        ):
            semantic_first = get_hybrid_retriever(k=3, bm25_weight=0.5, semantic_weight=0.5)

        bm25_first = EnsembleRetriever(retrievers=[bm25_ret, sem_ret], weights=[0.5, 0.5])

        q9 = "Are employees allowed to share company credentials or disclose confidential data?"
        bm25_first_top3 = [
            (d.metadata["source_name"], d.metadata["section_id"], d.metadata["section_title"])
            for d in bm25_first.invoke(q9)[:3]
        ]
        self.assertEqual(
            bm25_first_top3[2],
            ("Code_of_Conduct.txt", "5", "CONFLICT OF INTEREST"),
        )

        # Semantic-first ordering breaks the exact rank-3 RRF tie stably across repeated runs
        runs = [
            [
                (d.metadata["source_name"], d.metadata["section_id"], d.metadata["section_title"])
                for d in semantic_first.invoke(q9)[:3]
            ]
            for _ in range(3)
        ]
        self.assertEqual(runs[0], runs[1])
        self.assertEqual(runs[1], runs[2])
        self.assertEqual(
            runs[0],
            [
                ("Code_of_Conduct.txt", "3", "CONFIDENTIALITY"),
                ("Work_From_Home_Policy.txt", "5", "DATA SECURITY"),
                ("Code_of_Conduct.txt", "4", "INFORMATION SECURITY"),
            ],
        )

    def test_q10_employee_categories_retained_in_top_3(self):
        chunks = split_hr_documents()
        bm25_ret = get_bm25_retriever(k=3, documents=chunks)
        sem_docs = [
            _find_chunk(chunks, "Employee_Handbook.txt", "1"),
            _find_chunk(chunks, "Employee_Benefits.txt", "1"),
            _find_chunk(chunks, "Work_From_Home_Policy.txt", "1"),
        ]
        sem_ret = StaticListRetriever(docs=sem_docs)

        class _FakeStore:
            def as_retriever(self, **kwargs):
                return sem_ret

        with (
            patch("hybrid_rag.hybrid_retriever.load_vector_store", return_value=_FakeStore()),
            patch("hybrid_rag.hybrid_retriever.get_bm25_retriever", return_value=bm25_ret),
        ):
            semantic_first = get_hybrid_retriever(k=3, bm25_weight=0.5, semantic_weight=0.5)

        q10 = "What employee categories does TechNova Solutions employ and how many employees does it have?"
        top3 = semantic_first.invoke(q10)[:3]
        section_ids = {(d.metadata["source_name"], d.metadata["section_id"]) for d in top3}
        self.assertIn(("Employee_Handbook.txt", "1"), section_ids)
        self.assertIn(("Employee_Handbook.txt", "2"), section_ids)

    def test_basic_rag_unaffected_and_hybrid_metadata_top_k_preserved(self):
        emb = DeterministicTestEmbeddings()
        temp_dir = Path(tempfile.mkdtemp(prefix="sem_first_test_"))
        store_dir = temp_dir / "chroma_db"
        chunks = split_hr_documents()
        db = None
        try:
            db = build_vector_store(
                chunks=chunks,
                persist_directory=store_dir,
                embedding_model=emb,
                collection_name="test_sem_first",
            )
            basic_retriever = db.as_retriever(search_kwargs={"k": 3})
            basic_docs = basic_retriever.invoke("confidential data credentials")
            self.assertEqual(len(basic_docs), 3)

            with patch("hybrid_rag.hybrid_retriever.load_vector_store", return_value=db):
                hybrid_retriever = get_hybrid_retriever(k=3)

            self.assertEqual(hybrid_retriever.weights, [0.5, 0.5])
            hybrid_top3 = hybrid_retriever.invoke("confidential data credentials")[:3]
            self.assertEqual(len(hybrid_top3), 3)
            for doc in hybrid_top3:
                for key in ("source", "source_name", "section_id", "section_title", "chunk_id"):
                    self.assertIn(key, doc.metadata)
        finally:
            _release_chroma_handles(db)
            shutil.rmtree(temp_dir, ignore_errors=True)


if __name__ == "__main__":
    unittest.main()
