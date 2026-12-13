import hashlib
import shutil
import tempfile
import unittest
from pathlib import Path

from langchain_classic.retrievers import EnsembleRetriever
from langchain_core.documents import Document
from langchain_core.embeddings import Embeddings

from basic_rag.text_splitter import split_documents, split_hr_documents
from basic_rag.vector_store import _release_chroma_handles, build_vector_store
from hybrid_rag.bm25_retriever import get_bm25_retriever, normalize_bm25_tokens


class DeterministicTestEmbeddings(Embeddings):
    """Lightweight deterministic embeddings for offline Basic/Hybrid tests."""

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


class TestBM25Normalization(unittest.TestCase):
    def test_normalization_preserves_numbers_and_strips_punctuation(self):
        tokens = normalize_bm25_tokens(
            "What are TechNova Solutions' 9:15 AM hours, INR 5,00,000, 15-minute grace, and overtime?"
        )
        self.assertIn("technova", tokens)
        self.assertIn("solutions", tokens)
        self.assertIn("9:15", tokens)
        self.assertIn("5,00,000", tokens)
        self.assertIn("15", tokens)
        self.assertIn("minute", tokens)
        self.assertIn("hours", tokens)
        self.assertIn("overtime", tokens)
        self.assertNotIn("overtime?", tokens)
        self.assertNotIn("hours,", tokens)

    def test_case_and_punctuation_insensitive_matching_on_overtime(self):
        chunks = split_hr_documents()
        retriever = get_bm25_retriever(k=3, documents=chunks)

        # Focused query with uppercase/lowercase/punctuation variations must retrieve 5. OVERTIME #1
        for query in ("overtime?", "OVERTIME!", "What is required for overtime?"):
            results = retriever.invoke(query)
            self.assertGreaterEqual(len(results), 1)
            self.assertEqual(results[0].metadata["section_title"], "OVERTIME")
            self.assertEqual(results[0].metadata["source_name"], "Attendance_Policy.txt")

        # Original chunk content and metadata must remain completely unaltered
        overtime_doc = retriever.invoke("overtime?")[0]
        self.assertTrue(overtime_doc.page_content.startswith("5. OVERTIME"))
        self.assertEqual(overtime_doc.metadata["section_id"], "5")

    def test_numbered_policy_headings_match_cleanly(self):
        docs = [
            Document(
                page_content=(
                    "1. CASUAL LEAVE\n\nEligible employees receive 12 casual leave days.\n\n"
                    "2. GRACE PERIOD\n\nThe organization provides a 15-minute grace period after 9:15 AM.\n\n"
                    "3. OVERTIME\n\nOvertime work requires prior approval from the reporting manager."
                ),
                metadata={"source": "Policy.txt"},
            )
        ]
        chunks = split_documents(docs)
        retriever = get_bm25_retriever(k=3, documents=chunks)

        res_grace = retriever.invoke("15 minute grace period?")
        self.assertEqual(res_grace[0].metadata["section_id"], "2")
        self.assertEqual(res_grace[0].metadata["section_title"], "GRACE PERIOD")

        res_casual = retriever.invoke("casual leave!")
        self.assertEqual(res_casual[0].metadata["section_id"], "1")

        res_overtime = retriever.invoke("3. OVERTIME approval")
        self.assertEqual(res_overtime[0].metadata["section_id"], "3")

    def test_existing_bm25_grace_period_behavior_preserved(self):
        retriever = get_bm25_retriever(k=3)
        results = retriever.invoke("What is the 15-minute grace period?")
        self.assertEqual(len(results), 3)
        self.assertEqual(results[0].metadata["source_name"], "Attendance_Policy.txt")
        self.assertEqual(results[0].metadata["section_title"], "GRACE PERIOD")

    def test_empty_and_malformed_queries_handled_safely(self):
        retriever = get_bm25_retriever(k=3)
        self.assertEqual(normalize_bm25_tokens(""), [])
        self.assertEqual(normalize_bm25_tokens("   ??? --- !!!   "), [])
        self.assertEqual(normalize_bm25_tokens(None), [])

        for bad_query in ("", "   ", "???!!!"):
            res = retriever.invoke(bad_query)
            self.assertIsInstance(res, list)
            self.assertEqual(len(res), 3)

    def test_basic_rag_unaffected_and_hybrid_metadata_preserved(self):
        emb = DeterministicTestEmbeddings()
        temp_dir = Path(tempfile.mkdtemp(prefix="bm25_hybrid_test_"))
        store_dir = temp_dir / "chroma_db"
        chunks = split_hr_documents()
        db = None
        try:
            db = build_vector_store(
                chunks=chunks,
                persist_directory=store_dir,
                embedding_model=emb,
                collection_name="test_bm25_hybrid",
            )
            basic_retriever = db.as_retriever(search_kwargs={"k": 3})
            basic_docs = basic_retriever.invoke("overtime?")
            self.assertEqual(len(basic_docs), 3)

            bm25_retriever = get_bm25_retriever(k=3, documents=chunks)
            hybrid_retriever = EnsembleRetriever(
                retrievers=[bm25_retriever, basic_retriever],
                weights=[0.5, 0.5],
            )
            hybrid_docs = hybrid_retriever.invoke("overtime?")
            self.assertGreaterEqual(len(hybrid_docs), 1)
            self.assertEqual(hybrid_docs[0].metadata["section_title"], "OVERTIME")
            for doc in hybrid_docs:
                for key in ("source", "source_name", "section_id", "section_title", "chunk_id"):
                    self.assertIn(key, doc.metadata)
        finally:
            _release_chroma_handles(db)
            shutil.rmtree(temp_dir, ignore_errors=True)


if __name__ == "__main__":
    unittest.main()
