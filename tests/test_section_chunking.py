import hashlib
import shutil
import tempfile
import unittest
from pathlib import Path

from langchain_classic.retrievers import EnsembleRetriever
from langchain_community.retrievers import BM25Retriever
from langchain_core.documents import Document
from langchain_core.embeddings import Embeddings

from basic_rag.text_splitter import split_documents, split_hr_documents
from basic_rag.vector_store import _release_chroma_handles, build_vector_store, load_vector_store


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


class TestSectionAwareChunking(unittest.TestCase):
    def test_numbered_headings_separated_cleanly(self):
        doc = Document(
            page_content=(
                "TECHNOVA SOLUTIONS\nATTENDANCE POLICY\n\n"
                "1. STANDARD WORKING HOURS\n\nMonday to Friday, 9:00 AM to 6:00 PM.\n\n"
                "2. OVERTIME\n\nOvertime requires prior approval from the reporting manager."
            ),
            metadata={"source": "B:/HR-Policy-Assistant/data/Attendance_Policy.txt"},
        )
        chunks = split_documents([doc], chunk_size=500, chunk_overlap=100)
        self.assertEqual(len(chunks), 2)
        self.assertEqual(chunks[0].metadata["section_id"], "1")
        self.assertEqual(chunks[0].metadata["section_title"], "STANDARD WORKING HOURS")
        self.assertIn("9:00 AM to 6:00 PM", chunks[0].page_content)
        self.assertNotIn("OVERTIME", chunks[0].page_content)

        self.assertEqual(chunks[1].metadata["section_id"], "2")
        self.assertEqual(chunks[1].metadata["section_title"], "OVERTIME")
        self.assertIn("prior approval", chunks[1].page_content)
        self.assertNotIn("STANDARD WORKING HOURS", chunks[1].page_content)

    def test_nested_sections_and_heading_only_parent_merged(self):
        doc = Document(
            page_content=(
                "1. LEAVE TYPES\n\n"
                "1.1 Casual Leave\n\nEmployees receive 12 casual leave days per year.\n\n"
                "1.2 Sick Leave\n\nEmployees receive 10 sick leave days per year.\n\n"
                "1.2.1 Extended Medical Absence\n\nMedical documents may be requested by HR."
            ),
            metadata={"source": "Leave_Policy.txt"},
        )
        chunks = split_documents([doc], chunk_size=500, chunk_overlap=100)
        # Heading-only parent "1. LEAVE TYPES" should merge into 1.1 rather than becoming an empty chunk
        self.assertEqual(len(chunks), 3)
        self.assertEqual([c.metadata["section_id"] for c in chunks], ["1.1", "1.2", "1.2.1"])
        self.assertIn("1. LEAVE TYPES", chunks[0].page_content)
        self.assertIn("12 casual leave days", chunks[0].page_content)
        self.assertIn("10 sick leave days", chunks[1].page_content)
        self.assertIn("Medical documents", chunks[2].page_content)

    def test_document_without_headings_uses_recursive_fallback(self):
        plain_text = " ".join(["This policy applies to all staff members."] * 30)
        doc = Document(page_content=plain_text, metadata={"source": "General_Notice.txt"})
        chunks = split_documents([doc], chunk_size=300, chunk_overlap=50)
        self.assertGreater(len(chunks), 1)
        for idx, chunk in enumerate(chunks):
            self.assertLessEqual(len(chunk.page_content), 300)
            self.assertEqual(chunk.metadata["section_id"], "general")
            self.assertEqual(chunk.metadata["section_title"], "General")
            self.assertEqual(chunk.metadata["chunk_index"], idx)

    def test_long_section_exceeding_chunk_size_preserves_section_identity(self):
        long_body = "\n\n".join(
            f"Paragraph {i}: Employees must submit expense claims with valid bills and manager sign-off."
            for i in range(1, 12)
        )
        doc = Document(
            page_content=f"3. EXPENSE REIMBURSEMENT\n\n{long_body}",
            metadata={"source": "Employee_Benefits.txt"},
        )
        chunks = split_documents([doc], chunk_size=320, chunk_overlap=60)
        self.assertGreater(len(chunks), 2)
        for chunk in chunks:
            self.assertLessEqual(len(chunk.page_content), 320)
            self.assertTrue(chunk.page_content.startswith("3. EXPENSE REIMBURSEMENT"))
            self.assertEqual(chunk.metadata["section_id"], "3")
            self.assertEqual(chunk.metadata["section_title"], "EXPENSE REIMBURSEMENT")

    def test_empty_and_heading_only_documents_produce_no_bad_chunks(self):
        empty_doc = Document(page_content="   \n\n  ", metadata={"source": "Empty.txt"})
        heading_only_doc = Document(
            page_content="1. FIRST HEADING\n\n2. SECOND HEADING",
            metadata={"source": "Headings_Only.txt"},
        )
        self.assertEqual(split_documents([empty_doc]), [])
        self.assertEqual(split_documents([heading_only_doc]), [])

    def test_trailing_heading_fragment_not_orphaned(self):
        doc = Document(
            page_content=(
                "1. WORKING HOURS\n\nHours are 9:00 AM to 6:00 PM.\n\n"
                "2. RESERVED SECTION"
            ),
            metadata={"source": "Policy.txt"},
        )
        chunks = split_documents([doc], chunk_size=500, chunk_overlap=50)
        self.assertEqual(len(chunks), 1)
        self.assertIn("9:00 AM to 6:00 PM", chunks[0].page_content)

    def test_metadata_preservation_page_number_and_stable_ids(self):
        doc_with_page = Document(
            page_content="1. TRAVEL\n\nTravel requires approval.",
            metadata={"source": "B:/HR-Policy-Assistant/data/Travel_Policy.pdf", "page": 2},
        )
        chunks_a = split_documents([doc_with_page])
        chunks_b = split_documents([doc_with_page])

        self.assertEqual(len(chunks_a), 1)
        meta = chunks_a[0].metadata
        required_keys = {
            "source",
            "source_name",
            "doc_id",
            "document_category",
            "section_title",
            "section_id",
            "chunk_id",
            "chunk_index",
            "page_number",
        }
        self.assertTrue(required_keys.issubset(meta.keys()))
        self.assertEqual(meta["source_name"], "Travel_Policy.pdf")
        self.assertEqual(meta["document_category"], "Travel Policy")
        self.assertEqual(meta["page_number"], 3)
        self.assertEqual(meta["chunk_id"], chunks_b[0].metadata["chunk_id"])

        for val in meta.values():
            self.assertIsInstance(val, (str, int, float, bool))

    def test_no_lost_text_and_no_unnecessary_duplication_on_hr_dataset(self):
        chunks = split_hr_documents()
        self.assertGreater(len(chunks), 6)

        # Every expected key sentence across all 6 docs must appear intact
        combined = "\n".join(c.page_content for c in chunks)
        for expected in (
            "12 casual leave days per calendar year",
            "15-minute grace period",
            "Overtime work requires prior approval from the\nreporting manager.",
            "Attendance discrepancies should be reported to HR.",
            "up to INR 5,00,000",
            "INR 10,000",
            "approximately 500 employees",
            "Company credentials must not be shared.",
            "three office\nworking days and two remote working days per week",
        ):
            self.assertIn(expected, combined)

        # Ensure exact chunk texts and IDs are unique (no duplicate chunks)
        chunk_ids = [c.metadata["chunk_id"] for c in chunks]
        self.assertEqual(len(chunk_ids), len(set(chunk_ids)))

        # Intro prose before first numbered section must not be dropped
        intro_doc = Document(
            page_content=(
                "This introductory policy paragraph explains eligibility across all teams.\n\n"
                "1. SCOPE\n\nApplies to full-time staff."
            ),
            metadata={"source": "Intro_Policy.txt"},
        )
        intro_chunks = split_documents([intro_doc])
        self.assertEqual(len(intro_chunks), 2)
        self.assertIn("introductory policy paragraph", intro_chunks[0].page_content)
        self.assertEqual(intro_chunks[0].metadata["section_id"], "intro")

    def test_basic_and_hybrid_rag_compatibility_and_safe_chromadb_reindexing(self):
        emb = DeterministicTestEmbeddings()
        temp_dir = Path(tempfile.mkdtemp(prefix="chroma_test_"))
        store_dir = temp_dir / "chroma_db"

        docs_v1 = [
            Document(
                page_content=(
                    "TECHNOVA SOLUTIONS\nATTENDANCE POLICY\n\n"
                    "1. STANDARD WORKING HOURS\n\nMonday to Friday, 9:00 AM to 6:00 PM.\n\n"
                    "2. OVERTIME\n\nOvertime requires prior manager approval."
                ),
                metadata={"source": "Attendance_Policy.txt"},
            ),
            Document(
                page_content="1. CASUAL LEAVE\n\nEmployees receive 12 casual leave days per year.",
                metadata={"source": "Leave_Policy.txt"},
            ),
        ]
        chunks_v1 = split_documents(docs_v1)

        db1 = None
        db2 = None
        db3 = None
        try:
            # 1. Initial build
            db1 = build_vector_store(
                chunks=chunks_v1,
                persist_directory=store_dir,
                embedding_model=emb,
                collection_name="test_hr",
            )
            self.assertEqual(db1._collection.count(), len(chunks_v1))

            # Basic RAG compatibility
            basic_res = db1.as_retriever(search_kwargs={"k": 2}).invoke("Overtime prior manager approval")
            self.assertGreaterEqual(len(basic_res), 1)

            # Hybrid RAG compatibility
            bm25 = BM25Retriever.from_documents(chunks_v1)
            bm25.k = 2
            hybrid = EnsembleRetriever(retrievers=[bm25, db1.as_retriever(search_kwargs={"k": 2})], weights=[0.5, 0.5])
            hyb_res = hybrid.invoke("Overtime manager approval")
            self.assertGreaterEqual(len(hyb_res), 1)
            _release_chroma_handles(db1)
            db1 = None

            # 2. Repeated ingestion of identical chunks must not create duplicates
            db2 = build_vector_store(
                chunks=chunks_v1,
                persist_directory=store_dir,
                embedding_model=emb,
                collection_name="test_hr",
            )
            self.assertEqual(db2._collection.count(), len(chunks_v1))
            _release_chroma_handles(db2)
            db2 = None

            # 3. Deletion/modification: remove Leave_Policy.txt, ensure stale Leave_Policy chunks are gone
            docs_v2 = [
                Document(
                    page_content=(
                        "TECHNOVA SOLUTIONS\nATTENDANCE POLICY\n\n"
                        "1. STANDARD WORKING HOURS\n\nMonday to Friday, 9:00 AM to 6:00 PM."
                    ),
                    metadata={"source": "Attendance_Policy.txt"},
                ),
            ]
            chunks_v2 = split_documents(docs_v2)
            db3 = build_vector_store(
                chunks=chunks_v2,
                persist_directory=store_dir,
                embedding_model=emb,
                collection_name="test_hr",
            )
            self.assertEqual(db3._collection.count(), len(chunks_v2))
            stored = db3._collection.get(include=["metadatas"])
            stored_sources = [m["source_name"] for m in stored["metadatas"]]
            self.assertNotIn("Leave_Policy.txt", stored_sources)
            _release_chroma_handles(db3)
            db3 = None

            # 4. Safe failure recovery: failing embedding model preserves existing usable index!
            class BrokenEmbeddings(Embeddings):
                def embed_documents(self, texts):
                    raise RuntimeError("Simulated embedding failure")

                def embed_query(self, text):
                    raise RuntimeError("Simulated embedding failure")

            with self.assertRaises(RuntimeError):
                build_vector_store(
                    chunks=chunks_v1,
                    persist_directory=store_dir,
                    embedding_model=BrokenEmbeddings(),
                    collection_name="test_hr",
                    force_rebuild=True,
                )

            # Verify existing index on disk remained intact after failed rebuild and remains queryable across reloads
            reloaded_a = load_vector_store(
                persist_directory=store_dir,
                embedding_model=emb,
                collection_name="test_hr",
                auto_sync=False,
            )
            reloaded_b = build_vector_store(
                chunks=chunks_v2,
                persist_directory=store_dir,
                embedding_model=emb,
                collection_name="test_hr",
            )
            self.assertEqual(reloaded_a._collection.count(), len(chunks_v2))
            self.assertGreaterEqual(len(reloaded_a.similarity_search("working hours", k=1)), 1)
            self.assertGreaterEqual(len(reloaded_b.similarity_search("working hours", k=1)), 1)
            _release_chroma_handles(reloaded_a)
            _release_chroma_handles(reloaded_b)
        finally:
            _release_chroma_handles(db1)
            _release_chroma_handles(db2)
            _release_chroma_handles(db3)
            shutil.rmtree(temp_dir, ignore_errors=True)


if __name__ == "__main__":
    unittest.main()
