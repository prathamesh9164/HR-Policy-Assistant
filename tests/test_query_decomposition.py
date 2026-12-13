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
from hybrid_rag.query_decomposer import (
    DecomposingHybridRetriever,
    decompose_query,
    merge_decomposed_results,
)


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


class StaticMappingRetriever(BaseRetriever):
    """Deterministic stub retriever mapping query text to Document lists."""

    mapping: dict[str, list[Document]]

    def _get_relevant_documents(self, query: str, *, run_manager) -> list[Document]:
        return list(self.mapping.get(query, []))


def _make_doc(source_name: str, section_id: str, section_title: str, body: str) -> Document:
    content = f"{section_id}. {section_title}\n\n{body}"
    return Document(
        page_content=content,
        metadata={
            "source": f"B:/HR-Policy-Assistant/data/{source_name}",
            "source_name": source_name,
            "section_id": section_id,
            "section_title": section_title,
            "chunk_id": f"{source_name}::sec_{section_id}::0",
        },
    )


class TestQueryDecomposition(unittest.TestCase):
    def test_simple_and_noun_phrase_queries_not_split(self):
        simple_queries = [
            "How many casual leave days can an employee take annually?",
            "What is the annual learning and certification allowance?",
            "What is the standard hybrid working schedule for office and remote days?",
            "What is TechNova Solutions' international travel allowance or relocation bonus policy?",
            "Are employees allowed to share company credentials or disclose confidential data?",
        ]
        for query in simple_queries:
            self.assertEqual(decompose_query(query), [query])

    def test_compound_clauses_split_and_resolve_pronouns(self):
        q_wh = "What are TechNova Solutions' standard working days and hours, and what is required for overtime?"
        self.assertEqual(
            decompose_query(q_wh),
            [
                "What are TechNova Solutions' standard working days and hours?",
                "what is required for overtime?",
            ],
        )

        q_pronoun = "What employee categories does TechNova Solutions employ and how many employees does it have?"
        self.assertEqual(
            decompose_query(q_pronoun),
            [
                "What employee categories does TechNova Solutions employ?",
                "how many employees does TechNova Solutions have?",
            ],
        )

        q_prep_wh = "What is the grace period for late arrival and after what time is an employee marked late?"
        self.assertEqual(
            decompose_query(q_prep_wh),
            [
                "What is the grace period for late arrival?",
                "after what time is an employee marked late?",
            ],
        )

    def test_empty_malformed_and_short_queries_handled_safely(self):
        self.assertEqual(decompose_query(""), [])
        self.assertEqual(decompose_query("   "), [])
        self.assertEqual(decompose_query(None), [])
        self.assertEqual(decompose_query("overtime?"), ["overtime?"])
        # Overly short tail fragment ("and why?") must not produce a tiny fragment subquery
        self.assertEqual(
            decompose_query("What is the probation policy, and why?"),
            ["What is the probation policy, and why?"],
        )

    def test_merge_top1_seed_plus_original_order_and_deduplication(self):
        d_hours = _make_doc("Attendance_Policy.txt", "1", "STANDARD WORKING HOURS", "9 AM to 6 PM")
        d_overview = _make_doc("Employee_Handbook.txt", "1", "ORGANIZATION OVERVIEW", "500 employees")
        d_overtime = _make_doc("Attendance_Policy.txt", "5", "OVERTIME", "Prior approval required")
        d_wfh = _make_doc("Work_From_Home_Policy.txt", "1", "HYBRID WORKING ARRANGEMENT", "3 office, 2 remote")
        d_dup_hours = _make_doc("Attendance_Policy.txt", "1", "STANDARD WORKING HOURS", "9 AM to 6 PM")

        merged = merge_decomposed_results(
            subquery_results=[[d_hours, d_overview], [d_overtime, d_dup_hours]],
            original_results=[d_dup_hours, d_overview, d_wfh],
            top_k=3,
        )
        self.assertEqual(len(merged), 3)
        self.assertEqual(
            [d.metadata["section_title"] for d in merged],
            ["STANDARD WORKING HOURS", "OVERTIME", "ORGANIZATION OVERVIEW"],
        )
        # Ensure original metadata survives intact
        for doc in merged:
            self.assertIn("source_name", doc.metadata)
            self.assertIn("section_id", doc.metadata)
            self.assertIn("chunk_id", doc.metadata)

    def test_merge_handles_empty_candidate_lists_safely(self):
        self.assertEqual(merge_decomposed_results([], [], top_k=3), [])
        self.assertEqual(merge_decomposed_results([[], []], [], top_k=3), [])

        d_cat = _make_doc("Employee_Handbook.txt", "2", "EMPLOYEE CATEGORIES", "Full-time and contractual")
        d_one = _make_doc("Employee_Handbook.txt", "1", "ORGANIZATION OVERVIEW", "500 employees")
        merged = merge_decomposed_results(
            subquery_results=[[d_one], [d_one]],
            original_results=[d_one, d_cat],
            top_k=3,
        )
        self.assertEqual([d.metadata["section_id"] for d in merged], ["1", "2"])

    def test_decomposing_retriever_empty_query_and_simple_vs_compound(self):
        d1 = _make_doc("Attendance_Policy.txt", "1", "STANDARD WORKING HOURS", "Monday to Friday")
        d2 = _make_doc("Attendance_Policy.txt", "5", "OVERTIME", "Prior approval")
        d3 = _make_doc("Employee_Handbook.txt", "1", "ORGANIZATION OVERVIEW", "TechNova 500 staff")

        q = "What are standard working hours, and what is required for overtime?"
        stub = StaticMappingRetriever(
            mapping={
                q: [d1, d3],
                "What are standard working hours?": [d1, d3],
                "what is required for overtime?": [d2],
                "Casual leave days?": [d1],
            }
        )
        ret = DecomposingHybridRetriever(base_retriever=stub, top_k=3)

        self.assertEqual(ret.invoke(""), [])
        self.assertEqual(ret.invoke("   "), [])
        self.assertEqual(ret.invoke("Casual leave days?"), [d1])
        compound_res = ret.invoke(q)
        self.assertEqual(
            [d.metadata["section_title"] for d in compound_res],
            ["STANDARD WORKING HOURS", "OVERTIME", "ORGANIZATION OVERVIEW"],
        )

    def test_optional_decompose_path_preserves_stage13_baseline_and_basic_rag(self):
        emb = DeterministicTestEmbeddings()
        temp_dir = Path(tempfile.mkdtemp(prefix="stage15_decomp_test_"))
        store_dir = temp_dir / "chroma_db"
        chunks = split_hr_documents()
        db = None
        try:
            db = build_vector_store(
                chunks=chunks,
                persist_directory=store_dir,
                embedding_model=emb,
                collection_name="test_stage15",
            )
            basic_retriever = db.as_retriever(search_kwargs={"k": 3})
            basic_docs = basic_retriever.invoke("What are standard working hours?")
            self.assertEqual(len(basic_docs), 3)

            with patch("hybrid_rag.hybrid_retriever.load_vector_store", return_value=db):
                baseline_ret = get_hybrid_retriever(k=3)
                decomposed_ret = get_hybrid_retriever(k=3, decompose=True)

            # Stage 13 default path must stay EnsembleRetriever with semantic-first [0.5, 0.5]
            self.assertIsInstance(baseline_ret, EnsembleRetriever)
            self.assertEqual(baseline_ret.weights, [0.5, 0.5])

            # Optional decomposed path uses that exact EnsembleRetriever underneath
            self.assertIsInstance(decomposed_ret, DecomposingHybridRetriever)
            self.assertIsInstance(decomposed_ret.base_retriever, EnsembleRetriever)

            # Verify decomposed retrieval over real temp Chroma + BM25 preserves top-k and metadata
            q11 = "What are TechNova Solutions' standard working days and hours, and what is required for overtime?"
            top3 = decomposed_ret.invoke(q11)
            self.assertEqual(len(top3), 3)
            for doc in top3:
                for key in ("source", "source_name", "section_id", "section_title", "chunk_id"):
                    self.assertIn(key, doc.metadata)
        finally:
            _release_chroma_handles(db)
            shutil.rmtree(temp_dir, ignore_errors=True)

    def test_q11_with_real_hr_chunks_and_exact_metadata_via_decomposed_path(self):
        chunks = split_hr_documents()
        bm25_d3 = get_bm25_retriever(k=3, documents=chunks)

        def _find(src_name: str, sec_id: str) -> Document:
            for d in chunks:
                if d.metadata.get("source_name") == src_name and d.metadata.get("section_id") == sec_id:
                    return d
            raise KeyError((src_name, sec_id))

        d_hours = _find("Attendance_Policy.txt", "1")
        d_org = _find("Employee_Handbook.txt", "1")
        d_wfh = _find("Work_From_Home_Policy.txt", "1")
        d_overtime = _find("Attendance_Policy.txt", "5")
        d_office_att = _find("Work_From_Home_Policy.txt", "6")
        d_resp = _find("Code_of_Conduct.txt", "7")

        q11 = "What are TechNova Solutions' standard working days and hours, and what is required for overtime?"
        sem_stub = StaticMappingRetriever(
            mapping={
                q11: [d_hours, d_org, d_wfh],
                "What are TechNova Solutions' standard working days and hours?": [d_hours, d_org, d_wfh],
                "what is required for overtime?": [d_overtime, d_office_att, d_resp],
            }
        )

        class _FakeStore:
            def as_retriever(self, **kwargs):
                return sem_stub

        with (
            patch("hybrid_rag.hybrid_retriever.load_vector_store", return_value=_FakeStore()),
            patch("hybrid_rag.hybrid_retriever.get_bm25_retriever", return_value=bm25_d3),
        ):
            decomposed_ret = get_hybrid_retriever(k=3, decompose=True)

        top3 = decomposed_ret.invoke(q11)
        self.assertEqual(
            [(d.metadata["source_name"], d.metadata["section_id"], d.metadata["section_title"]) for d in top3],
            [
                ("Attendance_Policy.txt", "1", "STANDARD WORKING HOURS"),
                ("Attendance_Policy.txt", "5", "OVERTIME"),
                ("Employee_Handbook.txt", "1", "ORGANIZATION OVERVIEW"),
            ],
        )


if __name__ == "__main__":
    unittest.main()
