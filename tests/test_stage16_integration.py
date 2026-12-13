import importlib
import json
import os
import shutil
import sys
import tempfile
import types
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import call, patch

from langchain_classic.retrievers import EnsembleRetriever
from langchain_core.documents import Document
from langchain_core.retrievers import BaseRetriever

from basic_rag.text_splitter import split_hr_documents
from hybrid_rag.bm25_retriever import get_bm25_retriever
from hybrid_rag.hybrid_retriever import get_hybrid_retriever
from hybrid_rag.query_decomposer import DecomposingHybridRetriever


class _MappingRetriever(BaseRetriever):
    mapping: dict[str, list[Document]]

    def _get_relevant_documents(self, query: str, *, run_manager) -> list[Document]:
        return list(self.mapping.get(query, []))


def _find_chunk(chunks: list[Document], source_name: str, section_id: str) -> Document:
    for doc in chunks:
        if (
            doc.metadata.get("source_name") == source_name
            and doc.metadata.get("section_id") == section_id
        ):
            return doc
    raise KeyError((source_name, section_id))


def _make_dummy_streamlit():
    class _Ctx:
        def __enter__(self):
            return self

        def __exit__(self, *args):
            return False

    class _SessionState(dict):
        def __getattr__(self, item):
            return self.get(item)

        def __setattr__(self, key, value):
            self[key] = value

    dummy_st = types.ModuleType("streamlit")
    dummy_st.session_state = _SessionState()
    dummy_st.secrets = {}
    dummy_st.cache_resource = lambda **kwargs: (lambda fn: fn)
    dummy_st.set_page_config = lambda **kwargs: None
    dummy_st.title = lambda *a, **k: None
    dummy_st.caption = lambda *a, **k: None
    dummy_st.sidebar = _Ctx()
    dummy_st.header = lambda *a, **k: None
    dummy_st.radio = lambda *a, **k: "Hybrid RAG (BM25 + ChromaDB)"
    dummy_st.checkbox = lambda *a, **k: False
    dummy_st.button = lambda *a, **k: False
    dummy_st.divider = lambda *a, **k: None
    dummy_st.subheader = lambda *a, **k: None
    dummy_st.error = lambda *a, **k: None
    dummy_st.warning = lambda *a, **k: None
    dummy_st.stop = lambda: None
    dummy_st.chat_input = lambda *a, **k: None
    dummy_st.chat_message = lambda *a, **k: _Ctx()
    dummy_st.expander = lambda *a, **k: _Ctx()
    dummy_st.spinner = lambda *a, **k: _Ctx()
    dummy_st.write = lambda *a, **k: None
    dummy_st.markdown = lambda *a, **k: None
    dummy_st.rerun = lambda: None
    return dummy_st


class TestStage16Integration(unittest.TestCase):
    def test_app_load_retrievers_uses_decomposed_hybrid_and_keeps_basic_rag_intact(self):
        dummy_st = _make_dummy_streamlit()
        basic_sentinel = object()
        hybrid_sentinel = object()

        class _FakeStore:
            def __init__(self):
                self.as_retriever_kwargs = None

            def as_retriever(self, **kwargs):
                self.as_retriever_kwargs = kwargs
                return basic_sentinel

        fake_store = _FakeStore()
        with (
            patch.dict(sys.modules, {"streamlit": dummy_st}),
            patch.dict(os.environ, {"GROQ_API_KEY": os.environ.get("GROQ_API_KEY") or "test-key"}),
            patch("basic_rag.vector_store.load_vector_store", return_value=fake_store),
            patch("hybrid_rag.hybrid_retriever.get_hybrid_retriever", return_value=hybrid_sentinel) as mock_get_hybrid,
        ):
            sys.modules.pop("app", None)
            app_mod = importlib.import_module("app")
            with patch.object(app_mod, "VECTOR_STORE_PATH", Path(__file__)):
                basic_ret, hybrid_default = app_mod.load_retrievers()
                _, hybrid_decomp = app_mod.load_retrievers(decompose=True)

        self.assertIs(basic_ret, basic_sentinel)
        self.assertIs(hybrid_default, hybrid_sentinel)
        self.assertIs(hybrid_decomp, hybrid_sentinel)
        self.assertEqual(fake_store.as_retriever_kwargs, {"search_kwargs": {"k": 3}})
        self.assertEqual(
            mock_get_hybrid.call_args_list,
            [
                call(k=3, decompose=False),
                call(k=3, decompose=True),
            ],
        )

    def test_hybrid_rag_chain_enables_decomposition_and_allows_fallback(self):
        with patch.dict(os.environ, {"GROQ_API_KEY": os.environ.get("GROQ_API_KEY") or "test-key"}):
            import hybrid_rag.hybrid_rag_chain as hybrid_chain_mod

        chunks = split_hr_documents()
        doc_hours = _find_chunk(chunks, "Attendance_Policy.txt", "1")
        doc_overtime = _find_chunk(chunks, "Attendance_Policy.txt", "5")
        doc_org = _find_chunk(chunks, "Employee_Handbook.txt", "1")
        stub_ret = _MappingRetriever(mapping={
            "What are standard working hours, and what is required for overtime?": [doc_hours, doc_overtime, doc_org]
        })

        with (
            patch.object(hybrid_chain_mod, "get_hybrid_retriever", return_value=stub_ret) as mock_get,
            patch.object(hybrid_chain_mod, "rag_chain") as mock_llm_chain,
        ):
            mock_llm_chain.invoke.return_value = "9 AM to 6 PM; prior approval required for overtime."
            hybrid_chain_mod.answer_hr_question(
                "What are standard working hours, and what is required for overtime?",
                top_k=3,
            )
            mock_get.assert_called_once_with(k=3, decompose=False)

            mock_get.reset_mock()
            answer, docs = hybrid_chain_mod.answer_hr_question(
                "What are standard working hours, and what is required for overtime?",
                top_k=3,
                decompose=True,
            )
            mock_get.assert_called_once_with(k=3, decompose=True)
            self.assertEqual(len(docs), 3)
            self.assertIn("overtime", answer.lower())

    def test_evaluate_rag_main_passes_decompose_flag_and_preserves_custom_output(self):
        import evaluation.evaluate_rag as eval_mod

        temp_dir = Path(tempfile.mkdtemp(prefix="stage16_eval_"))
        dummy_doc = Document(
            page_content="1. CASUAL LEAVE\n\nEligible employees receive 12 casual leave days per calendar year.",
            metadata={"source": "B:/HR-Policy-Assistant/data/Leave_Policy.txt"},
        )
        dummy_ret = _MappingRetriever(mapping={
            "warm up query": [dummy_doc],
            "How many casual leave days can an employee take annually?": [dummy_doc],
        })

        class _FakeStore:
            def as_retriever(self, **kwargs):
                return dummy_ret

        class _FakeEmb:
            def embed_query(self, text):
                return [1.0, 0.0]

            def embed_documents(self, texts):
                return [[1.0, 0.0] for _ in texts]

        class _FakeJudge:
            def invoke(self, messages):
                return SimpleNamespace(content=json.dumps({
                    "tp_facts": 1,
                    "fp_facts": 0,
                    "fn_facts": 0,
                    "contradiction_detected": False,
                    "supported_claims": 1,
                    "unsupported_claims": 0,
                    "valid_abstention_claims": 0,
                    "relevant_context_indices": [1],
                }))

        mini_dataset = [eval_mod.load_test_dataset()[0]]
        json_name = f"tmp_{temp_dir.name}.json"
        md_name = f"tmp_{temp_dir.name}.md"
        out_dir = Path(eval_mod.__file__).resolve().parent
        try:
            with (
                patch.object(eval_mod, "load_test_dataset", return_value=mini_dataset),
                patch.object(eval_mod, "get_embedding_model", return_value=_FakeEmb()),
                patch.object(eval_mod, "load_vector_store", return_value=_FakeStore()),
                patch.object(eval_mod, "get_hybrid_retriever", return_value=dummy_ret) as mock_get_hyb,
                patch.object(eval_mod, "get_judge_llm", return_value=_FakeJudge()),
                patch.object(eval_mod, "rag_chain") as mock_chain,
            ):
                mock_chain.invoke.return_value = "12 casual leave days."
                data = eval_mod.main(
                    top_k=3,
                    sleep_sec=0.0,
                    decompose=True,
                    json_filename=json_name,
                    report_filename=md_name,
                )

                mock_get_hyb.assert_called_once_with(k=3, decompose=True)
                self.assertTrue(data["metadata"]["hybrid_decompose"])

                mock_get_hyb.reset_mock()
                data_default = eval_mod.main(
                    top_k=3,
                    sleep_sec=0.0,
                    json_filename=json_name,
                    report_filename=md_name,
                )
                mock_get_hyb.assert_called_once_with(k=3, decompose=False)
                self.assertFalse(data_default["metadata"]["hybrid_decompose"])
            self.assertTrue((out_dir / json_name).exists())
            self.assertTrue((out_dir / md_name).exists())
        finally:
            (out_dir / json_name).unlink(missing_ok=True)
            (out_dir / md_name).unlink(missing_ok=True)
            shutil.rmtree(temp_dir, ignore_errors=True)

    def test_q9_q10_q11_q12_simple_empty_and_metadata_behavior(self):
        chunks = split_hr_documents()
        bm25_d3 = get_bm25_retriever(k=3, documents=chunks)

        d_casual = _find_chunk(chunks, "Leave_Policy.txt", "1")
        d_sick = _find_chunk(chunks, "Leave_Policy.txt", "2")
        d_maternity = _find_chunk(chunks, "Leave_Policy.txt", "4")
        d_paternity = _find_chunk(chunks, "Leave_Policy.txt", "5")
        d_hours = _find_chunk(chunks, "Attendance_Policy.txt", "1")
        d_grace = _find_chunk(chunks, "Attendance_Policy.txt", "2")
        d_late = _find_chunk(chunks, "Attendance_Policy.txt", "3")
        d_overtime = _find_chunk(chunks, "Attendance_Policy.txt", "5")
        d_conf = _find_chunk(chunks, "Code_of_Conduct.txt", "3")
        d_infosec = _find_chunk(chunks, "Code_of_Conduct.txt", "4")
        d_datasec = _find_chunk(chunks, "Work_From_Home_Policy.txt", "5")
        d_wfh_att = _find_chunk(chunks, "Work_From_Home_Policy.txt", "6")
        d_wfh = _find_chunk(chunks, "Work_From_Home_Policy.txt", "1")
        d_org = _find_chunk(chunks, "Employee_Handbook.txt", "1")
        d_health = _find_chunk(chunks, "Employee_Benefits.txt", "1")
        d_resp = _find_chunk(chunks, "Code_of_Conduct.txt", "7")

        q1 = "How many casual leave days can an employee take annually?"
        q2 = "What is the grace period for late arrival and after what time is an employee marked late?"
        q9 = "Are employees allowed to share company credentials or disclose confidential data?"
        q10 = "What employee categories does TechNova Solutions employ and how many employees does it have?"
        q11 = "What are TechNova Solutions' standard working days and hours, and what is required for overtime?"
        q12 = "How many days of sick leave and paternity leave do eligible employees receive, and what may HR request for extended illness?"

        sem_stub = _MappingRetriever(mapping={
            q1: [d_casual, d_sick, d_maternity],
            q2: [d_grace, d_late, d_wfh_att],
            "What is the grace period for late arrival?": [d_grace, d_late, d_wfh_att],
            "after what time is an employee marked late?": [d_grace, d_late, d_wfh_att],
            q9: [d_conf, d_datasec, d_infosec],
            q10: [d_org, d_health, d_wfh],
            "What employee categories does TechNova Solutions employ?": [d_org, d_health, d_wfh],
            "how many employees does TechNova Solutions have?": [d_org, d_health, d_wfh],
            q11: [d_hours, d_org, d_wfh],
            "What are TechNova Solutions' standard working days and hours?": [d_hours, d_org, d_wfh],
            "what is required for overtime?": [d_overtime, d_wfh_att, d_resp],
            q12: [d_sick, d_paternity, d_maternity],
            "How many days of sick leave and paternity leave do eligible employees receive?": [d_sick, d_paternity, d_maternity],
            "what may HR request for extended illness?": [d_sick, d_paternity, d_maternity],
        })

        class _FakeStore:
            def as_retriever(self, **kwargs):
                return sem_stub

        with (
            patch("hybrid_rag.hybrid_retriever.load_vector_store", return_value=_FakeStore()),
            patch("hybrid_rag.hybrid_retriever.get_bm25_retriever", return_value=bm25_d3),
        ):
            baseline_ret = get_hybrid_retriever(k=3, decompose=False)
            decomposed_ret = get_hybrid_retriever(k=3, decompose=True)

        self.assertIsInstance(baseline_ret, EnsembleRetriever)
        self.assertIsInstance(decomposed_ret, DecomposingHybridRetriever)

        # Empty query handled safely
        self.assertEqual(decomposed_ret.invoke(""), [])
        self.assertEqual(decomposed_ret.invoke("   "), [])

        # Simple query Q1 follows single-pass baseline path identically
        self.assertEqual(
            [d.metadata["chunk_id"] for d in decomposed_ret.invoke(q1)],
            [d.metadata["chunk_id"] for d in baseline_ret.invoke(q1)[:3]],
        )

        # Q2 duplicate top-1 across subqueries must collapse without duplicating chunks
        q2_docs = decomposed_ret.invoke(q2)
        q2_ids = [d.metadata["chunk_id"] for d in q2_docs]
        self.assertEqual(len(q2_ids), 3)
        self.assertEqual(len(set(q2_ids)), 3)

        # Q9, Q10, Q11, Q12 Stage 15 coverage verified
        self.assertEqual(
            {d.metadata["section_title"] for d in decomposed_ret.invoke(q9)},
            {"CONFIDENTIALITY", "DATA SECURITY", "INFORMATION SECURITY"},
        )
        self.assertTrue(
            {"ORGANIZATION OVERVIEW", "EMPLOYEE CATEGORIES"}.issubset(
                {d.metadata["section_title"] for d in decomposed_ret.invoke(q10)}
            )
        )
        self.assertEqual(
            [d.metadata["section_title"] for d in decomposed_ret.invoke(q11)],
            ["STANDARD WORKING HOURS", "OVERTIME", "ORGANIZATION OVERVIEW"],
        )
        self.assertTrue(
            {"SICK LEAVE", "PATERNITY LEAVE"}.issubset(
                {d.metadata["section_title"] for d in decomposed_ret.invoke(q12)}
            )
        )
        # Baseline fallback stays intact (OVERTIME remains absent under decompose=False)
        self.assertNotIn("OVERTIME", [d.metadata["section_title"] for d in baseline_ret.invoke(q11)[:3]])

        # Metadata intact on every retrieved Document
        for q_test in (q1, q2, q9, q10, q11, q12):
            for doc in decomposed_ret.invoke(q_test):
                for key in ("source", "source_name", "section_id", "section_title", "chunk_id"):
                    self.assertIn(key, doc.metadata)


if __name__ == "__main__":
    unittest.main()
