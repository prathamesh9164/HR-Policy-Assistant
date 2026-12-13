import importlib
import inspect
import json
import os
import shutil
import sys
import tempfile
import types
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

from langchain_core.documents import Document
from langchain_core.retrievers import BaseRetriever

import evaluation.evaluate_rag as eval_mod
from evaluation.metrics import (
    QuotaExhaustedError,
    classify_api_error,
    evaluate_with_llm_judge,
    invoke_with_retry_meta,
    parse_retry_after_seconds,
)


class _MappingRetriever(BaseRetriever):
    mapping: dict[str, list[Document]]
    calls: list[str] = []

    def _get_relevant_documents(self, query: str, *, run_manager) -> list[Document]:
        self.calls.append(query)
        return list(self.mapping.get(query, []))


class _FakeEmb:
    def embed_query(self, text: str) -> list[float]:
        return [1.0, 0.0]

    def embed_documents(self, texts: list[str]) -> list[list[float]]:
        return [[1.0, 0.0] for _ in texts]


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


def _valid_judge_payload(tp: int = 1) -> str:
    return json.dumps({
        "tp_facts": tp,
        "fp_facts": 0,
        "fn_facts": 0,
        "contradiction_detected": False,
        "answer_correctness_reason": "Matches reference.",
        "supported_claims": 1,
        "unsupported_claims": 0,
        "valid_abstention_claims": 0,
        "faithfulness_reason": "Grounded in context.",
        "relevant_context_indices": [1],
        "context_relevance_reason": "Chunk 1 contains the policy.",
    })


class TestStage17ResumableEvaluation(unittest.TestCase):
    def setUp(self):
        self.out_dir = Path(eval_mod.__file__).resolve().parent
        self.temp_tag = Path(tempfile.mkdtemp(prefix="stage17_test_")).name
        self.cleanup_files: list[Path] = []

    def tearDown(self):
        for p in self.cleanup_files:
            p.unlink(missing_ok=True)
        shutil.rmtree(Path(tempfile.gettempdir()) / self.temp_tag, ignore_errors=True)

    def _tmp_outputs(self, suffix: str) -> tuple[str, str]:
        json_name = f"tmp_{self.temp_tag}_{suffix}.json"
        md_name = f"tmp_{self.temp_tag}_{suffix}.md"
        self.cleanup_files.extend([self.out_dir / json_name, self.out_dir / md_name])
        return json_name, md_name

    def _mini_dataset(self) -> list[dict]:
        full = eval_mod.load_test_dataset()
        return [full[0], full[1], full[2]]

    def _retriever_for_mini(self) -> _MappingRetriever:
        doc1 = Document(
            page_content="1. CASUAL LEAVE\n\nEligible employees receive 12 casual leave days per calendar year.",
            metadata={"source": "B:/HR-Policy-Assistant/data/Leave_Policy.txt"},
        )
        doc2 = Document(
            page_content="2. GRACE PERIOD\n\nThe organization provides a 15-minute grace period. Employees arriving after 9:15 AM are considered late.",
            metadata={"source": "B:/HR-Policy-Assistant/data/Attendance_Policy.txt"},
        )
        doc3 = Document(
            page_content="4. HALF-DAY ABSENCE\n\nAn absence exceeding four working hours may be classified as a half-day absence.",
            metadata={"source": "B:/HR-Policy-Assistant/data/Attendance_Policy.txt"},
        )
        full = eval_mod.load_test_dataset()
        return _MappingRetriever(
            mapping={
                "warm up query": [doc1],
                full[0]["question"]: [doc1],
                full[1]["question"]: [doc2],
                full[2]["question"]: [doc3],
            },
            calls=[],
        )

    def test_error_classification_and_conservative_retry(self):
        self.assertAlmostEqual(parse_retry_after_seconds("Please try again in 4m16.176s"), 256.176, places=3)
        self.assertAlmostEqual(parse_retry_after_seconds("Please try again in 500ms"), 0.5, places=3)

        tpd_exc = RuntimeError(
            "Error code: 429 - Rate limit reached on tokens per day (TPD): Limit 200000, Used 199900. Please try again in 1m2.2s."
        )
        self.assertEqual(classify_api_error(tpd_exc), "quota_exhausted")

        short_429 = RuntimeError("Error code: 429 - Rate limit reached (RPM). Please try again in 0.01s.")
        self.assertEqual(classify_api_error(short_429), "rate_limited")

        # Quota exhaustion raises immediately with zero retries
        calls_tpd = 0

        def _always_tpd():
            nonlocal calls_tpd
            calls_tpd += 1
            raise tpd_exc

        with self.assertRaises(QuotaExhaustedError) as ctx:
            invoke_with_retry_meta(_always_tpd, max_retries=3, base_delay=0.0, max_delay=0.0)
        self.assertEqual(calls_tpd, 1)
        self.assertEqual(ctx.exception.retry_count, 0)

        # Transient short 429 retries conservatively and returns retry count
        calls_transient = 0

        def _transient_then_ok():
            nonlocal calls_transient
            calls_transient += 1
            if calls_transient < 3:
                raise short_429
            return "recovered"

        with patch("evaluation.metrics.time.sleep"):
            out, retries = invoke_with_retry_meta(_transient_then_ok, max_retries=3, base_delay=0.0, max_delay=0.0)
        self.assertEqual(out, "recovered")
        self.assertEqual(retries, 2)

    def test_failed_generation_and_judge_not_treated_as_zero_and_states_preserved(self):
        ret = self._retriever_for_mini()
        item = self._mini_dataset()[0]

        class _RateLimitChain:
            def invoke(self, payload):
                raise RuntimeError("Error code: 429 - Rate limit reached (RPM). Please try again in 0.01s.")

        with (
            patch.object(eval_mod, "rag_chain", _RateLimitChain()),
            patch("evaluation.metrics.time.sleep"),
        ):
            res_rl = eval_mod.evaluate_system_on_item(
                retriever=ret,
                item=item,
                embedding_model=_FakeEmb(),
                judge_llm=None,
                top_k=3,
                system_name="hybrid",
                decompose=True,
            )

        self.assertEqual(res_rl["generation_status"], "rate_limited")
        self.assertEqual(res_rl["judge_status"], "unjudged")
        self.assertEqual(res_rl["generation_retry_count"], 2)
        self.assertIsNone(res_rl["answer"])
        self.assertIsNone(res_rl["metrics"]["factual_correctness"])
        self.assertIsNone(res_rl["metrics"]["faithfulness"])
        self.assertIsNone(res_rl["metrics"]["answer_semantic_similarity"])
        self.assertEqual(res_rl["metrics"]["section_recall_at_k"], 1.0)

        class _FailingJudge:
            def invoke(self, messages):
                raise ValueError("Simulated malformed judge response")

        judge_fail = evaluate_with_llm_judge(
            question=item["question"],
            reference_answer=item["reference_answer"],
            generated_answer="12 casual leave days per calendar year.",
            retrieved_contexts=["1. CASUAL LEAVE\n12 casual leave days."],
            judge_llm=_FailingJudge(),
        )
        self.assertEqual(judge_fail["judge_status"], "failed")
        self.assertIsNone(judge_fail["factual_correctness"])
        self.assertIsNone(judge_fail["faithfulness"])
        self.assertIsNone(judge_fail["context_relevance"])

    def test_resume_skips_completed_retries_failed_gen_and_preserves_unjudged_answer(self):
        dataset = self._mini_dataset()
        ret = self._retriever_for_mini()
        json_name, md_name = self._tmp_outputs("resume_flow")

        gen_calls: list[str] = []
        judge_calls: list[str] = []
        fail_state = {"q2_gen": True, "q3_judge": True}

        class _FakeChain:
            def invoke(self, payload):
                q = payload["question"]
                gen_calls.append(q)
                if q == dataset[1]["question"] and fail_state["q2_gen"]:
                    raise ValueError("Transient parse/backend failure on Q2 generation")
                return f"Answer for: {q}"

        class _FakeJudge:
            def invoke(self, messages):
                content = messages[-1].content
                judge_calls.append(content)
                if dataset[2]["question"] in content and fail_state["q3_judge"]:
                    raise RuntimeError("Judge error on Q3")
                return SimpleNamespace(content=_valid_judge_payload())

        class _FakeStore:
            def as_retriever(self, **kwargs):
                return ret

        # Run 1: Q1 complete, Q2 gen fails (status=failed), Q3 gen ok + judge fails (answer MUST survive!)
        with (
            patch.object(eval_mod, "load_test_dataset", return_value=dataset),
            patch.object(eval_mod, "get_embedding_model", return_value=_FakeEmb()),
            patch.object(eval_mod, "load_vector_store", return_value=_FakeStore()),
            patch.object(eval_mod, "get_hybrid_retriever", return_value=ret),
            patch.object(eval_mod, "get_judge_llm", return_value=_FakeJudge()),
            patch.object(eval_mod, "rag_chain", _FakeChain()),
        ):
            data1 = eval_mod.main(
                top_k=3,
                sleep_sec=0.0,
                decompose=True,
                json_filename=json_name,
                report_filename=md_name,
                resume=True,
                systems=("hybrid",),
            )

        r1_q1, r1_q2, r1_q3 = data1["results"]
        self.assertEqual(r1_q1["hybrid"]["generation_status"], "ok")
        self.assertEqual(r1_q1["hybrid"]["judge_status"], "ok")
        self.assertEqual(r1_q2["hybrid"]["generation_status"], "failed")
        self.assertEqual(r1_q2["hybrid"]["judge_status"], "unjudged")
        self.assertIsNone(r1_q2["hybrid"]["answer"])
        self.assertEqual(r1_q3["hybrid"]["generation_status"], "ok")
        self.assertEqual(r1_q3["hybrid"]["judge_status"], "failed")
        self.assertEqual(r1_q3["hybrid"]["answer"], f"Answer for: {dataset[2]['question']}")
        saved_q3_semsim = r1_q3["hybrid"]["metrics"]["answer_semantic_similarity"]
        self.assertIsNotNone(saved_q3_semsim)

        # Resume while Q3 judge STILL fails: generation MUST NOT rerun and answer stays intact!
        gen_calls.clear()
        judge_calls.clear()
        fail_state["q2_gen"] = False
        fail_state["q3_judge"] = True

        with (
            patch.object(eval_mod, "load_test_dataset", return_value=dataset),
            patch.object(eval_mod, "get_embedding_model", return_value=_FakeEmb()),
            patch.object(eval_mod, "load_vector_store", return_value=_FakeStore()),
            patch.object(eval_mod, "get_hybrid_retriever", return_value=ret),
            patch.object(eval_mod, "get_judge_llm", return_value=_FakeJudge()),
            patch.object(eval_mod, "rag_chain", _FakeChain()),
        ):
            data2 = eval_mod.main(
                top_k=3,
                sleep_sec=0.0,
                decompose=True,
                json_filename=json_name,
                report_filename=md_name,
                resume=True,
                systems=("hybrid",),
            )

        # Q1 skipped completely; Q2 gen retried and succeeded; Q3 judge retried WITHOUT rerunning Q3 gen
        self.assertEqual(gen_calls, [dataset[1]["question"]])
        self.assertEqual(len(judge_calls), 2)
        self.assertEqual(data2["metadata"]["resumed_skipped_items"], 1)
        self.assertEqual(data2["results"][1]["hybrid"]["generation_status"], "ok")
        self.assertEqual(data2["results"][1]["hybrid"]["judge_status"], "ok")
        self.assertEqual(data2["results"][1]["hybrid"]["generation_attempts"], 2)
        self.assertEqual(data2["results"][2]["hybrid"]["answer"], f"Answer for: {dataset[2]['question']}")
        self.assertEqual(data2["results"][2]["hybrid"]["judge_status"], "failed")

        # Run 3: Q3 judge recovers -> Q1 and Q2 skipped, ONLY Q3 judge runs
        gen_calls.clear()
        judge_calls.clear()
        fail_state["q3_judge"] = False

        with (
            patch.object(eval_mod, "load_test_dataset", return_value=dataset),
            patch.object(eval_mod, "get_embedding_model", return_value=_FakeEmb()),
            patch.object(eval_mod, "load_vector_store", return_value=_FakeStore()),
            patch.object(eval_mod, "get_hybrid_retriever", return_value=ret),
            patch.object(eval_mod, "get_judge_llm", return_value=_FakeJudge()),
            patch.object(eval_mod, "rag_chain", _FakeChain()),
        ):
            data3 = eval_mod.main(
                top_k=3,
                sleep_sec=0.0,
                decompose=True,
                json_filename=json_name,
                report_filename=md_name,
                resume=True,
                systems=("hybrid",),
            )

        self.assertEqual(gen_calls, [])
        self.assertEqual(len(judge_calls), 1)
        self.assertEqual(data3["metadata"]["resumed_skipped_items"], 2)
        self.assertEqual(data3["results"][2]["hybrid"]["judge_status"], "ok")
        self.assertEqual(data3["results"][2]["hybrid"]["metrics"]["answer_semantic_similarity"], saved_q3_semsim)
        self.assertEqual(data3["summary"]["hybrid"]["successful_runs"], 3)
        self.assertEqual(data3["summary"]["hybrid"]["generation_status_counts"]["ok"], 3)
        self.assertEqual(data3["summary"]["hybrid"]["judge_status_counts"]["ok"], 3)

    def test_quota_termination_persists_progress_and_blocks_cross_config_overwrite(self):
        dataset = self._mini_dataset()
        ret = self._retriever_for_mini()
        json_false, md_false = self._tmp_outputs("false")
        json_true, md_true = self._tmp_outputs("true")

        gen_calls: list[str] = []

        class _QuotaOnQ2Chain:
            def invoke(self, payload):
                q = payload["question"]
                gen_calls.append(q)
                if q == dataset[1]["question"]:
                    raise RuntimeError(
                        "Error code: 429 - Rate limit reached on tokens per day (TPD): Limit 200000, Used 199950. Please try again in 4m0s."
                    )
                return f"Valid answer for {q}"

        class _OkJudge:
            def invoke(self, messages):
                return SimpleNamespace(content=_valid_judge_payload())

        class _FakeStore:
            def as_retriever(self, **kwargs):
                return ret

        with (
            patch.object(eval_mod, "load_test_dataset", return_value=dataset),
            patch.object(eval_mod, "get_embedding_model", return_value=_FakeEmb()),
            patch.object(eval_mod, "load_vector_store", return_value=_FakeStore()),
            patch.object(eval_mod, "get_hybrid_retriever", return_value=ret),
            patch.object(eval_mod, "get_judge_llm", return_value=_OkJudge()),
            patch.object(eval_mod, "rag_chain", _QuotaOnQ2Chain()),
        ):
            paired_out = eval_mod.run_paired_hybrid_evaluation(
                top_k=3,
                sleep_sec=0.0,
                resume=True,
                stop_on_quota=True,
                false_json_filename=json_false,
                false_report_filename=md_false,
                true_json_filename=json_true,
                true_report_filename=md_true,
            )

        # Halts immediately on Q2 without attempting Q3 or starting decompose=True
        self.assertIn("decompose_false", paired_out)
        self.assertNotIn("decompose_true", paired_out)
        self.assertEqual(len(gen_calls), 2)

        persisted = json.loads((self.out_dir / json_false).read_text(encoding="utf-8"))
        self.assertTrue(persisted["metadata"]["stopped_early_due_to_quota"])
        self.assertEqual(persisted["metadata"]["stopped_at_question_id"], 2)
        self.assertEqual(persisted["results"][0]["hybrid"]["generation_status"], "ok")
        self.assertEqual(persisted["results"][0]["hybrid"]["judge_status"], "ok")
        self.assertEqual(persisted["results"][1]["hybrid"]["generation_status"], "rate_limited")
        self.assertTrue(persisted["results"][1]["hybrid"]["quota_exhausted"])
        self.assertEqual(persisted["results"][2]["hybrid"]["generation_status"], "not_run")
        self.assertEqual(persisted["results"][0]["basic"]["generation_status"], "not_run")

        # Attempting to resume decompose=True against decompose=False checkpoint raises ValueError
        with patch.object(eval_mod, "load_test_dataset", return_value=dataset):
            with self.assertRaises(ValueError):
                eval_mod.main(
                    top_k=3,
                    sleep_sec=0.0,
                    decompose=True,
                    json_filename=json_false,
                    report_filename=md_false,
                    resume=True,
                    systems=("hybrid",),
                )

        # Paired runner also rejects colliding output filenames
        with self.assertRaises(ValueError):
            eval_mod.run_paired_hybrid_evaluation(
                false_json_filename=json_false,
                true_json_filename=json_false,
                false_report_filename=md_false,
                true_report_filename=md_true,
            )

    def test_production_defaults_and_evaluation_schema_unchanged(self):
        from hybrid_rag.hybrid_retriever import get_hybrid_retriever

        sig_ret = inspect.signature(get_hybrid_retriever)
        self.assertFalse(sig_ret.parameters["decompose"].default)

        sig_eval = inspect.signature(eval_mod.main)
        self.assertFalse(sig_eval.parameters["decompose"].default)
        self.assertFalse(sig_eval.parameters["resume"].default)
        self.assertEqual(sig_eval.parameters["systems"].default, ("basic", "hybrid"))
        self.assertEqual(sig_eval.parameters["json_filename"].default, "evaluation_results.json")

        with patch.dict(os.environ, {"GROQ_API_KEY": os.environ.get("GROQ_API_KEY") or "test-key"}):
            import hybrid_rag.hybrid_rag_chain as hybrid_chain_mod
            sig_chain = inspect.signature(hybrid_chain_mod.answer_hr_question)
            self.assertFalse(sig_chain.parameters["decompose"].default)

            dummy_st = _make_dummy_streamlit()
            with patch.dict(sys.modules, {"streamlit": dummy_st}):
                sys.modules.pop("app", None)
                app_mod = importlib.import_module("app")
                sig_app = inspect.signature(app_mod.load_retrievers)
                self.assertFalse(sig_app.parameters["decompose"].default)

        # Compatibility with Stage 10/16 existing keys in evaluation_results.json
        legacy_path = self.out_dir / "evaluation_results.json"
        if legacy_path.exists():
            legacy_data = json.loads(legacy_path.read_text(encoding="utf-8"))
            summary = eval_mod.compute_summary_metrics(legacy_data["results"])
            self.assertIn("basic", summary)
            self.assertIn("hybrid", summary)
            report = eval_mod.build_markdown_report(legacy_data)
            self.assertIn("Summary Comparison", report)


if __name__ == "__main__":
    unittest.main()
