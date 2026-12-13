import json
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

from evaluation.evaluate_rag import (
    build_markdown_report,
    compute_summary_metrics,
    evaluate_system_on_item,
    run_detailed_query,
    run_single_query,
)
from evaluation.metrics import (
    chunk_matches_section,
    compute_context_precision_at_k,
    compute_cosine_similarity,
    compute_factual_correctness_from_counts,
    compute_faithfulness_from_counts,
    compute_precision_at_k,
    compute_recall_at_k,
    compute_section_precision_and_recall,
    deduplicate_retrieved_items,
    evaluate_with_llm_judge,
    extract_json_object,
)


class DummyDoc:
    def __init__(self, content: str, source: str):
        self.page_content = content
        self.metadata = {"source": source}


class DummyRetriever:
    def invoke(self, query: str):
        return [
            DummyDoc(
                "TECHNOVA SOLUTIONS\nLEAVE POLICY\n\n1. CASUAL LEAVE\n\nEligible employees receive 12 casual leave days.",
                "B:/HR-Policy-Assistant/data/Leave_Policy.txt",
            ),
            DummyDoc(
                "2. SICK LEAVE\n\nSick leave is 10 days per calendar year.",
                "B:/HR-Policy-Assistant/data/Leave_Policy.txt",
            ),
            DummyDoc(
                "2. GRACE PERIOD\n\nGrace period is 15 minutes.",
                "B:/HR-Policy-Assistant/data/Attendance_Policy.txt",
            ),
        ]


class DummyDuplicateRetriever:
    def invoke(self, query: str):
        dup = "1. CASUAL LEAVE\n\nEligible employees receive 12 casual leave days."
        return [
            DummyDoc(dup, "B:/HR-Policy-Assistant/data/Leave_Policy.txt"),
            DummyDoc(dup, "B:/HR-Policy-Assistant/data/Leave_Policy.txt"),
            DummyDoc("6. POLICY VIOLATIONS\n\nReviewed by HR.", "B:/HR-Policy-Assistant/data/Code_of_Conduct.txt"),
        ]


class DummyFailingRetriever:
    def invoke(self, query: str):
        raise ConnectionError("Simulated ChromaDB failure")


class DummyEmbeddingModel:
    def embed_query(self, text: str):
        return [1.0, 0.0, 0.0]

    def embed_documents(self, texts: list[str]):
        return [[1.0, 0.0, 0.0] for _ in texts]


def _make_judge(payload: dict | str):
    class _Judge:
        def invoke(self, messages):
            content = payload if isinstance(payload, str) else json.dumps(payload)
            return SimpleNamespace(content=content)

    return _Judge()


class DummyFailingJudge:
    def invoke(self, messages):
        raise RuntimeError("Simulated LLM judge failure")


class TestEvaluationMetrics(unittest.TestCase):
    def test_incorrect_numeric_answer_penalized(self):
        # Reference: 12 casual leave days; Generated: 24 casual leave days
        judge = _make_judge({
            "tp_facts": 0,
            "fp_facts": 1,
            "fn_facts": 1,
            "contradiction_detected": True,
            "abstention_correct": None,
            "answer_correctness_reason": "States 24 days instead of 12 days.",
            "supported_claims": 0,
            "unsupported_claims": 1,
            "valid_abstention_claims": 0,
            "faithfulness_reason": "24 days contradicts context stating 12 days.",
            "relevant_context_indices": [1],
            "context_relevance_reason": "Chunk 1 states 12 casual leave days.",
        })
        out = evaluate_with_llm_judge(
            question="How many casual leave days?",
            reference_answer="12 casual leave days per calendar year.",
            generated_answer="Employees receive 24 casual leave days per calendar year.",
            retrieved_contexts=["1. CASUAL LEAVE\nEligible employees receive 12 casual leave days."],
            judge_llm=judge,
        )
        self.assertEqual(out["factual_correctness"], 0.0)
        self.assertEqual(out["faithfulness"], 0.0)

    def test_contradicting_answer_penalized(self):
        # Reference: must not share credentials; Generated: may share credentials
        score = compute_factual_correctness_from_counts(
            tp_facts=0,
            fp_facts=1,
            fn_facts=1,
            contradiction_detected=True,
        )
        self.assertEqual(score, 0.0)

    def test_paraphrased_correct_answer_scores_high(self):
        judge = _make_judge({
            "tp_facts": 2,
            "fp_facts": 0,
            "fn_facts": 0,
            "contradiction_detected": False,
            "abstention_correct": None,
            "answer_correctness_reason": "Accurately paraphrases both leave entitlement and manager sign-off.",
            "supported_claims": 2,
            "unsupported_claims": 0,
            "valid_abstention_claims": 0,
            "faithfulness_reason": "Both claims supported by context.",
            "relevant_context_indices": [1],
            "context_relevance_reason": "Chunk 1 supports answer.",
        })
        out = evaluate_with_llm_judge(
            question="How many casual leave days?",
            reference_answer="12 casual leave days per calendar year with manager approval.",
            generated_answer="Staff are granted a dozen casual days off annually after getting their manager's okay.",
            retrieved_contexts=["1. CASUAL LEAVE\nEligible employees receive 12 casual leave days with manager approval."],
            judge_llm=judge,
        )
        self.assertEqual(out["factual_correctness"], 1.0)
        self.assertEqual(out["faithfulness"], 1.0)

    def test_omitted_information_reduces_factual_correctness(self):
        # Omitted 1 of 2 reference facts (FN=1, TP=1, FP=0 -> F1 = 2/3 = 0.6667)
        score = compute_factual_correctness_from_counts(
            tp_facts=1,
            fp_facts=0,
            fn_facts=1,
            contradiction_detected=False,
        )
        self.assertAlmostEqual(score, 0.6667, places=4)

    def test_unsupported_claims_and_faithfulness_failure(self):
        # 1 supported claim + 2 fabricated claims -> faithfulness = 1/3
        self.assertAlmostEqual(
            compute_faithfulness_from_counts(supported_claims=1, unsupported_claims=2, valid_abstention_claims=0),
            0.3333,
            places=4,
        )
        # Honest abstention when context genuinely lacks second part (e.g. Q11 overtime)
        self.assertEqual(
            compute_faithfulness_from_counts(supported_claims=2, unsupported_claims=0, valid_abstention_claims=1),
            1.0,
        )

    def test_irrelevant_retrieved_chunks(self):
        judge = _make_judge({
            "tp_facts": 0,
            "fp_facts": 0,
            "fn_facts": 1,
            "contradiction_detected": False,
            "abstention_correct": None,
            "answer_correctness_reason": "No relevant info retrieved.",
            "supported_claims": 0,
            "unsupported_claims": 0,
            "valid_abstention_claims": 1,
            "faithfulness_reason": "Honest abstention.",
            "relevant_context_indices": [],
            "context_relevance_reason": "None of the retrieved chunks discuss casual leave.",
        })
        out = evaluate_with_llm_judge(
            question="How many casual leave days?",
            reference_answer="12 casual leave days.",
            generated_answer="The retrieved context does not specify casual leave days.",
            retrieved_contexts=["6. POLICY VIOLATIONS\nReviewed by HR.", "3. ONBOARDING\nOrientation sessions."],
            judge_llm=judge,
        )
        self.assertEqual(out["context_relevance"], 0.0)
        self.assertEqual(out["context_precision_at_k"], 0.0)
        self.assertEqual(out["faithfulness"], 1.0)

    def test_duplicate_retrieved_chunks_do_not_inflate_metrics(self):
        dup_text = "1. CASUAL LEAVE\n\nEligible employees receive 12 casual leave days."
        sources = ["Leave_Policy.txt", "Leave_Policy.txt", "Code_of_Conduct.txt"]
        contexts = [dup_text, dup_text, "6. POLICY VIOLATIONS\n\nReviewed by HR."]

        u_src, u_ctx, dup_count = deduplicate_retrieved_items(sources, contexts)
        self.assertEqual(dup_count, 1)
        self.assertEqual(len(u_src), 2)

        # After deduplicating the 2 identical Leave_Policy chunks, only 1 of 2 unique chunks is relevant -> 0.50 (not 0.67)
        p_at_3 = compute_precision_at_k(sources, ["Leave_Policy.txt"], k=3, retrieved_contexts=contexts)
        self.assertEqual(p_at_3, 0.5)

        item = {
            "id": 1,
            "category": "Leave Policy",
            "answerable": True,
            "question": "How many casual leave days?",
            "reference_answer": "12 casual leave days.",
            "relevant_sources": ["Leave_Policy.txt"],
            "relevant_sections": ["1. CASUAL LEAVE"],
        }
        judge = _make_judge({
            "tp_facts": 1,
            "fp_facts": 0,
            "fn_facts": 0,
            "contradiction_detected": False,
            "abstention_correct": None,
            "answer_correctness_reason": "Exact match",
            "supported_claims": 1,
            "unsupported_claims": 0,
            "valid_abstention_claims": 0,
            "faithfulness_reason": "Supported",
            "relevant_context_indices": [1],
            "context_relevance_reason": "Only unique chunk 1 is relevant",
        })
        with patch("evaluation.evaluate_rag.rag_chain") as mock_chain:
            mock_chain.invoke.return_value = "12 casual leave days."
            res = evaluate_system_on_item(
                retriever=DummyDuplicateRetriever(),
                item=item,
                embedding_model=DummyEmbeddingModel(),
                judge_llm=judge,
                top_k=3,
            )
        self.assertEqual(res["duplicate_chunks"], 1)
        self.assertEqual(res["metrics"]["source_precision_at_k"], 0.5)
        self.assertEqual(res["metrics"]["context_relevance"], 0.5)

    def test_missing_judge_scores_handled_transparently(self):
        # Faithfulness fields missing while correctness and context_relevance are valid
        partial_judge = _make_judge({
            "tp_facts": 1,
            "fp_facts": 0,
            "fn_facts": 0,
            "contradiction_detected": False,
            "relevant_context_indices": [1],
        })
        out = evaluate_with_llm_judge(
            question="Q",
            reference_answer="Ref",
            generated_answer="Ans",
            retrieved_contexts=["Chunk 1"],
            judge_llm=partial_judge,
        )
        self.assertEqual(out["factual_correctness"], 1.0)
        self.assertIsNone(out["faithfulness"])
        self.assertEqual(out["context_relevance"], 1.0)
        self.assertIn("faithfulness", out["judge_error"].lower())

    def test_invalid_judge_json_handled_gracefully(self):
        with self.assertRaises(ValueError):
            extract_json_object("not valid json at all")

        bad_judge = _make_judge("Here is my analysis without JSON brackets.")
        out = evaluate_with_llm_judge(
            question="Q",
            reference_answer="Ref",
            generated_answer="Ans",
            retrieved_contexts=["Chunk 1"],
            judge_llm=bad_judge,
        )
        self.assertIsNone(out["factual_correctness"])
        self.assertIsNone(out["faithfulness"])
        self.assertIsNone(out["context_relevance"])
        self.assertIsNotNone(out["judge_error"])

    def test_multi_document_and_section_retrieval(self):
        sources = ["Work_From_Home_Policy.txt", "Attendance_Policy.txt", "Employee_Handbook.txt"]
        contexts = [
            "1. HYBRID WORKING ARRANGEMENT\nThree office days and two remote days.",
            "1. STANDARD WORKING HOURS\n9:00 AM to 6:00 PM.\n5. OVERTIME",  # stranded trailing header for 5. OVERTIME
            "1. ORGANIZATION OVERVIEW\nMonday to Friday, 9:00 AM to 6:00 PM.",
        ]
        # Notice 5. OVERTIME has no body text in Chunk 2, so section matcher must NOT falsely match it
        self.assertFalse(chunk_matches_section(contexts[1], "5. OVERTIME"))
        self.assertTrue(chunk_matches_section(contexts[1], "1. STANDARD WORKING HOURS"))

        sec_p, sec_r = compute_section_precision_and_recall(
            retrieved_sources=sources,
            retrieved_contexts=contexts,
            relevant_sources=["Attendance_Policy.txt", "Employee_Handbook.txt"],
            relevant_sections=["1. STANDARD WORKING HOURS", "1. ORGANIZATION OVERVIEW", "5. OVERTIME"],
            k=3,
        )
        self.assertAlmostEqual(sec_p, 0.6667, places=4)
        self.assertAlmostEqual(sec_r, 0.6667, places=4)

        # Context MAP when relevant chunks are at ranks 1 and 3: (1/1 + 2/3)/2 = 0.8333
        self.assertAlmostEqual(compute_context_precision_at_k({1, 3}, 3), 0.8333, places=4)

    def test_absent_from_policy_dataset_question(self):
        # Out-of-scope question: IR Precision@K and Recall@K must be None (not 0.0)
        self.assertIsNone(compute_precision_at_k(["Leave_Policy.txt"], [], k=3))
        self.assertIsNone(compute_recall_at_k(["Leave_Policy.txt"], [], k=3))

        # Faithful abstention -> factual_correctness = 1.0; hallucinated answer -> 0.0
        self.assertEqual(
            compute_factual_correctness_from_counts(None, None, None, answerable=False, abstention_correct=True),
            1.0,
        )
        self.assertEqual(
            compute_factual_correctness_from_counts(None, None, None, answerable=False, abstention_correct=False),
            0.0,
        )

        item = {
            "id": 13,
            "category": "Out of Scope",
            "answerable": False,
            "question": "What is the relocation bonus policy?",
            "reference_answer": "This information is not available in the provided HR policy documents.",
            "relevant_sources": [],
            "relevant_sections": [],
        }
        judge = _make_judge({
            "tp_facts": 1,
            "fp_facts": 0,
            "fn_facts": 0,
            "contradiction_detected": False,
            "answer_correctness_reason": "Correctly abstained.",
            "supported_claims": 0,
            "unsupported_claims": 0,
            "valid_abstention_claims": 1,
            "faithfulness_reason": "Context lacks relocation policy.",
            "relevant_context_indices": [],
            "context_relevance_reason": "No chunks cover relocation.",
        })
        with patch("evaluation.evaluate_rag.rag_chain") as mock_chain:
            mock_chain.invoke.return_value = "This information is not available in the provided context."
            res = evaluate_system_on_item(
                retriever=DummyRetriever(),
                item=item,
                embedding_model=DummyEmbeddingModel(),
                judge_llm=judge,
                top_k=3,
            )
        self.assertIsNone(res["metrics"]["source_precision_at_k"])
        self.assertIsNone(res["metrics"]["source_recall_at_k"])
        self.assertEqual(res["metrics"]["factual_correctness"], 1.0)
        self.assertEqual(res["metrics"]["faithfulness"], 1.0)
        self.assertEqual(res["metrics"]["context_relevance"], 0.0)

    def test_preserved_api_and_graceful_retrieval_failure(self):
        with patch("evaluation.evaluate_rag.rag_chain") as mock_chain:
            mock_chain.invoke.return_value = "12 casual leave days per year."
            ans, sources, elapsed = run_single_query(DummyRetriever(), "How many casual leaves?", top_k=3)
        self.assertEqual(ans, "12 casual leave days per year.")
        self.assertEqual(len(sources), 3)
        self.assertIsInstance(elapsed, float)

        failed = run_detailed_query(DummyFailingRetriever(), "Any question", top_k=3)
        self.assertEqual(failed["status"], "error")
        self.assertIn("Retrieval failed", failed["error"])

        legacy_md = build_markdown_report([
            {"basic": {"source_hit": True, "time_sec": 0.5}, "hybrid": {"source_hit": True, "time_sec": 0.6}}
        ])
        self.assertIn("Source Hit Rate", legacy_md)

    def test_cosine_similarity_and_dataset_integrity(self):
        self.assertEqual(compute_cosine_similarity([1.0, 0.0], [1.0, 0.0]), 1.0)
        self.assertEqual(compute_cosine_similarity([1.0, 0.0], [-1.0, 0.0]), 0.0)

        dataset_file = Path(__file__).resolve().parent.parent / "evaluation" / "test_dataset.json"
        data = json.loads(dataset_file.read_text(encoding="utf-8"))
        self.assertEqual(len(data), 13)
        answerable_items = [d for d in data if d["answerable"]]
        unanswerable_items = [d for d in data if not d["answerable"]]
        self.assertEqual(len(answerable_items), 12)
        self.assertEqual(len(unanswerable_items), 1)
        for item in answerable_items:
            self.assertTrue(item["relevant_sources"])
            self.assertTrue(item["relevant_sections"])


if __name__ == "__main__":
    unittest.main()
