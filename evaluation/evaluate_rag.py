import argparse
import copy
import json
import os
import statistics
import tempfile
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from basic_rag.embedding_model import get_embedding_model
from basic_rag.vector_store import load_vector_store
from evaluation.metrics import (
    classify_api_error,
    compute_context_embedding_similarity,
    compute_precision_at_k,
    compute_recall_at_k,
    compute_section_precision_and_recall,
    compute_semantic_similarity,
    deduplicate_retrieved_items,
    evaluate_with_llm_judge,
    get_judge_llm,
    invoke_with_retry,
    invoke_with_retry_meta,
)
from hybrid_rag.hybrid_retriever import get_hybrid_retriever


DATASET_PATH = Path(__file__).resolve().parent / "test_dataset.json"
VALID_SYSTEMS = ("basic", "hybrid")
STAGE17_OUTPUT_PATHS = {
    False: ("stage17_decompose_false_results.json", "stage17_decompose_false_report.md"),
    True: ("stage17_decompose_true_results.json", "stage17_decompose_true_report.md"),
}
METRIC_KEYS = [
    "source_precision_at_k",
    "source_recall_at_k",
    "section_precision_at_k",
    "section_recall_at_k",
    "factual_correctness",
    "answer_semantic_similarity",
    "faithfulness",
    "context_relevance",
    "context_precision_at_k",
    "context_embedding_similarity",
    "retrieval_latency_sec",
    "generation_latency_sec",
    "total_latency_sec",
]

# Preserved for backward compatibility with callers importing EVALUATION_QUESTIONS
EVALUATION_QUESTIONS = [
    {
        "id": 1,
        "question": "How many casual leave days can an employee take annually?",
        "expected_source": "Leave_Policy.txt",
        "expected_fact": "12 casual leave days per calendar year",
    },
    {
        "id": 2,
        "question": "What is the grace period for late arrival and after what time is an employee marked late?",
        "expected_source": "Attendance_Policy.txt",
        "expected_fact": "15-minute grace period; arriving after 9:15 AM is considered late",
    },
    {
        "id": 3,
        "question": "When is an absence classified as a half-day absence?",
        "expected_source": "Attendance_Policy.txt",
        "expected_fact": "Absence exceeding four working hours, subject to manager and HR review",
    },
    {
        "id": 4,
        "question": "What is the group health insurance coverage amount for eligible employees?",
        "expected_source": "Employee_Benefits.txt",
        "expected_fact": "Up to INR 5,00,000",
    },
    {
        "id": 5,
        "question": "How much can employees claim for monthly internet reimbursement under the hybrid arrangement, and what must claims include?",
        "expected_source": "Employee_Benefits.txt",
        "expected_fact": "Up to INR 1,000 per month with valid supporting bills",
    },
    {
        "id": 6,
        "question": "What is the annual learning and certification allowance?",
        "expected_source": "Employee_Benefits.txt",
        "expected_fact": "INR 10,000 per year for relevant training/certification subject to approval",
    },
    {
        "id": 7,
        "question": "How many weeks of maternity leave are eligible employees entitled to?",
        "expected_source": "Leave_Policy.txt",
        "expected_fact": "26 weeks of maternity leave",
    },
    {
        "id": 8,
        "question": "What is the standard hybrid working schedule for office and remote days?",
        "expected_source": "Work_From_Home_Policy.txt",
        "expected_fact": "3 office working days and 2 remote working days per week",
    },
    {
        "id": 9,
        "question": "Are employees allowed to share company credentials or disclose confidential data?",
        "expected_source": "Code_of_Conduct.txt",
        "expected_fact": "No; company credentials must not be shared and confidential info must not be disclosed",
    },
    {
        "id": 10,
        "question": "What employee categories does TechNova Solutions employ and how many employees does it have?",
        "expected_source": "Employee_Handbook.txt",
        "expected_fact": "Full-time and contractual employees; approximately 500 employees",
    },
]

# Lazy handle so module import never fails in offline test environments without GROQ_API_KEY
try:
    from basic_rag.rag_chain import GROQ_MODEL, prompt, rag_chain
except ValueError:
    GROQ_MODEL = os.getenv("GROQ_MODEL", "openai/gpt-oss-20b")
    prompt = None
    rag_chain = None


def _get_active_rag_chain():
    """Return the configured LCEL RAG chain or raise a clear error if unavailable."""
    if rag_chain is not None:
        return rag_chain
    from basic_rag.rag_chain import rag_chain as loaded_chain
    return loaded_chain


def load_test_dataset(dataset_path: Path = DATASET_PATH) -> list[dict[str, Any]]:
    """Load structured HR evaluation dataset, falling back to EVALUATION_QUESTIONS."""
    if dataset_path.exists():
        return json.loads(dataset_path.read_text(encoding="utf-8"))
    return [
        {
            "id": item["id"],
            "category": "HR Policy",
            "answerable": True,
            "question": item["question"],
            "reference_answer": item["expected_fact"],
            "relevant_sources": [item["expected_source"]],
            "relevant_sections": [],
        }
        for item in EVALUATION_QUESTIONS
    ]


def format_context(docs) -> str:
    """Format retrieved LangChain Documents into a single context string."""
    return "\n\n".join(
        f"Source: {Path(doc.metadata.get('source', 'Unknown')).name}\n"
        f"Content: {doc.page_content}"
        for doc in docs
    )


def run_single_query(retriever, question: str, top_k: int = 3):
    """Preserved helper: run retrieval + LLM generation and return (answer, sources, elapsed)."""
    start_time = time.perf_counter()

    retrieved_docs = retriever.invoke(question)[:top_k]
    context = format_context(retrieved_docs)
    chain = _get_active_rag_chain()
    answer = chain.invoke({"context": context, "question": question})

    elapsed = round(time.perf_counter() - start_time, 2)
    sources = [Path(doc.metadata.get("source", "Unknown")).name for doc in retrieved_docs]

    return answer.strip(), sources, elapsed


def _utc_now_iso() -> str:
    """Return current UTC timestamp in ISO-8601 format."""
    return datetime.now(timezone.utc).isoformat()


def _atomic_write_text(path: Path, content: str) -> None:
    """Atomically write UTF-8 text via a temporary file in the same directory."""
    path.parent.mkdir(parents=True, exist_ok=True)
    fd, tmp_name = tempfile.mkstemp(prefix=f".{path.stem}_", suffix=path.suffix, dir=str(path.parent))
    tmp_path = Path(tmp_name)
    try:
        with os.fdopen(fd, "w", encoding="utf-8") as handle:
            handle.write(content)
            handle.flush()
        os.replace(tmp_path, path)
    except Exception:
        tmp_path.unlink(missing_ok=True)
        raise


def _empty_metrics_dict() -> dict[str, None]:
    """Return a schema-compatible metrics mapping with all values initialized to None."""
    return {key: None for key in METRIC_KEYS}


def _get_system_config(system_name: str | None, top_k: int, decompose: bool) -> dict[str, Any]:
    """Build configuration metadata dictionary for Basic or Hybrid evaluation entries."""
    return {
        "system": system_name,
        "top_k": top_k,
        "decompose": bool(decompose) if system_name == "hybrid" else False,
    }


def _make_not_run_system_result(
    question_id: Any = None,
    system_name: str | None = None,
    top_k: int = 3,
    decompose: bool = False,
    judge_model: str | None = None,
) -> dict[str, Any]:
    """Return a non-zero placeholder entry for unrun/skipped systems or paused items."""
    return {
        "question_id": question_id,
        "evaluated_at_utc": None,
        "llm_model": GROQ_MODEL,
        "judge_model": judge_model,
        "configuration": _get_system_config(system_name, top_k=top_k, decompose=decompose),
        "status": "not_run",
        "generation_status": "not_run",
        "judge_status": "unjudged",
        "error": None,
        "answer": None,
        "sources": [],
        "unique_sources": [],
        "duplicate_chunks": 0,
        "source_hit": None,
        "contexts": [],
        "metrics": _empty_metrics_dict(),
        "judge_details": None,
        "judge_error": None,
        "generation_attempts": 0,
        "generation_retry_count": 0,
        "judge_retry_count": 0,
        "total_retry_count": 0,
        "quota_exhausted": False,
    }


def _infer_generation_status(sys_res: dict[str, Any]) -> str:
    """Infer normalized generation status for both current and legacy result dicts."""
    gen_status = sys_res.get("generation_status")
    if gen_status in ("ok", "rate_limited", "failed", "not_run"):
        return gen_status
    status = sys_res.get("status")
    if status == "not_run":
        return "not_run"
    if status == "ok" and sys_res.get("answer"):
        return "ok"
    err = (sys_res.get("error") or "").lower()
    if status == "rate_limited" or "429" in err or "rate limit" in err:
        return "rate_limited"
    return "failed"


def _infer_judge_status(sys_res: dict[str, Any], gen_status: str | None = None) -> str:
    """Infer normalized judge status for both current and legacy result dicts."""
    judge_status = sys_res.get("judge_status")
    if judge_status in ("ok", "partial", "rate_limited", "failed", "unjudged"):
        return judge_status
    resolved_gen = gen_status or _infer_generation_status(sys_res)
    if resolved_gen != "ok" or not sys_res.get("answer"):
        return "unjudged"
    metrics = sys_res.get("metrics") or {}
    judge_err = (sys_res.get("judge_error") or "").lower()
    if "429" in judge_err or "rate limit" in judge_err or "rate_limit" in judge_err:
        return "rate_limited"
    judge_keys = ("factual_correctness", "faithfulness", "context_relevance", "context_precision_at_k")
    if judge_err:
        return "partial" if any(metrics.get(k) is not None for k in judge_keys) else "failed"
    return "ok" if all(metrics.get(k) is not None for k in judge_keys) else "unjudged"


def _is_system_entry_complete(sys_res: dict[str, Any] | None) -> bool:
    """Return True only when both answer generation and full judge scoring succeeded."""
    if not sys_res:
        return False
    gen_status = _infer_generation_status(sys_res)
    if gen_status != "ok" or not sys_res.get("answer"):
        return False
    return _infer_judge_status(sys_res, gen_status) == "ok"


def run_detailed_query(
    retriever,
    question: str,
    top_k: int = 3,
) -> dict[str, Any]:
    """Run retrieval and generation separately, measuring latencies, retry counts, and statuses."""
    retrieval_latency_sec = None
    generation_latency_sec = None
    total_latency_sec = None
    retrieved_docs = []
    sources: list[str] = []
    contexts: list[str] = []
    answer: str | None = None
    error: str | None = None
    generation_retry_count = 0
    quota_exhausted = False

    total_start = time.perf_counter()

    try:
        ret_start = time.perf_counter()
        retrieved_docs = retriever.invoke(question)[:top_k]
        retrieval_latency_sec = round(time.perf_counter() - ret_start, 4)

        sources = [Path(doc.metadata.get("source", "Unknown")).name for doc in retrieved_docs]
        contexts = [doc.page_content for doc in retrieved_docs]
    except Exception as exc:
        error = f"Retrieval failed: {exc}"
        total_latency_sec = round(time.perf_counter() - total_start, 4)
        return {
            "status": "error",
            "generation_status": "failed",
            "generation_retry_count": 0,
            "quota_exhausted": False,
            "error": error,
            "answer": None,
            "sources": sources,
            "contexts": contexts,
            "retrieval_latency_sec": retrieval_latency_sec,
            "generation_latency_sec": generation_latency_sec,
            "total_latency_sec": total_latency_sec,
        }

    try:
        context_text = format_context(retrieved_docs)
        chain = _get_active_rag_chain()
        gen_start = time.perf_counter()
        raw_answer, generation_retry_count = invoke_with_retry_meta(
            lambda: chain.invoke({"context": context_text, "question": question})
        )
        generation_latency_sec = round(time.perf_counter() - gen_start, 4)
        answer = raw_answer.strip()
        status = "ok"
        generation_status = "ok"
    except Exception as exc:
        generation_retry_count = getattr(exc, "retry_count", 0)
        kind = classify_api_error(exc)
        error = f"Generation failed: {exc}"
        if kind in ("quota_exhausted", "rate_limited"):
            status = "rate_limited"
            generation_status = "rate_limited"
            quota_exhausted = kind == "quota_exhausted"
        else:
            status = "partial_error"
            generation_status = "failed"

    total_latency_sec = round(time.perf_counter() - total_start, 4)

    return {
        "status": status,
        "generation_status": generation_status,
        "generation_retry_count": generation_retry_count,
        "quota_exhausted": quota_exhausted,
        "error": error,
        "answer": answer,
        "sources": sources,
        "contexts": contexts,
        "retrieval_latency_sec": retrieval_latency_sec,
        "generation_latency_sec": generation_latency_sec,
        "total_latency_sec": total_latency_sec,
    }


def evaluate_system_on_item(
    retriever,
    item: dict[str, Any],
    embedding_model: Any,
    judge_llm: Any,
    top_k: int = 3,
    existing_result: dict[str, Any] | None = None,
    system_name: str | None = None,
    decompose: bool = False,
) -> dict[str, Any]:
    """Run one system on one test item, or resume judge-only if generation already succeeded."""
    qid = item["id"]
    question = item["question"]
    reference_answer = item["reference_answer"]
    relevant_sources = item.get("relevant_sources", [])
    relevant_sections = item.get("relevant_sections", [])
    answerable = bool(item.get("answerable", True))
    judge_model = (
        getattr(judge_llm, "model_name", None)
        or getattr(judge_llm, "model", None)
        or (GROQ_MODEL if judge_llm is not None else None)
    )

    if existing_result is not None and _infer_generation_status(existing_result) == "ok" and existing_result.get("answer"):
        if _infer_judge_status(existing_result, "ok") == "ok":
            return copy.deepcopy(existing_result)

        updated = copy.deepcopy(existing_result)
        sources = list(updated.get("sources") or [])
        contexts = list(updated.get("contexts") or [])
        answer = updated["answer"]
        _, unique_contexts, _ = deduplicate_retrieved_items(sources, contexts)

        if unique_contexts and judge_llm is not None:
            judge_out = evaluate_with_llm_judge(
                question=question,
                reference_answer=reference_answer,
                generated_answer=answer,
                retrieved_contexts=unique_contexts,
                judge_llm=judge_llm,
                answerable=answerable,
            )
        else:
            judge_out = {
                "factual_correctness": None,
                "faithfulness": None,
                "context_relevance": None,
                "context_precision_at_k": None,
                "judge_details": None,
                "judge_error": "LLM judge unavailable",
                "judge_status": "unjudged",
                "judge_retry_count": 0,
                "judge_quota_exhausted": False,
            }

        prev_gen_retries = int(updated.get("generation_retry_count") or 0)
        prev_judge_retries = int(updated.get("judge_retry_count") or 0)
        new_judge_retries = prev_judge_retries + int(judge_out.get("judge_retry_count") or 0)

        metrics = dict(updated.get("metrics") or _empty_metrics_dict())
        metrics["factual_correctness"] = judge_out["factual_correctness"]
        metrics["faithfulness"] = judge_out["faithfulness"]
        metrics["context_relevance"] = judge_out["context_relevance"]
        metrics["context_precision_at_k"] = judge_out["context_precision_at_k"]

        updated["question_id"] = qid
        updated["evaluated_at_utc"] = _utc_now_iso()
        updated["llm_model"] = updated.get("llm_model") or GROQ_MODEL
        updated["judge_model"] = judge_model
        updated["configuration"] = updated.get("configuration") or _get_system_config(system_name, top_k=top_k, decompose=decompose)
        updated["status"] = "ok"
        updated["generation_status"] = "ok"
        updated["judge_status"] = judge_out["judge_status"]
        updated["metrics"] = metrics
        updated["judge_details"] = judge_out["judge_details"]
        updated["judge_error"] = judge_out["judge_error"]
        updated["generation_retry_count"] = prev_gen_retries
        updated["judge_retry_count"] = new_judge_retries
        updated["total_retry_count"] = prev_gen_retries + new_judge_retries
        updated["quota_exhausted"] = bool(judge_out.get("judge_quota_exhausted", False))
        return updated

    prev_attempts = int(existing_result.get("generation_attempts") or 0) if existing_result else 0
    prev_gen_retries = int(existing_result.get("generation_retry_count") or 0) if existing_result else 0

    run_output = run_detailed_query(retriever, question, top_k=top_k)
    sources = run_output["sources"]
    contexts = run_output["contexts"]
    answer = run_output["answer"]

    unique_sources, unique_contexts, duplicate_chunks = deduplicate_retrieved_items(sources, contexts)

    if run_output["status"] == "error":
        source_precision = None
        source_recall = None
        section_precision = None
        section_recall = None
        source_hit = None
    elif not answerable or not relevant_sources:
        source_precision = None
        source_recall = None
        section_precision = None
        section_recall = None
        source_hit = None
    else:
        source_precision = compute_precision_at_k(
            sources,
            relevant_sources,
            k=top_k,
            retrieved_contexts=contexts,
        )
        source_recall = compute_recall_at_k(sources, relevant_sources, k=top_k)
        section_precision, section_recall = compute_section_precision_and_recall(
            sources,
            contexts,
            relevant_sources,
            relevant_sections,
            k=top_k,
        )
        source_hit = any(src in relevant_sources for src in unique_sources)

    context_emb_sim = compute_context_embedding_similarity(question, unique_contexts, embedding_model)
    answer_sem_sim = (
        compute_semantic_similarity(answer, reference_answer, embedding_model)
        if answer
        else None
    )

    if answer and unique_contexts and judge_llm is not None:
        judge_out = evaluate_with_llm_judge(
            question=question,
            reference_answer=reference_answer,
            generated_answer=answer,
            retrieved_contexts=unique_contexts,
            judge_llm=judge_llm,
            answerable=answerable,
        )
    else:
        reason = run_output["error"] or "LLM judge unavailable"
        judge_out = {
            "factual_correctness": None,
            "faithfulness": None,
            "context_relevance": None,
            "context_precision_at_k": None,
            "judge_details": None,
            "judge_error": reason,
            "judge_status": "unjudged",
            "judge_retry_count": 0,
            "judge_quota_exhausted": False,
        }

    total_gen_retries = prev_gen_retries + int(run_output["generation_retry_count"])
    total_judge_retries = int(judge_out.get("judge_retry_count") or 0)
    quota_exhausted = bool(run_output.get("quota_exhausted", False) or judge_out.get("judge_quota_exhausted", False))

    return {
        "question_id": qid,
        "evaluated_at_utc": _utc_now_iso(),
        "llm_model": GROQ_MODEL,
        "judge_model": judge_model,
        "configuration": _get_system_config(system_name, top_k=top_k, decompose=decompose),
        "status": run_output["status"],
        "generation_status": run_output["generation_status"],
        "judge_status": judge_out["judge_status"],
        "error": run_output["error"],
        "answer": answer,
        "sources": sources,
        "unique_sources": unique_sources,
        "duplicate_chunks": duplicate_chunks,
        "source_hit": source_hit,
        "contexts": contexts,
        "metrics": {
            "source_precision_at_k": source_precision,
            "source_recall_at_k": source_recall,
            "section_precision_at_k": section_precision,
            "section_recall_at_k": section_recall,
            "factual_correctness": judge_out["factual_correctness"],
            "answer_semantic_similarity": answer_sem_sim,
            "faithfulness": judge_out["faithfulness"],
            "context_relevance": judge_out["context_relevance"],
            "context_precision_at_k": judge_out["context_precision_at_k"],
            "context_embedding_similarity": context_emb_sim,
            "retrieval_latency_sec": run_output["retrieval_latency_sec"],
            "generation_latency_sec": run_output["generation_latency_sec"],
            "total_latency_sec": run_output["total_latency_sec"],
        },
        "judge_details": judge_out["judge_details"],
        "judge_error": judge_out["judge_error"],
        "generation_attempts": prev_attempts + 1,
        "generation_retry_count": total_gen_retries,
        "judge_retry_count": total_judge_retries,
        "total_retry_count": total_gen_retries + total_judge_retries,
        "quota_exhausted": quota_exhausted,
    }


def _aggregate_stats(values: list[float | None]) -> dict[str, Any]:
    """Compute mean, median, valid_count, and applicable/missing counts over non-None values."""
    valid = [v for v in values if v is not None]
    if not valid:
        return {
            "mean": None,
            "median": None,
            "valid_count": 0,
            "missing_count": len(values),
        }
    return {
        "mean": round(sum(valid) / len(valid), 4),
        "median": round(float(statistics.median(valid)), 4),
        "valid_count": len(valid),
        "missing_count": len(values) - len(valid),
    }


def compute_summary_metrics(results: list[dict[str, Any]]) -> dict[str, Any]:
    """Aggregate summary statistics, completion statuses, and retries for Basic and Hybrid RAG."""
    summary: dict[str, Any] = {}
    for system_key in VALID_SYSTEMS:
        answerable_runs = [r for r in results if r.get("answerable", True)]
        source_hits = sum(1 for r in answerable_runs if r[system_key]["source_hit"])

        gen_counts = {"ok": 0, "rate_limited": 0, "failed": 0, "not_run": 0}
        judge_counts = {"ok": 0, "partial": 0, "rate_limited": 0, "failed": 0, "unjudged": 0}
        unjudged_with_answer = 0
        total_gen_retries = 0
        total_judge_retries = 0

        for r in results:
            sys_entry = r[system_key]
            g_status = _infer_generation_status(sys_entry)
            j_status = _infer_judge_status(sys_entry, g_status)
            gen_counts[g_status] = gen_counts.get(g_status, 0) + 1
            judge_counts[j_status] = judge_counts.get(j_status, 0) + 1
            if g_status == "ok" and j_status != "ok":
                unjudged_with_answer += 1
            total_gen_retries += int(sys_entry.get("generation_retry_count") or 0)
            total_judge_retries += int(sys_entry.get("judge_retry_count") or 0)

        sys_summary: dict[str, Any] = {
            "total_questions": len(results),
            "answerable_questions": len(answerable_runs),
            "successful_runs": sum(1 for r in results if r[system_key]["status"] == "ok"),
            "source_hits": source_hits,
            "total_duplicate_chunks": sum(r[system_key].get("duplicate_chunks", 0) for r in results),
            "generation_status_counts": gen_counts,
            "judge_status_counts": judge_counts,
            "unjudged_with_answer_count": unjudged_with_answer,
            "total_generation_retries": total_gen_retries,
            "total_judge_retries": total_judge_retries,
            "total_retries": total_gen_retries + total_judge_retries,
            "metrics": {},
        }
        for key in METRIC_KEYS:
            vals = [r[system_key]["metrics"].get(key) for r in results]
            sys_summary["metrics"][key] = _aggregate_stats(vals)
        summary[system_key] = sys_summary
    return summary


def _fmt_metric(value: float | None, is_time: bool = False) -> str:
    """Format a metric value or return N/A when unavailable."""
    if value is None:
        return "N/A"
    return f"{value:.3f}s" if is_time else f"{value:.2f}"


def build_markdown_report(evaluation_data: dict[str, Any] | list[dict[str, Any]]) -> str:
    """Create a readable Markdown evaluation report.

    Accepts either the full structured evaluation dictionary or a legacy results list.
    """
    if isinstance(evaluation_data, list):
        results = evaluation_data
        total = len(results)
        basic_hits = sum(1 for r in results if r["basic"]["source_hit"])
        hybrid_hits = sum(1 for r in results if r["hybrid"]["source_hit"])
        avg_basic_time = round(sum(r["basic"]["time_sec"] for r in results) / total, 2) if total else 0.0
        avg_hybrid_time = round(sum(r["hybrid"]["time_sec"] for r in results) / total, 2) if total else 0.0
        return "\n".join([
            "# Basic RAG vs. Hybrid RAG — Evaluation Report",
            "",
            f"- **Source Hit Rate**: Basic {basic_hits}/{total}, Hybrid {hybrid_hits}/{total}",
            f"- **Avg Total Time**: Basic {avg_basic_time}s, Hybrid {avg_hybrid_time}s",
        ])

    meta = evaluation_data["metadata"]
    summary = evaluation_data["summary"]
    results = evaluation_data["results"]
    total = meta["dataset_size"]
    answerable_total = summary["basic"]["answerable_questions"]
    k = meta["top_k"]
    active_systems = meta.get("active_systems", list(VALID_SYSTEMS))

    b_m = summary["basic"]["metrics"]
    h_m = summary["hybrid"]["metrics"]
    b_gen = summary["basic"].get("generation_status_counts", {})
    h_gen = summary["hybrid"].get("generation_status_counts", {})
    b_judge = summary["basic"].get("judge_status_counts", {})
    h_judge = summary["hybrid"].get("judge_status_counts", {})

    def summary_cell(entry: dict[str, Any], is_time: bool = False, show_median: bool = False) -> str:
        mean_str = _fmt_metric(entry["mean"], is_time=is_time)
        if show_median and entry["median"] is not None:
            med_str = _fmt_metric(entry["median"], is_time=is_time)
            text = f"{mean_str} (med {med_str})"
        else:
            text = mean_str
        if entry["valid_count"] < total:
            text = f"{text} [{entry['valid_count']}/{total}]"
        return text

    def status_summary_cell(counts: dict[str, int], keys: tuple[str, ...]) -> str:
        return " / ".join(f"{name}={counts.get(name, 0)}" for name in keys)

    lines = [
        "# TechNova HR Policy Assistant — Audited RAG Evaluation Report",
        "",
        f"- **Evaluated At (UTC)**: `{meta['evaluated_at_utc']}`",
        f"- **Dataset**: `{meta['dataset_path']}` ({total} questions; {answerable_total} answerable, {total - answerable_total} out-of-scope)",
        f"- **Active Systems**: `{', '.join(active_systems)}`",
        f"- **Top-K Retrieved Chunks**: `{k}` (retriever warm-up performed before timing; API sleep excluded)",
        f"- **Hybrid Query Decomposition**: `{meta.get('hybrid_decompose', False)}`",
        f"- **Resume Mode**: `{meta.get('resume_mode', False)}` (skipped completed on resume: `{meta.get('resumed_skipped_items', 0)}`)",
        f"- **Stopped Early Due to Quota**: `{meta.get('stopped_early_due_to_quota', False)}`",
        f"- **Generator & Judge LLM**: `{meta['llm_model']}` (Groq, `temperature=0`)",
        f"- **Embedding Model**: `{meta['embedding_model']}`",
        "",
        "## 1. Summary Comparison: Basic RAG vs. Hybrid RAG",
        "",
        "| Metric Category | Metric | Basic RAG (ChromaDB) | Hybrid RAG (BM25 + ChromaDB) |",
        "| :--- | :--- | :---: | :---: |",
        f"| **Execution** | Successful End-to-End Runs | {summary['basic']['successful_runs']}/{total} | {summary['hybrid']['successful_runs']}/{total} |",
        f"| **Execution** | Generation States | {status_summary_cell(b_gen, ('ok', 'rate_limited', 'failed', 'not_run'))} | {status_summary_cell(h_gen, ('ok', 'rate_limited', 'failed', 'not_run'))} |",
        f"| **Execution** | Judge States | {status_summary_cell(b_judge, ('ok', 'partial', 'rate_limited', 'failed', 'unjudged'))} | {status_summary_cell(h_judge, ('ok', 'partial', 'rate_limited', 'failed', 'unjudged'))} |",
        f"| **Execution** | API Retries (Gen / Judge) | {summary['basic'].get('total_generation_retries', 0)} / {summary['basic'].get('total_judge_retries', 0)} | {summary['hybrid'].get('total_generation_retries', 0)} / {summary['hybrid'].get('total_judge_retries', 0)} |",
        f"| **Retrieval (Source)** | Source Hit@{k} (answerable) | {summary['basic']['source_hits']}/{answerable_total} | {summary['hybrid']['source_hits']}/{answerable_total} |",
        f"| **Retrieval (Source)** | Source Precision@{k} (deduped chunks) | {summary_cell(b_m['source_precision_at_k'])} | {summary_cell(h_m['source_precision_at_k'])} |",
        f"| **Retrieval (Source)** | Source Recall@{k} | {summary_cell(b_m['source_recall_at_k'])} | {summary_cell(h_m['source_recall_at_k'])} |",
        f"| **Retrieval (Section)** | Section Precision@{k} | {summary_cell(b_m['section_precision_at_k'])} | {summary_cell(h_m['section_precision_at_k'])} |",
        f"| **Retrieval (Section)** | Section Recall@{k} | {summary_cell(b_m['section_recall_at_k'])} | {summary_cell(h_m['section_recall_at_k'])} |",
        f"| **Answer Quality** | Factual Answer Correctness (Atomic F1) | {summary_cell(b_m['factual_correctness'])} | {summary_cell(h_m['factual_correctness'])} |",
        f"| **Similarity (Separate)** | Answer Semantic Similarity (MiniLM cosine) | {summary_cell(b_m['answer_semantic_similarity'])} | {summary_cell(h_m['answer_semantic_similarity'])} |",
        f"| **Grounding** | Faithfulness (context-supported + valid abstention) | {summary_cell(b_m['faithfulness'])} | {summary_cell(h_m['faithfulness'])} |",
        f"| **Context Quality** | Context Relevance (LLM Judge) | {summary_cell(b_m['context_relevance'])} | {summary_cell(h_m['context_relevance'])} |",
        f"| **Context Quality** | Context Precision@{k} (MAP) | {summary_cell(b_m['context_precision_at_k'])} | {summary_cell(h_m['context_precision_at_k'])} |",
        f"| **Context Quality** | Context Embedding Similarity | {summary_cell(b_m['context_embedding_similarity'])} | {summary_cell(h_m['context_embedding_similarity'])} |",
        f"| **Latency** | Retrieval Latency (warm) | {summary_cell(b_m['retrieval_latency_sec'], is_time=True, show_median=True)} | {summary_cell(h_m['retrieval_latency_sec'], is_time=True, show_median=True)} |",
        f"| **Latency** | Generation Latency (incl. retries) | {summary_cell(b_m['generation_latency_sec'], is_time=True, show_median=True)} | {summary_cell(h_m['generation_latency_sec'], is_time=True, show_median=True)} |",
        f"| **Latency** | Total Response Latency | {summary_cell(b_m['total_latency_sec'], is_time=True, show_median=True)} | {summary_cell(h_m['total_latency_sec'], is_time=True, show_median=True)} |",
        "",
        "## 2. Per-Question Metrics Comparison",
        "",
        f"| # | Category | Basic Sec P@{k} / R@{k} | Basic Fact / SemSim / Faith / Rel | Basic Ret / Total | Hybrid Sec P@{k} / R@{k} | Hybrid Fact / SemSim / Faith / Rel | Hybrid Ret / Total | Hybrid States (Gen/Judge) |",
        "| :---: | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |",
    ]

    for r in results:
        bm = r["basic"]["metrics"]
        hm = r["hybrid"]["metrics"]
        b_sec = f"{_fmt_metric(bm['section_precision_at_k'])} / {_fmt_metric(bm['section_recall_at_k'])}"
        h_sec = f"{_fmt_metric(hm['section_precision_at_k'])} / {_fmt_metric(hm['section_recall_at_k'])}"
        b_qual = f"{_fmt_metric(bm['factual_correctness'])} / {_fmt_metric(bm['answer_semantic_similarity'])} / {_fmt_metric(bm['faithfulness'])} / {_fmt_metric(bm['context_relevance'])}"
        h_qual = f"{_fmt_metric(hm['factual_correctness'])} / {_fmt_metric(hm['answer_semantic_similarity'])} / {_fmt_metric(hm['faithfulness'])} / {_fmt_metric(hm['context_relevance'])}"
        b_lat = f"{_fmt_metric(bm['retrieval_latency_sec'], True)} / {_fmt_metric(bm['total_latency_sec'], True)}"
        h_lat = f"{_fmt_metric(hm['retrieval_latency_sec'], True)} / {_fmt_metric(hm['total_latency_sec'], True)}"
        h_states = f"{_infer_generation_status(r['hybrid'])} / {_infer_judge_status(r['hybrid'])}"
        lines.append(
            f"| {r['id']} | {r['category']} | {b_sec} | {b_qual} | {b_lat} | {h_sec} | {h_qual} | {h_lat} | {h_states} |"
        )

    failures = []
    for r in results:
        for sys_name in active_systems:
            sys_res = r[sys_name]
            g_status = _infer_generation_status(sys_res)
            j_status = _infer_judge_status(sys_res, g_status)
            if g_status == "not_run":
                failures.append(f"- Q{r['id']} ({sys_name}): not_run (pending resume or stopped early)")
                continue
            if sys_res.get("error"):
                failures.append(f"- Q{r['id']} ({sys_name} gen={g_status}): {sys_res['error']}")
            if sys_res.get("judge_error") and sys_res.get("judge_error") != sys_res.get("error"):
                failures.append(f"- Q{r['id']} ({sys_name} judge={j_status}): {sys_res['judge_error']}")

    lines.extend(["", "## 3. Metrics Not Calculated / Errors", ""])
    if failures:
        lines.extend(failures)
    else:
        lines.append("All applicable metrics were calculated successfully with zero execution errors. (Note: IR Precision@K and Recall@K are intentionally `N/A` for out-of-scope Q13 because `relevant_sources` is empty.)")

    lines.extend(["", "## 4. Detailed Question-by-Question Breakdown", ""])
    for r in results:
        bm = r["basic"]["metrics"]
        hm = r["hybrid"]["metrics"]
        rel_src = ", ".join(r["relevant_sources"]) if r["relevant_sources"] else "None (out-of-scope)"
        rel_sec = ", ".join(r["relevant_sections"]) if r["relevant_sections"] else "None"
        b_states = f"gen={_infer_generation_status(r['basic'])}, judge={_infer_judge_status(r['basic'])}"
        h_states = f"gen={_infer_generation_status(r['hybrid'])}, judge={_infer_judge_status(r['hybrid'])}"
        lines.extend([
            f"### Q{r['id']}: {r['question']}",
            f"- **Answerable**: `{r['answerable']}` | **Relevant Sources**: `{rel_src}` | **Relevant Sections**: `{rel_sec}`",
            f"- **Reference Answer**: {r['reference_answer']}",
            f"- **Basic RAG** ({b_states} | `{', '.join(r['basic']['sources'])}` | SecP@{k}={_fmt_metric(bm['section_precision_at_k'])}, SecR@{k}={_fmt_metric(bm['section_recall_at_k'])}, Fact={_fmt_metric(bm['factual_correctness'])}, SemSim={_fmt_metric(bm['answer_semantic_similarity'])}, Faith={_fmt_metric(bm['faithfulness'])}, Rel={_fmt_metric(bm['context_relevance'])}, Ret={_fmt_metric(bm['retrieval_latency_sec'], True)}, Total={_fmt_metric(bm['total_latency_sec'], True)}):",
            f"  > {r['basic']['answer'] or 'N/A'}",
            f"- **Hybrid RAG** ({h_states} | `{', '.join(r['hybrid']['sources'])}` | SecP@{k}={_fmt_metric(hm['section_precision_at_k'])}, SecR@{k}={_fmt_metric(hm['section_recall_at_k'])}, Fact={_fmt_metric(hm['factual_correctness'])}, SemSim={_fmt_metric(hm['answer_semantic_similarity'])}, Faith={_fmt_metric(hm['faithfulness'])}, Rel={_fmt_metric(hm['context_relevance'])}, Ret={_fmt_metric(hm['retrieval_latency_sec'], True)}, Total={_fmt_metric(hm['total_latency_sec'], True)}):",
            f"  > {r['hybrid']['answer'] or 'N/A'}",
            "",
        ])

    return "\n".join(lines)


def _validate_resume_checkpoint(
    prior_data: dict[str, Any],
    top_k: int,
    decompose: bool,
    active_systems: tuple[str, ...],
    dataset_name: str,
) -> dict[Any, dict[str, Any]]:
    """Validate that an existing checkpoint matches current configuration before resuming."""
    prior_meta = prior_data.get("metadata", {})
    prior_decompose = bool(prior_meta.get("hybrid_decompose", False))
    if prior_decompose != bool(decompose):
        raise ValueError(
            f"Configuration mismatch on resume: checkpoint has hybrid_decompose={prior_decompose}, "
            f"but requested decompose={bool(decompose)}."
        )
    if int(prior_meta.get("top_k", top_k)) != int(top_k):
        raise ValueError(
            f"Configuration mismatch on resume: checkpoint has top_k={prior_meta.get('top_k')}, "
            f"but requested top_k={top_k}."
        )
    if str(prior_meta.get("llm_model", GROQ_MODEL)) != str(GROQ_MODEL):
        raise ValueError(
            f"Configuration mismatch on resume: checkpoint has llm_model={prior_meta.get('llm_model')}, "
            f"but current model is {GROQ_MODEL}."
        )
    prior_systems = list(prior_meta.get("active_systems", list(VALID_SYSTEMS)))
    if prior_systems != list(active_systems):
        raise ValueError(
            f"Configuration mismatch on resume: checkpoint has active_systems={prior_systems}, "
            f"but requested systems={list(active_systems)}."
        )
    if str(prior_meta.get("dataset_path", dataset_name)) != str(dataset_name):
        raise ValueError(
            f"Configuration mismatch on resume: checkpoint has dataset_path={prior_meta.get('dataset_path')}, "
            f"but current dataset is {dataset_name}."
        )

    prior_by_id: dict[Any, dict[str, Any]] = {}
    for entry in prior_data.get("results", []):
        if "id" in entry:
            prior_by_id[entry["id"]] = entry
    return prior_by_id


def _build_evaluation_payload(
    results: list[dict[str, Any]],
    top_k: int,
    decompose: bool,
    active_systems: tuple[str, ...],
    judge_init_error: str | None,
    judge_model: str | None,
    resume: bool,
    resumed_skipped_items: int,
    stopped_early_due_to_quota: bool,
    stopped_at_question_id: Any,
    quota_stop_reason: str | None,
    warmup_performed: bool,
) -> dict[str, Any]:
    """Assemble full structured evaluation dictionary and summary statistics."""
    summary = compute_summary_metrics(results)
    return {
        "metadata": {
            "evaluated_at_utc": _utc_now_iso(),
            "dataset_path": str(DATASET_PATH.name),
            "dataset_size": len(results),
            "top_k": top_k,
            "active_systems": list(active_systems),
            "hybrid_decompose": decompose,
            "resume_mode": bool(resume),
            "resumed_skipped_items": resumed_skipped_items,
            "stopped_early_due_to_quota": stopped_early_due_to_quota,
            "stopped_at_question_id": stopped_at_question_id,
            "quota_stop_reason": quota_stop_reason,
            "llm_model": GROQ_MODEL,
            "judge_model": judge_model,
            "embedding_model": "sentence-transformers/all-MiniLM-L6-v2",
            "warmup_performed": warmup_performed,
            "judge_init_error": judge_init_error,
        },
        "summary": summary,
        "results": results,
    }


def _persist_outputs(json_path: Path, md_path: Path, evaluation_data: dict[str, Any]) -> None:
    """Persist JSON results and Markdown report atomically."""
    _atomic_write_text(json_path, json.dumps(evaluation_data, indent=2))
    _atomic_write_text(md_path, build_markdown_report(evaluation_data))


def main(
    top_k: int = 3,
    sleep_sec: float = 1.5,
    decompose: bool = False,
    json_filename: str = "evaluation_results.json",
    report_filename: str = "evaluation_report.md",
    resume: bool = False,
    systems: tuple[str, ...] = ("basic", "hybrid"),
    stop_on_quota: bool | None = None,
):
    """Run audited Basic/Hybrid RAG evaluation with optional resumable checkpointing."""
    active_systems = tuple(systems)
    if not active_systems or any(sys_name not in VALID_SYSTEMS for sys_name in active_systems):
        raise ValueError(f"systems must be a non-empty subset of {VALID_SYSTEMS}; got {systems}")

    effective_stop_on_quota = bool(resume if stop_on_quota is None else stop_on_quota)
    dataset = load_test_dataset()

    out_dir = Path(__file__).resolve().parent
    json_path = out_dir / json_filename
    md_path = out_dir / report_filename

    prior_by_id: dict[Any, dict[str, Any]] = {}
    if resume and json_path.exists():
        prior_data = json.loads(json_path.read_text(encoding="utf-8"))
        prior_by_id = _validate_resume_checkpoint(
            prior_data=prior_data,
            top_k=top_k,
            decompose=decompose,
            active_systems=active_systems,
            dataset_name=str(DATASET_PATH.name),
        )

    judge_init_error = None
    try:
        judge_llm = get_judge_llm()
    except Exception as exc:
        judge_llm = None
        judge_init_error = str(exc)
        print(f"WARNING: Judge LLM could not be initialized: {judge_init_error}")

    judge_model = (
        getattr(judge_llm, "model_name", None)
        or getattr(judge_llm, "model", None)
        or (GROQ_MODEL if judge_llm is not None else None)
    )

    ordered_results: list[dict[str, Any]] = []
    for item in dataset:
        qid = item["id"]
        relevant_sources = item.get("relevant_sources", [])
        prior_entry = copy.deepcopy(prior_by_id.get(qid)) if resume and qid in prior_by_id else None
        if prior_entry is not None:
            for sys_name in VALID_SYSTEMS:
                prior_entry.setdefault(
                    sys_name,
                    _make_not_run_system_result(
                        question_id=qid,
                        system_name=sys_name,
                        top_k=top_k,
                        decompose=decompose,
                        judge_model=judge_model,
                    ),
                )
            ordered_results.append(prior_entry)
        else:
            ordered_results.append({
                "id": qid,
                "category": item.get("category", "HR Policy"),
                "answerable": bool(item.get("answerable", True)),
                "question": item["question"],
                "reference_answer": item["reference_answer"],
                "relevant_sources": relevant_sources,
                "relevant_sections": item.get("relevant_sections", []),
                "expected_source": relevant_sources[0] if relevant_sources else None,
                "expected_fact": item["reference_answer"],
                "basic": _make_not_run_system_result(
                    question_id=qid,
                    system_name="basic",
                    top_k=top_k,
                    decompose=False,
                    judge_model=judge_model,
                ),
                "hybrid": _make_not_run_system_result(
                    question_id=qid,
                    system_name="hybrid",
                    top_k=top_k,
                    decompose=decompose,
                    judge_model=judge_model,
                ),
            })

    has_pending = (
        not resume
        or any(
            not all(_is_system_entry_complete(entry[sys_name]) for sys_name in active_systems)
            for entry in ordered_results
        )
    )

    embedding_model = None
    basic_retriever = None
    hybrid_retriever = None
    warmup_performed = False

    if has_pending:
        print("Loading embedding model, ChromaDB vector store, Hybrid Retriever, and Judge LLM...")
        embedding_model = get_embedding_model()
        if "basic" in active_systems:
            vector_store = load_vector_store()
            basic_retriever = vector_store.as_retriever(search_kwargs={"k": top_k})
            _ = basic_retriever.invoke("warm up query")
        if "hybrid" in active_systems:
            hybrid_retriever = get_hybrid_retriever(k=top_k, decompose=decompose)
            _ = hybrid_retriever.invoke("warm up query")
        warmup_performed = True
    else:
        print(f"All {len(dataset)} items in {json_path.name} already complete; skipping model/API execution.")

    retrievers = {
        "basic": basic_retriever,
        "hybrid": hybrid_retriever,
    }

    resumed_skipped_items = 0
    stopped_early_due_to_quota = False
    stopped_at_question_id = None
    quota_stop_reason = None

    print(f"\nRunning {len(dataset)}-question audited evaluation (K={top_k}, systems={active_systems}, resume={resume})...")
    for idx, item in enumerate(dataset):
        qid = item["id"]
        row = ordered_results[idx]

        if resume and all(_is_system_entry_complete(row[sys_name]) for sys_name in active_systems):
            resumed_skipped_items += 1
            print(f"[{qid}/{len(dataset)}] Skipping completed item: {item['question']}")
            continue

        print(f"[{qid}/{len(dataset)}] {item['question']}")
        for sys_name in active_systems:
            existing_sys = row[sys_name] if resume else None
            if resume and _is_system_entry_complete(existing_sys):
                continue

            eval_entry = evaluate_system_on_item(
                retriever=retrievers[sys_name],
                item=item,
                embedding_model=embedding_model,
                judge_llm=judge_llm,
                top_k=top_k,
                existing_result=existing_sys,
                system_name=sys_name,
                decompose=decompose if sys_name == "hybrid" else False,
            )
            row[sys_name] = eval_entry

            if eval_entry.get("quota_exhausted") and effective_stop_on_quota:
                stopped_early_due_to_quota = True
                stopped_at_question_id = qid
                quota_stop_reason = eval_entry.get("judge_error") or eval_entry.get("error")
                print(f"STOPPING EARLY at Q{qid} ({sys_name}): quota exhausted.")

            if resume:
                checkpoint_data = _build_evaluation_payload(
                    results=ordered_results,
                    top_k=top_k,
                    decompose=decompose,
                    active_systems=active_systems,
                    judge_init_error=judge_init_error,
                    judge_model=judge_model,
                    resume=resume,
                    resumed_skipped_items=resumed_skipped_items,
                    stopped_early_due_to_quota=stopped_early_due_to_quota,
                    stopped_at_question_id=stopped_at_question_id,
                    quota_stop_reason=quota_stop_reason,
                    warmup_performed=warmup_performed,
                )
                _persist_outputs(json_path, md_path, checkpoint_data)

            if stopped_early_due_to_quota:
                break

            if sleep_sec > 0:
                time.sleep(sleep_sec)

        if stopped_early_due_to_quota:
            break

    evaluation_data = _build_evaluation_payload(
        results=ordered_results,
        top_k=top_k,
        decompose=decompose,
        active_systems=active_systems,
        judge_init_error=judge_init_error,
        judge_model=judge_model,
        resume=resume,
        resumed_skipped_items=resumed_skipped_items,
        stopped_early_due_to_quota=stopped_early_due_to_quota,
        stopped_at_question_id=stopped_at_question_id,
        quota_stop_reason=quota_stop_reason,
        warmup_performed=warmup_performed,
    )
    _persist_outputs(json_path, md_path, evaluation_data)

    summary = evaluation_data["summary"]
    b_m = summary["basic"]["metrics"]
    h_m = summary["hybrid"]["metrics"]

    print("\n" + "=" * 72)
    print("AUDITED EVALUATION SUMMARY")
    print("=" * 72)
    print(f"Questions evaluated: {len(dataset)} | K={top_k} | Systems={active_systems}")
    print(
        f"Basic RAG  -> SrcP@{top_k}: {_fmt_metric(b_m['source_precision_at_k']['mean'])}, "
        f"SrcR@{top_k}: {_fmt_metric(b_m['source_recall_at_k']['mean'])}, "
        f"SecP@{top_k}: {_fmt_metric(b_m['section_precision_at_k']['mean'])}, "
        f"SecR@{top_k}: {_fmt_metric(b_m['section_recall_at_k']['mean'])}, "
        f"Fact: {_fmt_metric(b_m['factual_correctness']['mean'])}, "
        f"SemSim: {_fmt_metric(b_m['answer_semantic_similarity']['mean'])}, "
        f"Faith: {_fmt_metric(b_m['faithfulness']['mean'])}, "
        f"Rel: {_fmt_metric(b_m['context_relevance']['mean'])}, "
        f"Ret: {_fmt_metric(b_m['retrieval_latency_sec']['mean'], True)}, "
        f"Total: {_fmt_metric(b_m['total_latency_sec']['mean'], True)}"
    )
    print(
        f"Hybrid RAG -> SrcP@{top_k}: {_fmt_metric(h_m['source_precision_at_k']['mean'])}, "
        f"SrcR@{top_k}: {_fmt_metric(h_m['source_recall_at_k']['mean'])}, "
        f"SecP@{top_k}: {_fmt_metric(h_m['section_precision_at_k']['mean'])}, "
        f"SecR@{top_k}: {_fmt_metric(h_m['section_recall_at_k']['mean'])}, "
        f"Fact: {_fmt_metric(h_m['factual_correctness']['mean'])}, "
        f"SemSim: {_fmt_metric(h_m['answer_semantic_similarity']['mean'])}, "
        f"Faith: {_fmt_metric(h_m['faithfulness']['mean'])}, "
        f"Rel: {_fmt_metric(h_m['context_relevance']['mean'])}, "
        f"Ret: {_fmt_metric(h_m['retrieval_latency_sec']['mean'], True)}, "
        f"Total: {_fmt_metric(h_m['total_latency_sec']['mean'], True)}"
    )
    print("=" * 72)
    print(f"Saved JSON results to: {json_path}")
    print(f"Saved Markdown report to: {md_path}")

    return evaluation_data


def run_paired_hybrid_evaluation(
    top_k: int = 3,
    sleep_sec: float = 1.5,
    resume: bool = True,
    stop_on_quota: bool = True,
    systems: tuple[str, ...] = ("hybrid",),
    false_json_filename: str = STAGE17_OUTPUT_PATHS[False][0],
    false_report_filename: str = STAGE17_OUTPUT_PATHS[False][1],
    true_json_filename: str = STAGE17_OUTPUT_PATHS[True][0],
    true_report_filename: str = STAGE17_OUTPUT_PATHS[True][1],
) -> dict[str, dict[str, Any]]:
    """Run paired Hybrid RAG evaluation for decompose=False and decompose=True into isolated paths."""
    if false_json_filename == true_json_filename or false_report_filename == true_report_filename:
        raise ValueError("Paired configurations must write to separate JSON and Markdown paths.")

    out: dict[str, dict[str, Any]] = {}
    out["decompose_false"] = main(
        top_k=top_k,
        sleep_sec=sleep_sec,
        decompose=False,
        json_filename=false_json_filename,
        report_filename=false_report_filename,
        resume=resume,
        systems=systems,
        stop_on_quota=stop_on_quota,
    )
    if stop_on_quota and out["decompose_false"]["metadata"].get("stopped_early_due_to_quota"):
        print("Quota exhausted during decompose=False run; halting before decompose=True run.")
        return out

    out["decompose_true"] = main(
        top_k=top_k,
        sleep_sec=sleep_sec,
        decompose=True,
        json_filename=true_json_filename,
        report_filename=true_report_filename,
        resume=resume,
        systems=systems,
        stop_on_quota=stop_on_quota,
    )
    return out


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Run audited RAG evaluation.")
    parser.add_argument("--paired", action="store_true", help="Run paired Stage 17 Hybrid evaluation (decompose=False and True).")
    parser.add_argument("--resume", action="store_true", help="Enable resumable checkpointing and early quota stop.")
    parser.add_argument("--decompose", action="store_true", help="Enable compound-query decomposition for Hybrid RAG.")
    parser.add_argument("--top-k", type=int, default=3)
    parser.add_argument("--sleep-sec", type=float, default=1.5)
    parser.add_argument("--systems", nargs="+", default=["basic", "hybrid"], choices=["basic", "hybrid"])
    parser.add_argument("--json-filename", default="evaluation_results.json")
    parser.add_argument("--report-filename", default="evaluation_report.md")
    args = parser.parse_args()

    if args.paired:
        run_paired_hybrid_evaluation(
            top_k=args.top_k,
            sleep_sec=args.sleep_sec,
            resume=True if args.resume else True,
            systems=tuple(args.systems) if args.systems != ["basic", "hybrid"] else ("hybrid",),
        )
    else:
        main(
            top_k=args.top_k,
            sleep_sec=args.sleep_sec,
            decompose=args.decompose,
            json_filename=args.json_filename,
            report_filename=args.report_filename,
            resume=args.resume,
            systems=tuple(args.systems),
        )
