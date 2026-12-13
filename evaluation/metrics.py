import json
import os
import re
import time
from pathlib import Path
from typing import Any

import numpy as np
from dotenv import load_dotenv
from langchain_core.prompts import ChatPromptTemplate
from langchain_groq import ChatGroq


load_dotenv()

JUDGE_PROMPT = ChatPromptTemplate.from_messages([
    (
        "system",
        (
            "You are a strict, impartial RAG evaluation judge. "
            "Evaluate the RAG output using ONLY the provided question, reference answer, and retrieved contexts. "
            "Respond with a single valid JSON object and NO markdown or extra text.\n\n"
            "Required JSON schema:\n"
            "{{\n"
            '  "tp_facts": <int >= 0, atomic facts in Reference Answer accurately stated in Generated Answer>,\n'
            '  "fp_facts": <int >= 0, atomic facts in Generated Answer that contradict Reference Answer, use wrong numbers, or add wrong/unsupported policy assertions>,\n'
            '  "fn_facts": <int >= 0, key atomic facts from Reference Answer omitted from Generated Answer>,\n'
            '  "contradiction_detected": <true or false>,\n'
            '  "answer_correctness_reason": "<brief reason>",\n'
            '  "supported_claims": <int >= 0, policy claims in Generated Answer directly supported by Retrieved Contexts>,\n'
            '  "unsupported_claims": <int >= 0, policy claims in Generated Answer NOT supported by or contradicting Retrieved Contexts (including falsely claiming info is missing when it IS in Retrieved Contexts)>,\n'
            '  "valid_abstention_claims": <int >= 0, honest statements that Retrieved Contexts lack specific information when those contexts genuinely do not contain it>,\n'
            '  "faithfulness_reason": "<brief reason>",\n'
            '  "relevant_context_indices": [<1-based indices of retrieved chunks that contain information directly useful to answer the question>],\n'
            '  "context_relevance_reason": "<brief reason>"\n'
            "}}\n\n"
            "Strict evaluation rules:\n"
            "1. Factual correctness vs Reference Answer:\n"
            "   - Break Reference Answer into key atomic facts (numbers, conditions, eligibility, approvals, prohibitions).\n"
            "   - Wrong numbers (e.g., 24 instead of 12) or opposite rules (e.g., allowed instead of prohibited) MUST set contradiction_detected=true and increment fp_facts and fn_facts.\n"
            "   - Paraphrasing with accurate meaning counts as tp_facts.\n"
            "   - If answerable is false (out-of-scope question absent from policies): if Generated Answer states the information is unavailable and invents NO policy rules, set tp_facts=1, fp_facts=0, fn_facts=0, contradiction_detected=false; if it fabricates a policy rule, set tp_facts=0, fp_facts=1, fn_facts=1, contradiction_detected=true.\n"
            "2. Faithfulness vs Retrieved Contexts:\n"
            "   - Compare Generated Answer ONLY against Retrieved Contexts (NOT Reference Answer).\n"
            "   - Count supported_claims, unsupported_claims (hallucinations, wrong numbers, or contradictions against Retrieved Contexts), and valid_abstention_claims (truthfully stating missing context when Retrieved Contexts actually lack that information).\n"
            "3. Context Relevance:\n"
            "   - Include a chunk index ONLY if that chunk contains substantive information useful to answer the question (ignore stray trailing headings with no body text)."
        ),
    ),
    (
        "human",
        (
            "Answerable from HR Dataset: {answerable}\n\n"
            "Question:\n{question}\n\n"
            "Reference Answer:\n{reference_answer}\n\n"
            "Generated Answer:\n{generated_answer}\n\n"
            "Retrieved Contexts ({num_contexts} unique chunks):\n{formatted_contexts}\n\n"
            "Return ONLY the JSON object."
        ),
    ),
])


def deduplicate_retrieved_items(
    sources: list[str],
    contexts: list[str],
) -> tuple[list[str], list[str], int]:
    """Remove duplicate chunks while preserving rank order.

    Returns (unique_sources, unique_contexts, duplicate_count).
    """
    seen: set[tuple[str, str]] = set()
    unique_sources: list[str] = []
    unique_contexts: list[str] = []
    duplicate_count = 0

    for src, ctx in zip(sources, contexts):
        key = (src, re.sub(r"\s+", " ", ctx.strip()))
        if key in seen:
            duplicate_count += 1
            continue
        seen.add(key)
        unique_sources.append(src)
        unique_contexts.append(ctx)

    return unique_sources, unique_contexts, duplicate_count


def chunk_matches_section(chunk_text: str, section_heading: str) -> bool:
    """Return True if a chunk contains the section heading AND substantive body text under it."""
    if not chunk_text or not section_heading:
        return False
    lines = [line.strip() for line in chunk_text.splitlines() if line.strip()]
    target = section_heading.strip().upper()
    for idx, line in enumerate(lines):
        if target in line.upper():
            # Require at least one following content line so stranded trailing headers do not count
            return idx < len(lines) - 1
    return False


def compute_precision_at_k(
    retrieved_sources: list[str],
    relevant_sources: list[str],
    k: int = 3,
    retrieved_contexts: list[str] | None = None,
) -> float | None:
    """Compute source-level Precision@K over unique top-K retrieved chunks.

    Returns None when k <= 0 or relevant_sources is empty (out-of-scope/unanswerable).
    When retrieved_contexts is supplied, exact duplicate chunks are collapsed first
    so duplicate chunks cannot artificially inflate Precision@K.
    """
    if k <= 0 or not relevant_sources:
        return None
    top_sources = retrieved_sources[:k]
    if retrieved_contexts is not None:
        top_sources, _, _ = deduplicate_retrieved_items(top_sources, retrieved_contexts[:k])
    if not top_sources:
        return 0.0
    relevant_set = set(relevant_sources)
    hits = sum(1 for src in top_sources if src in relevant_set)
    return round(hits / len(top_sources), 4)


def compute_recall_at_k(
    retrieved_sources: list[str],
    relevant_sources: list[str],
    k: int = 3,
) -> float | None:
    """Compute source-level Recall@K as fraction of unique relevant sources in top-K."""
    relevant_set = set(relevant_sources)
    if k <= 0 or not relevant_set:
        return None
    top_k_set = set(retrieved_sources[:k])
    found = len(top_k_set & relevant_set)
    return round(found / len(relevant_set), 4)


def compute_section_precision_and_recall(
    retrieved_sources: list[str],
    retrieved_contexts: list[str],
    relevant_sources: list[str],
    relevant_sections: list[str],
    k: int = 3,
) -> tuple[float | None, float | None]:
    """Compute section-level Precision@K and Recall@K over deduplicated top-K chunks."""
    if k <= 0 or not relevant_sources or not relevant_sections:
        return None, None

    u_sources, u_contexts, _ = deduplicate_retrieved_items(
        retrieved_sources[:k],
        retrieved_contexts[:k],
    )
    if not u_contexts:
        return 0.0, 0.0

    relevant_source_set = set(relevant_sources)
    matched_sections: set[str] = set()
    relevant_chunk_count = 0

    for src, ctx in zip(u_sources, u_contexts):
        if src not in relevant_source_set:
            continue
        chunk_matched = False
        for sec in relevant_sections:
            if chunk_matches_section(ctx, sec):
                matched_sections.add(sec)
                chunk_matched = True
        if chunk_matched:
            relevant_chunk_count += 1

    section_precision = round(relevant_chunk_count / len(u_contexts), 4)
    section_recall = round(len(matched_sections) / len(set(relevant_sections)), 4)
    return section_precision, section_recall


def compute_context_precision_at_k(
    relevant_indices_1based: set[int],
    num_contexts: int,
) -> float | None:
    """Compute ranking-aware Context Precision@K (Mean Average Precision over relevant ranks)."""
    if num_contexts <= 0:
        return None
    if not relevant_indices_1based:
        return 0.0
    hits = 0
    precisions: list[float] = []
    for rank in range(1, num_contexts + 1):
        if rank in relevant_indices_1based:
            hits += 1
            precisions.append(hits / rank)
    return round(sum(precisions) / len(relevant_indices_1based), 4) if precisions else 0.0


def compute_cosine_similarity(vec_a: list[float], vec_b: list[float]) -> float:
    """Compute cosine similarity clamped to [0.0, 1.0] for two embedding vectors."""
    a = np.asarray(vec_a, dtype=np.float32)
    b = np.asarray(vec_b, dtype=np.float32)
    denom = float(np.linalg.norm(a) * np.linalg.norm(b))
    if denom == 0.0:
        return 0.0
    sim = float(np.dot(a, b) / denom)
    return round(max(0.0, min(1.0, sim)), 4)


def compute_semantic_similarity(text_a: str, text_b: str, embedding_model: Any) -> float | None:
    """Embed two texts and return cosine similarity, or None if embedding fails."""
    if not text_a or not text_b or embedding_model is None:
        return None
    try:
        vectors = embedding_model.embed_documents([text_a, text_b])
        return compute_cosine_similarity(vectors[0], vectors[1])
    except Exception:
        return None


def compute_context_embedding_similarity(
    question: str,
    contexts: list[str],
    embedding_model: Any,
) -> float | None:
    """Compute mean cosine similarity between question and retrieved chunk contents."""
    if not question or not contexts or embedding_model is None:
        return None
    try:
        q_vec = embedding_model.embed_query(question)
        c_vecs = embedding_model.embed_documents(contexts)
        sims = [compute_cosine_similarity(q_vec, c_vec) for c_vec in c_vecs]
        return round(sum(sims) / len(sims), 4) if sims else 0.0
    except Exception:
        return None


def _parse_non_negative_int(value: Any) -> int | None:
    """Strictly parse a non-negative integer, rejecting booleans and None."""
    if isinstance(value, bool) or value is None:
        return None
    try:
        num = int(value)
    except (TypeError, ValueError):
        return None
    if num < 0 or (isinstance(value, float) and not value.is_integer()):
        return None
    return num


def compute_factual_correctness_from_counts(
    tp_facts: int | None,
    fp_facts: int | None,
    fn_facts: int | None,
    contradiction_detected: bool = False,
    answerable: bool = True,
    abstention_correct: bool | None = None,
) -> float | None:
    """Compute deterministic factual correctness F1 = 2*TP / (2*TP + FP + FN)."""
    if not answerable and abstention_correct is not None:
        return 1.0 if abstention_correct else 0.0

    if tp_facts is None or fp_facts is None or fn_facts is None:
        return None
    denom = 2 * tp_facts + fp_facts + fn_facts
    if denom == 0:
        return None
    if contradiction_detected and tp_facts == 0:
        return 0.0
    return round((2 * tp_facts) / denom, 4)


def compute_faithfulness_from_counts(
    supported_claims: int | None,
    unsupported_claims: int | None,
    valid_abstention_claims: int | None = 0,
) -> float | None:
    """Compute faithfulness = (supported + valid_abstention) / total_claims."""
    if supported_claims is None or unsupported_claims is None:
        return None
    valid_abst = valid_abstention_claims or 0
    total = supported_claims + unsupported_claims + valid_abst
    if total == 0:
        return None
    return round((supported_claims + valid_abst) / total, 4)


def extract_json_object(raw_text: str) -> dict[str, Any]:
    """Parse JSON from raw LLM output, stripping code fences or surrounding text."""
    if not raw_text or not isinstance(raw_text, str):
        raise ValueError("Empty judge response")
    text = raw_text.strip()
    if text.startswith("```"):
        text = re.sub(r"^```(?:json)?\s*", "", text)
        text = re.sub(r"\s*```$", "", text)

    try:
        parsed = json.loads(text)
        if isinstance(parsed, dict):
            return parsed
    except json.JSONDecodeError:
        pass

    match = re.search(r"\{[\s\S]*\}", text)
    if not match:
        raise ValueError("No JSON object found in judge response")

    parsed = json.loads(match.group(0))
    if not isinstance(parsed, dict):
        raise ValueError("Judge JSON output is not an object")
    return parsed


def get_judge_llm(model_name: str | None = None) -> ChatGroq:
    """Create a deterministic Groq judge LLM instance."""
    api_key = os.getenv("GROQ_API_KEY")
    if not api_key:
        raise ValueError("GROQ_API_KEY not found in environment")
    resolved_model = model_name or os.getenv("GROQ_EVAL_MODEL") or os.getenv("GROQ_MODEL", "openai/gpt-oss-20b")
    return ChatGroq(model=resolved_model, api_key=api_key, temperature=0)


class QuotaExhaustedError(RuntimeError):
    """Raised when an API error indicates daily/account quota exhaustion rather than a short transient limit."""

    def __init__(self, message: str, retry_count: int = 0):
        super().__init__(message)
        self.retry_count = retry_count


def parse_retry_after_seconds(err_msg: str) -> float | None:
    """Parse duration hints such as '1m2.208s', '45s', '500ms', or '1h2m' into seconds."""
    if not err_msg:
        return None
    text = str(err_msg).lower()
    match = re.search(
        r"try again in\s+(?:(\d+)h)?(?:(\d+)m(?!s))?(?:(\d+(?:\.\d+)?)ms)?(?:(\d+(?:\.\d+)?)s)?",
        text,
    )
    if not match:
        return None
    hours, minutes, millis, seconds = match.groups()
    if not any((hours, minutes, millis, seconds)):
        return None
    total = 0.0
    if hours:
        total += float(hours) * 3600.0
    if minutes:
        total += float(minutes) * 60.0
    if millis:
        total += float(millis) / 1000.0
    if seconds:
        total += float(seconds)
    return total


def classify_api_error(exc: Exception, transient_retry_after_cap: float = 30.0) -> str:
    """Classify an API/runtime exception into quota_exhausted, rate_limited, transient, or failed."""
    if isinstance(exc, QuotaExhaustedError):
        return "quota_exhausted"

    err_msg = str(exc).lower()
    quota_tokens = (
        "tokens per day",
        "(tpd)",
        "requests per day",
        "(rpd)",
        "daily limit",
        "insufficient_quota",
        "exceeded your current quota",
        "quota",
        "billing",
    )
    is_rate_limit = (
        "429" in err_msg
        or "rate_limit" in err_msg
        or "rate limit" in err_msg
        or "too many requests" in err_msg
    )

    if any(token in err_msg for token in quota_tokens):
        return "quota_exhausted"

    retry_after = parse_retry_after_seconds(err_msg)
    if is_rate_limit and retry_after is not None and retry_after > transient_retry_after_cap:
        return "quota_exhausted"

    if is_rate_limit:
        return "rate_limited"

    transient_tokens = ("503", "502", "504", "unavailable", "timeout", "temporarily", "connection")
    if any(token in err_msg for token in transient_tokens):
        return "transient"

    return "failed"


def invoke_with_retry_meta(
    callable_fn,
    max_retries: int = 3,
    base_delay: float = 3.0,
    max_delay: float = 15.0,
) -> tuple[Any, int]:
    """Execute an API call with bounded backoff and return (result, retry_count).

    Quota exhaustion errors stop immediately without burning extra retries or sleep time.
    When raising after failure, attaches `.retry_count` to the raised exception.
    """
    attempts = max(1, int(max_retries))
    last_error: Exception | None = None
    for attempt in range(attempts):
        try:
            return callable_fn(), attempt
        except Exception as exc:
            last_error = exc
            kind = classify_api_error(exc)
            if kind == "quota_exhausted":
                raise QuotaExhaustedError(str(exc), retry_count=attempt) from exc
            if kind not in ("rate_limited", "transient") or attempt == attempts - 1:
                try:
                    setattr(exc, "retry_count", attempt)
                except Exception:
                    pass
                raise
            retry_after = parse_retry_after_seconds(str(exc))
            exp_delay = min(base_delay * (2 ** attempt), max_delay)
            if retry_after is not None and retry_after <= max_delay:
                delay = min(max(retry_after, exp_delay), max_delay)
            else:
                delay = exp_delay
            if delay > 0:
                time.sleep(delay)
    raise last_error  # pragma: no cover


def invoke_with_retry(
    callable_fn,
    max_retries: int = 3,
    base_delay: float = 3.0,
    max_delay: float = 15.0,
):
    """Execute an API call with bounded backoff on transient rate-limit/server errors."""
    result, _ = invoke_with_retry_meta(
        callable_fn,
        max_retries=max_retries,
        base_delay=base_delay,
        max_delay=max_delay,
    )
    return result


def evaluate_with_llm_judge(
    question: str,
    reference_answer: str,
    generated_answer: str,
    retrieved_contexts: list[str],
    judge_llm: Any,
    answerable: bool = True,
) -> dict[str, Any]:
    """Evaluate factual correctness, faithfulness, and context relevance via LLM judge.

    Each sub-metric is validated independently. If the judge fails or omits a field,
    only affected metrics remain None and errors/statuses are recorded transparently.
    """
    result: dict[str, Any] = {
        "factual_correctness": None,
        "faithfulness": None,
        "context_relevance": None,
        "context_precision_at_k": None,
        "judge_details": None,
        "judge_error": None,
        "judge_status": "unjudged",
        "judge_retry_count": 0,
        "judge_quota_exhausted": False,
    }

    if not generated_answer or not retrieved_contexts or judge_llm is None:
        result["judge_error"] = "Missing generated answer, retrieved contexts, or judge LLM for evaluation."
        return result

    formatted_contexts = "\n\n".join(
        f"[Chunk {idx}]\n{text}"
        for idx, text in enumerate(retrieved_contexts, start=1)
    )

    try:
        messages = JUDGE_PROMPT.format_messages(
            answerable=str(answerable).lower(),
            question=question,
            reference_answer=reference_answer,
            generated_answer=generated_answer,
            num_contexts=len(retrieved_contexts),
            formatted_contexts=formatted_contexts,
        )
        raw_msg, retries = invoke_with_retry_meta(lambda: judge_llm.invoke(messages))
        result["judge_retry_count"] = retries
        raw_text = raw_msg.content if hasattr(raw_msg, "content") else str(raw_msg)
        parsed = extract_json_object(raw_text)
    except Exception as exc:
        result["judge_retry_count"] = getattr(exc, "retry_count", 0)
        kind = classify_api_error(exc)
        if kind == "quota_exhausted":
            result["judge_status"] = "rate_limited"
            result["judge_quota_exhausted"] = True
        elif kind == "rate_limited":
            result["judge_status"] = "rate_limited"
        else:
            result["judge_status"] = "failed"
        result["judge_error"] = str(exc)
        return result

    sub_errors: list[str] = []

    # 1. Factual Correctness (isolated)
    tp_facts = _parse_non_negative_int(parsed.get("tp_facts"))
    fp_facts = _parse_non_negative_int(parsed.get("fp_facts"))
    fn_facts = _parse_non_negative_int(parsed.get("fn_facts"))
    contradiction = bool(parsed.get("contradiction_detected", False))
    abstention_correct = parsed.get("abstention_correct") if isinstance(parsed.get("abstention_correct"), bool) else None

    factual_correctness = compute_factual_correctness_from_counts(
        tp_facts=tp_facts,
        fp_facts=fp_facts,
        fn_facts=fn_facts,
        contradiction_detected=contradiction,
        answerable=answerable,
        abstention_correct=abstention_correct,
    )
    if factual_correctness is None:
        sub_errors.append("Missing or invalid factual correctness judge fields.")

    # 2. Faithfulness (isolated)
    supported_claims = _parse_non_negative_int(parsed.get("supported_claims"))
    unsupported_claims = _parse_non_negative_int(parsed.get("unsupported_claims"))
    valid_abst_claims = _parse_non_negative_int(parsed.get("valid_abstention_claims"))
    if "valid_abstention_claims" not in parsed:
        valid_abst_claims = 0

    faithfulness = compute_faithfulness_from_counts(
        supported_claims=supported_claims,
        unsupported_claims=unsupported_claims,
        valid_abstention_claims=valid_abst_claims,
    )
    if faithfulness is None:
        sub_errors.append("Missing or invalid faithfulness judge fields.")

    # 3. Context Relevance & Context Precision@K (isolated)
    raw_indices = parsed.get("relevant_context_indices")
    valid_indices: set[int] = set()
    if isinstance(raw_indices, list):
        for item in raw_indices:
            idx_val = _parse_non_negative_int(item)
            if idx_val is not None and 1 <= idx_val <= len(retrieved_contexts):
                valid_indices.add(idx_val)
        context_relevance = round(len(valid_indices) / len(retrieved_contexts), 4)
        context_precision = compute_context_precision_at_k(valid_indices, len(retrieved_contexts))
    else:
        context_relevance = None
        context_precision = None
        sub_errors.append("Missing or invalid relevant_context_indices field.")

    result["factual_correctness"] = factual_correctness
    result["faithfulness"] = faithfulness
    result["context_relevance"] = context_relevance
    result["context_precision_at_k"] = context_precision
    result["judge_details"] = {
        "tp_facts": tp_facts,
        "fp_facts": fp_facts,
        "fn_facts": fn_facts,
        "contradiction_detected": contradiction,
        "abstention_correct": abstention_correct,
        "answer_correctness_reason": parsed.get("answer_correctness_reason"),
        "supported_claims": supported_claims,
        "unsupported_claims": unsupported_claims,
        "valid_abstention_claims": valid_abst_claims,
        "faithfulness_reason": parsed.get("faithfulness_reason"),
        "relevant_context_indices": sorted(valid_indices),
        "context_relevance_reason": parsed.get("context_relevance_reason"),
    }
    if sub_errors:
        result["judge_error"] = " | ".join(sub_errors)
        result["judge_status"] = "partial"
    else:
        result["judge_status"] = "ok"
    return result
