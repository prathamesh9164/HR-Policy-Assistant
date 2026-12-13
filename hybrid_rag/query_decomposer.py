import re
from pathlib import Path
from typing import Any

from langchain_core.callbacks import CallbackManagerForRetrieverRun
from langchain_core.documents import Document
from langchain_core.retrievers import BaseRetriever, RetrieverLike


_WH_WORDS = r"(?:what|which|who|whom|whose|when|where|why|how)"
_PREP_WORDS = r"(?:after|before|for|from|in|on|under|with|by|to|at|during|within)"
_AUX_WORDS = r"(?:is|are|do|does|did|can|could|will|would|may|might|must|should)"

# Split only on true clause coordinators:
# - "(, )and" followed by an interrogative word (with optional leading preposition)
# - ", and" or ";" followed by an inverted auxiliary/modal verb or interrogative word
_CLAUSE_SPLIT_RE = re.compile(
    rf"(?:"
    rf"(?:\s*,\s*|\s+)(?i:and)\s+(?=(?:{_PREP_WORDS}\s+)?{_WH_WORDS}\b)"
    rf"|"
    rf"(?:\s*,\s*(?i:and)|;)\s+(?={_AUX_WORDS}\b)"
    rf"|"
    rf"\s*;\s*(?=(?:{_PREP_WORDS}\s+)?{_WH_WORDS}\b)"
    rf")"
)

_SKIP_CAP_WORDS = {
    "What", "Which", "Who", "Whom", "Whose", "When", "Where", "Why", "How",
    "Are", "Is", "Do", "Does", "Did", "Can", "Could", "Will", "Would",
    "May", "Might", "Must", "Should", "The", "A", "An", "If", "In", "On", "For",
    "After", "Before", "Under", "Within", "Eligible", "Employees", "Employee",
    "HR", "IT", "INR",
}
_ENTITY_RE = re.compile(r"\b([A-Z][a-zA-Z0-9]+(?:\s+[A-Z][a-zA-Z0-9]+)*)\b")
_PRONOUN_IT_RE = re.compile(
    r"\b(does|has|did|will|can|could|may|might|must|should|to|for|in|at|with|by|of|from)\s+it\b",
    flags=re.IGNORECASE,
)
_PRONOUN_ITS_RE = re.compile(r"\bits\b", flags=re.IGNORECASE)


def _extract_primary_entity(text: str) -> str | None:
    """Extract the first proper-noun entity span from a clause for pronoun resolution."""
    for match in _ENTITY_RE.finditer(text):
        words = match.group(1).strip().split()
        while words and words[0] in _SKIP_CAP_WORDS:
            words.pop(0)
        if not words:
            continue
        candidate = " ".join(words)
        if len(candidate) >= 3:
            return candidate
    return None


def _clean_subquery(raw_clause: str, entity: str | None) -> str:
    """Trim punctuation, preserve interrogative form, and resolve simple 'it/its' references."""
    text = raw_clause.strip().strip(",;").strip()
    if not text:
        return ""
    if not text.endswith("?"):
        text = text.rstrip(".") + "?"

    if entity and entity.lower() not in text.lower():
        if _PRONOUN_IT_RE.search(text):
            text = _PRONOUN_IT_RE.sub(lambda m: f"{m.group(1)} {entity}", text, count=1)
        elif _PRONOUN_ITS_RE.search(text):
            possessive = f"{entity}'" if entity.endswith("s") else f"{entity}'s"
            text = _PRONOUN_ITS_RE.sub(possessive, text, count=1)

    return text


def decompose_query(question: str | None) -> list[str]:
    """Decompose a compound HR question into clean sub-queries when distinct clauses exist.

    Leaves simple queries and noun-phrase coordinations (e.g., 'days and hours',
    'learning and certification') unsplit, and returns [] for empty inputs.
    """
    if not question or not isinstance(question, str):
        return []
    original = question.strip()
    if not original:
        return []

    raw_parts = [part.strip() for part in _CLAUSE_SPLIT_RE.split(original) if part and part.strip()]
    if len(raw_parts) < 2:
        return [original]

    entity = _extract_primary_entity(raw_parts[0])
    subqueries: list[str] = []
    seen_norm: set[str] = set()

    for part in raw_parts:
        subquery = _clean_subquery(part, entity)
        if len(re.findall(r"[a-zA-Z0-9]+", subquery)) < 3:
            return [original]
        norm_key = re.sub(r"\W+", " ", subquery.lower()).strip()
        if norm_key not in seen_norm:
            seen_norm.add(norm_key)
            subqueries.append(subquery)

    return subqueries if len(subqueries) >= 2 else [original]


def _doc_dedup_key(doc: Document) -> tuple[str, str]:
    """Match evaluation deduplication semantics by normalized (source_name, content)."""
    src_name = Path(str(doc.metadata.get("source", "Unknown"))).name
    norm_content = re.sub(r"\s+", " ", doc.page_content.strip())
    return (src_name, norm_content)


def merge_decomposed_results(
    subquery_results: list[list[Document]],
    original_results: list[Document] | None = None,
    top_k: int = 3,
) -> list[Document]:
    """Seed rank-1 evidence from each subquery, then fill remaining slots from original RRF order."""
    if top_k <= 0:
        return []

    seen: set[tuple[str, str]] = set()
    merged: list[Document] = []

    for sub_docs in subquery_results:
        if not sub_docs:
            continue
        top_doc = sub_docs[0]
        key = _doc_dedup_key(top_doc)
        if key not in seen:
            seen.add(key)
            merged.append(top_doc)
            if len(merged) >= top_k:
                return merged

    if original_results:
        for doc in original_results:
            key = _doc_dedup_key(doc)
            if key not in seen:
                seen.add(key)
                merged.append(doc)
                if len(merged) >= top_k:
                    return merged

    # Defensive fallback if original_results was omitted or shorter than top_k
    max_depth = max((len(lst) for lst in subquery_results), default=0)
    for rank_idx in range(1, max_depth):
        for sub_docs in subquery_results:
            if rank_idx >= len(sub_docs):
                continue
            doc = sub_docs[rank_idx]
            key = _doc_dedup_key(doc)
            if key not in seen:
                seen.add(key)
                merged.append(doc)
                if len(merged) >= top_k:
                    return merged

    return merged


class DecomposingHybridRetriever(BaseRetriever):
    """Wraps a base RRF retriever with optional compound-clause decomposition."""

    base_retriever: RetrieverLike
    top_k: int = 3

    def _get_relevant_documents(
        self,
        query: str,
        *,
        run_manager: CallbackManagerForRetrieverRun,
        **kwargs: Any,
    ) -> list[Document]:
        subqueries = decompose_query(query)
        if not subqueries:
            return []

        child_config = {"callbacks": run_manager.get_child()}
        if len(subqueries) == 1:
            return list(self.base_retriever.invoke(subqueries[0], config=child_config))[: self.top_k]

        orig_docs = list(self.base_retriever.invoke(query, config=child_config))
        sub_docs_lists = [
            list(self.base_retriever.invoke(subq, config=child_config))[: self.top_k]
            for subq in subqueries
        ]
        return merge_decomposed_results(
            subquery_results=sub_docs_lists,
            original_results=orig_docs,
            top_k=self.top_k,
        )
