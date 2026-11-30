import json
import time
from pathlib import Path

from basic_rag.rag_chain import prompt, rag_chain
from basic_rag.vector_store import load_vector_store
from hybrid_rag.hybrid_retriever import get_hybrid_retriever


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
        "question": "How much can employees claim for monthly internet reimbursement under the hybrid arrangement?",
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


def format_context(docs):
    """Format retrieved LangChain Documents into a single context string."""
    return "\n\n".join(
        f"Source: {Path(doc.metadata.get('source', 'Unknown')).name}\n"
        f"Content: {doc.page_content}"
        for doc in docs
    )


def run_single_query(retriever, question, top_k=3):
    """Run retrieval + LLM generation and measure response time."""
    start_time = time.perf_counter()

    retrieved_docs = retriever.invoke(question)[:top_k]
    context = format_context(retrieved_docs)
    answer = rag_chain.invoke({"context": context, "question": question})

    elapsed = round(time.perf_counter() - start_time, 2)
    sources = [Path(doc.metadata.get("source", "Unknown")).name for doc in retrieved_docs]

    return answer.strip(), sources, elapsed


def build_markdown_report(results):
    """Create a Markdown comparison report from evaluation results."""
    total = len(results)
    basic_hits = sum(1 for r in results if r["basic"]["source_hit"])
    hybrid_hits = sum(1 for r in results if r["hybrid"]["source_hit"])
    avg_basic_time = round(sum(r["basic"]["time_sec"] for r in results) / total, 2)
    avg_hybrid_time = round(sum(r["hybrid"]["time_sec"] for r in results) / total, 2)

    lines = [
        "# Basic RAG vs. Hybrid RAG — Evaluation Report",
        "",
        "## Summary Metrics (10 HR Policy Questions)",
        "",
        "| Metric | Basic RAG (ChromaDB) | Hybrid RAG (BM25 + ChromaDB) |",
        "| :--- | :---: | :---: |",
        f"| **Retrieval Source Hit Rate** | {basic_hits}/{total} ({basic_hits * 10}%) | {hybrid_hits}/{total} ({hybrid_hits * 10}%) |",
        f"| **Average Response Time (s)** | {avg_basic_time}s | {avg_hybrid_time}s |",
        "",
        "## Question-by-Question Comparison",
        "",
        "| # | Question | Expected Source | Basic RAG Sources | Basic Time | Hybrid RAG Sources | Hybrid Time |",
        "| :---: | :--- | :--- | :--- | :---: | :--- | :---: |",
    ]

    for r in results:
        b_sources = ", ".join(r["basic"]["sources"])
        h_sources = ", ".join(r["hybrid"]["sources"])
        b_mark = "Yes" if r["basic"]["source_hit"] else "No"
        h_mark = "Yes" if r["hybrid"]["source_hit"] else "No"
        lines.append(
            f"| {r['id']} | {r['question']} | `{r['expected_source']}` | "
            f"{b_sources} ({b_mark}) | {r['basic']['time_sec']}s | "
            f"{h_sources} ({h_mark}) | {r['hybrid']['time_sec']}s |"
        )

    lines.extend(["", "## Detailed Answers", ""])
    for r in results:
        lines.extend([
            f"### Q{r['id']}: {r['question']}",
            f"- **Expected Fact**: {r['expected_fact']} (`{r['expected_source']}`)",
            f"- **Basic RAG ({r['basic']['time_sec']}s)**: {r['basic']['answer']}",
            f"- **Hybrid RAG ({r['hybrid']['time_sec']}s)**: {r['hybrid']['answer']}",
            "",
        ])

    return "\n".join(lines)


def main():
    print("Loading ChromaDB vector store and Hybrid Retriever...")
    vector_store = load_vector_store()
    basic_retriever = vector_store.as_retriever(search_kwargs={"k": 3})
    hybrid_retriever = get_hybrid_retriever(k=3)

    results = []

    print("\nRunning 10-question evaluation...")
    for item in EVALUATION_QUESTIONS:
        qid = item["id"]
        question = item["question"]
        expected_source = item["expected_source"]

        print(f"[{qid}/10] {question}")

        basic_answer, basic_sources, basic_time = run_single_query(basic_retriever, question)
        time.sleep(1.5)

        hybrid_answer, hybrid_sources, hybrid_time = run_single_query(hybrid_retriever, question)
        time.sleep(1.5)

        results.append({
            "id": qid,
            "question": question,
            "expected_source": expected_source,
            "expected_fact": item["expected_fact"],
            "basic": {
                "answer": basic_answer,
                "sources": basic_sources,
                "source_hit": expected_source in basic_sources,
                "time_sec": basic_time,
            },
            "hybrid": {
                "answer": hybrid_answer,
                "sources": hybrid_sources,
                "source_hit": expected_source in hybrid_sources,
                "time_sec": hybrid_time,
            },
        })

    out_dir = Path(__file__).resolve().parent
    json_path = out_dir / "evaluation_results.json"
    md_path = out_dir / "evaluation_report.md"

    json_path.write_text(json.dumps(results, indent=2), encoding="utf-8")
    report_md = build_markdown_report(results)
    md_path.write_text(report_md, encoding="utf-8")

    print("\n" + "=" * 60)
    print("EVALUATION COMPLETE")
    print("=" * 60)
    print(f"Saved JSON results to: {json_path}")
    print(f"Saved Markdown report to: {md_path}")


if __name__ == "__main__":
    main()
