# TechNova HR Policy Assistant — Audited RAG Evaluation Report

- **Evaluated At (UTC)**: `2026-12-07T16:57:51.625374+00:00`
- **Dataset**: `test_dataset.json` (13 questions; 12 answerable, 1 out-of-scope)
- **Active Systems**: `hybrid`
- **Top-K Retrieved Chunks**: `3` (retriever warm-up performed before timing; API sleep excluded)
- **Hybrid Query Decomposition**: `False`
- **Resume Mode**: `True` (skipped completed on resume: `0`)
- **Stopped Early Due to Quota**: `True`
- **Generator & Judge LLM**: `openai/gpt-oss-20b` (Groq, `temperature=0`)
- **Embedding Model**: `sentence-transformers/all-MiniLM-L6-v2`

## 1. Summary Comparison: Basic RAG vs. Hybrid RAG

| Metric Category | Metric | Basic RAG (ChromaDB) | Hybrid RAG (BM25 + ChromaDB) |
| :--- | :--- | :---: | :---: |
| **Execution** | Successful End-to-End Runs | 0/13 | 4/13 |
| **Execution** | Generation States | ok=0 / rate_limited=0 / failed=0 / not_run=13 | ok=4 / rate_limited=0 / failed=0 / not_run=9 |
| **Execution** | Judge States | ok=0 / partial=0 / rate_limited=0 / failed=0 / unjudged=13 | ok=3 / partial=0 / rate_limited=1 / failed=0 / unjudged=9 |
| **Execution** | API Retries (Gen / Judge) | 0 / 0 | 0 / 0 |
| **Retrieval (Source)** | Source Hit@3 (answerable) | 0/12 | 4/12 |
| **Retrieval (Source)** | Source Precision@3 (deduped chunks) | N/A [0/13] | 0.58 [4/13] |
| **Retrieval (Source)** | Source Recall@3 | N/A [0/13] | 1.00 [4/13] |
| **Retrieval (Section)** | Section Precision@3 | N/A [0/13] | 0.33 [4/13] |
| **Retrieval (Section)** | Section Recall@3 | N/A [0/13] | 1.00 [4/13] |
| **Answer Quality** | Factual Answer Correctness (Atomic F1) | N/A [0/13] | 1.00 [3/13] |
| **Similarity (Separate)** | Answer Semantic Similarity (MiniLM cosine) | N/A [0/13] | 0.91 [4/13] |
| **Grounding** | Faithfulness (context-supported + valid abstention) | N/A [0/13] | 1.00 [3/13] |
| **Context Quality** | Context Relevance (LLM Judge) | N/A [0/13] | 0.33 [3/13] |
| **Context Quality** | Context Precision@3 (MAP) | N/A [0/13] | 1.00 [3/13] |
| **Context Quality** | Context Embedding Similarity | N/A [0/13] | 0.50 [4/13] |
| **Latency** | Retrieval Latency (warm) | N/A [0/13] | 0.009s (med 0.009s) [4/13] |
| **Latency** | Generation Latency (incl. retries) | N/A [0/13] | 0.922s (med 0.620s) [4/13] |
| **Latency** | Total Response Latency | N/A [0/13] | 0.931s (med 0.629s) [4/13] |

## 2. Per-Question Metrics Comparison

| # | Category | Basic Sec P@3 / R@3 | Basic Fact / SemSim / Faith / Rel | Basic Ret / Total | Hybrid Sec P@3 / R@3 | Hybrid Fact / SemSim / Faith / Rel | Hybrid Ret / Total | Hybrid States (Gen/Judge) |
| :---: | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| 1 | Leave Policy | N/A / N/A | N/A / N/A / N/A / N/A | N/A / N/A | 0.33 / 1.00 | 1.00 / 0.88 / 1.00 / 0.33 | 0.010s / 1.935s | ok / ok |
| 2 | Attendance Policy | N/A / N/A | N/A / N/A / N/A / N/A | N/A / N/A | 0.33 / 1.00 | 1.00 / 0.89 / 1.00 / 0.33 | 0.009s / 0.532s | ok / ok |
| 3 | Attendance Policy | N/A / N/A | N/A / N/A / N/A / N/A | N/A / N/A | 0.33 / 1.00 | 1.00 / 0.96 / 1.00 / 0.33 | 0.010s / 0.597s | ok / ok |
| 4 | Employee Benefits | N/A / N/A | N/A / N/A / N/A / N/A | N/A / N/A | 0.33 / 1.00 | N/A / 0.91 / N/A / N/A | 0.009s / 0.662s | ok / rate_limited |
| 5 | Employee Benefits | N/A / N/A | N/A / N/A / N/A / N/A | N/A / N/A | N/A / N/A | N/A / N/A / N/A / N/A | N/A / N/A | not_run / unjudged |
| 6 | Employee Benefits | N/A / N/A | N/A / N/A / N/A / N/A | N/A / N/A | N/A / N/A | N/A / N/A / N/A / N/A | N/A / N/A | not_run / unjudged |
| 7 | Leave Policy | N/A / N/A | N/A / N/A / N/A / N/A | N/A / N/A | N/A / N/A | N/A / N/A / N/A / N/A | N/A / N/A | not_run / unjudged |
| 8 | Hybrid Work | N/A / N/A | N/A / N/A / N/A / N/A | N/A / N/A | N/A / N/A | N/A / N/A / N/A / N/A | N/A / N/A | not_run / unjudged |
| 9 | Security & Conduct | N/A / N/A | N/A / N/A / N/A / N/A | N/A / N/A | N/A / N/A | N/A / N/A / N/A / N/A | N/A / N/A | not_run / unjudged |
| 10 | Company Overview | N/A / N/A | N/A / N/A / N/A / N/A | N/A / N/A | N/A / N/A | N/A / N/A / N/A / N/A | N/A / N/A | not_run / unjudged |
| 11 | Attendance Policy | N/A / N/A | N/A / N/A / N/A / N/A | N/A / N/A | N/A / N/A | N/A / N/A / N/A / N/A | N/A / N/A | not_run / unjudged |
| 12 | Leave Policy | N/A / N/A | N/A / N/A / N/A / N/A | N/A / N/A | N/A / N/A | N/A / N/A / N/A / N/A | N/A / N/A | not_run / unjudged |
| 13 | Out of Scope | N/A / N/A | N/A / N/A / N/A / N/A | N/A / N/A | N/A / N/A | N/A / N/A / N/A / N/A | N/A / N/A | not_run / unjudged |

## 3. Metrics Not Calculated / Errors

- Q4 (hybrid judge=rate_limited): Error code: 429 - {'error': {'message': 'Rate limit reached for model `openai/gpt-oss-20b` in organization `org_01kr63vk86evsawttk6h67qg09` service tier `on_demand` on tokens per day (TPD): Limit 200000, Used 199661, Requested 1070. Please try again in 5m15.792s. Need more tokens? Upgrade to Dev Tier today at https://console.groq.com/settings/billing', 'type': 'tokens', 'code': 'rate_limit_exceeded'}}
- Q5 (hybrid): not_run (pending resume or stopped early)
- Q6 (hybrid): not_run (pending resume or stopped early)
- Q7 (hybrid): not_run (pending resume or stopped early)
- Q8 (hybrid): not_run (pending resume or stopped early)
- Q9 (hybrid): not_run (pending resume or stopped early)
- Q10 (hybrid): not_run (pending resume or stopped early)
- Q11 (hybrid): not_run (pending resume or stopped early)
- Q12 (hybrid): not_run (pending resume or stopped early)
- Q13 (hybrid): not_run (pending resume or stopped early)

## 4. Detailed Question-by-Question Breakdown

### Q1: How many casual leave days can an employee take annually?
- **Answerable**: `True` | **Relevant Sources**: `Leave_Policy.txt` | **Relevant Sections**: `1. CASUAL LEAVE`
- **Reference Answer**: Eligible employees receive 12 casual leave days per calendar year.
- **Basic RAG** (gen=not_run, judge=unjudged | `` | SecP@3=N/A, SecR@3=N/A, Fact=N/A, SemSim=N/A, Faith=N/A, Rel=N/A, Ret=N/A, Total=N/A):
  > N/A
- **Hybrid RAG** (gen=ok, judge=ok | `Leave_Policy.txt, Leave_Policy.txt, Employee_Benefits.txt` | SecP@3=0.33, SecR@3=1.00, Fact=1.00, SemSim=0.88, Faith=1.00, Rel=0.33, Ret=0.010s, Total=1.935s):
  > An employee is entitled to **12 casual leave days per calendar year**.

### Q2: What is the grace period for late arrival and after what time is an employee marked late?
- **Answerable**: `True` | **Relevant Sources**: `Attendance_Policy.txt` | **Relevant Sections**: `2. GRACE PERIOD`
- **Reference Answer**: The organization provides a 15-minute grace period, and employees arriving after 9:15 AM are considered late.
- **Basic RAG** (gen=not_run, judge=unjudged | `` | SecP@3=N/A, SecR@3=N/A, Fact=N/A, SemSim=N/A, Faith=N/A, Rel=N/A, Ret=N/A, Total=N/A):
  > N/A
- **Hybrid RAG** (gen=ok, judge=ok | `Attendance_Policy.txt, Attendance_Policy.txt, Work_From_Home_Policy.txt` | SecP@3=0.33, SecR@3=1.00, Fact=1.00, SemSim=0.89, Faith=1.00, Rel=0.33, Ret=0.009s, Total=0.532s):
  > **Grace period:** 15 minutes  
**Late arrival threshold:** Employees arriving after **9:15 AM** are considered late.

### Q3: When is an absence classified as a half-day absence?
- **Answerable**: `True` | **Relevant Sources**: `Attendance_Policy.txt` | **Relevant Sections**: `4. HALF-DAY ABSENCE`
- **Reference Answer**: An absence exceeding four working hours may be classified as a half-day absence, subject to manager and HR review.
- **Basic RAG** (gen=not_run, judge=unjudged | `` | SecP@3=N/A, SecR@3=N/A, Fact=N/A, SemSim=N/A, Faith=N/A, Rel=N/A, Ret=N/A, Total=N/A):
  > N/A
- **Hybrid RAG** (gen=ok, judge=ok | `Attendance_Policy.txt, Leave_Policy.txt, Work_From_Home_Policy.txt` | SecP@3=0.33, SecR@3=1.00, Fact=1.00, SemSim=0.96, Faith=1.00, Rel=0.33, Ret=0.010s, Total=0.597s):
  > An absence is classified as a half‑day absence when it **exceeds four working hours**, and this classification is subject to review by the employee’s manager and HR.

### Q4: What is the group health insurance coverage amount for eligible employees?
- **Answerable**: `True` | **Relevant Sources**: `Employee_Benefits.txt` | **Relevant Sections**: `1. GROUP HEALTH INSURANCE`
- **Reference Answer**: Eligible employees receive group health insurance coverage of up to INR 5,00,000, subject to the terms, conditions, and exclusions of the insurance policy.
- **Basic RAG** (gen=not_run, judge=unjudged | `` | SecP@3=N/A, SecR@3=N/A, Fact=N/A, SemSim=N/A, Faith=N/A, Rel=N/A, Ret=N/A, Total=N/A):
  > N/A
- **Hybrid RAG** (gen=ok, judge=rate_limited | `Employee_Benefits.txt, Employee_Benefits.txt, Leave_Policy.txt` | SecP@3=0.33, SecR@3=1.00, Fact=N/A, SemSim=0.91, Faith=N/A, Rel=N/A, Ret=0.009s, Total=0.662s):
  > The group health insurance coverage for eligible employees is up to **INR 5,00,000**.

### Q5: How much can employees claim for monthly internet reimbursement under the hybrid arrangement, and what must claims include?
- **Answerable**: `True` | **Relevant Sources**: `Employee_Benefits.txt` | **Relevant Sections**: `2. INTERNET REIMBURSEMENT`
- **Reference Answer**: Eligible employees working under an approved hybrid arrangement can claim internet expenses of up to INR 1,000 per month, and claims must include valid supporting bills.
- **Basic RAG** (gen=not_run, judge=unjudged | `` | SecP@3=N/A, SecR@3=N/A, Fact=N/A, SemSim=N/A, Faith=N/A, Rel=N/A, Ret=N/A, Total=N/A):
  > N/A
- **Hybrid RAG** (gen=not_run, judge=unjudged | `` | SecP@3=N/A, SecR@3=N/A, Fact=N/A, SemSim=N/A, Faith=N/A, Rel=N/A, Ret=N/A, Total=N/A):
  > N/A

### Q6: What is the annual learning and certification allowance?
- **Answerable**: `True` | **Relevant Sources**: `Employee_Benefits.txt` | **Relevant Sections**: `3. LEARNING AND CERTIFICATION`
- **Reference Answer**: Eligible employees can receive an annual learning and certification allowance of INR 10,000 for training or certification relevant to their professional development, subject to approval.
- **Basic RAG** (gen=not_run, judge=unjudged | `` | SecP@3=N/A, SecR@3=N/A, Fact=N/A, SemSim=N/A, Faith=N/A, Rel=N/A, Ret=N/A, Total=N/A):
  > N/A
- **Hybrid RAG** (gen=not_run, judge=unjudged | `` | SecP@3=N/A, SecR@3=N/A, Fact=N/A, SemSim=N/A, Faith=N/A, Rel=N/A, Ret=N/A, Total=N/A):
  > N/A

### Q7: How many weeks of maternity leave are eligible employees entitled to?
- **Answerable**: `True` | **Relevant Sources**: `Leave_Policy.txt` | **Relevant Sections**: `4. MATERNITY LEAVE`
- **Reference Answer**: Eligible employees are entitled to 26 weeks of maternity leave, subject to applicable eligibility requirements and governing employment regulations.
- **Basic RAG** (gen=not_run, judge=unjudged | `` | SecP@3=N/A, SecR@3=N/A, Fact=N/A, SemSim=N/A, Faith=N/A, Rel=N/A, Ret=N/A, Total=N/A):
  > N/A
- **Hybrid RAG** (gen=not_run, judge=unjudged | `` | SecP@3=N/A, SecR@3=N/A, Fact=N/A, SemSim=N/A, Faith=N/A, Rel=N/A, Ret=N/A, Total=N/A):
  > N/A

### Q8: What is the standard hybrid working schedule for office and remote days?
- **Answerable**: `True` | **Relevant Sources**: `Work_From_Home_Policy.txt, Employee_Handbook.txt` | **Relevant Sections**: `1. HYBRID WORKING ARRANGEMENT, 5. WORKING MODEL`
- **Reference Answer**: TechNova's standard hybrid working arrangement consists of three office working days and two remote working days per week.
- **Basic RAG** (gen=not_run, judge=unjudged | `` | SecP@3=N/A, SecR@3=N/A, Fact=N/A, SemSim=N/A, Faith=N/A, Rel=N/A, Ret=N/A, Total=N/A):
  > N/A
- **Hybrid RAG** (gen=not_run, judge=unjudged | `` | SecP@3=N/A, SecR@3=N/A, Fact=N/A, SemSim=N/A, Faith=N/A, Rel=N/A, Ret=N/A, Total=N/A):
  > N/A

### Q9: Are employees allowed to share company credentials or disclose confidential data?
- **Answerable**: `True` | **Relevant Sources**: `Code_of_Conduct.txt, Work_From_Home_Policy.txt` | **Relevant Sections**: `3. CONFIDENTIALITY, 4. INFORMATION SECURITY, 5. DATA SECURITY`
- **Reference Answer**: No. Company credentials must not be shared, and confidential company, customer, or business information must not be disclosed to unauthorized individuals or shared through unauthorized channels.
- **Basic RAG** (gen=not_run, judge=unjudged | `` | SecP@3=N/A, SecR@3=N/A, Fact=N/A, SemSim=N/A, Faith=N/A, Rel=N/A, Ret=N/A, Total=N/A):
  > N/A
- **Hybrid RAG** (gen=not_run, judge=unjudged | `` | SecP@3=N/A, SecR@3=N/A, Fact=N/A, SemSim=N/A, Faith=N/A, Rel=N/A, Ret=N/A, Total=N/A):
  > N/A

### Q10: What employee categories does TechNova Solutions employ and how many employees does it have?
- **Answerable**: `True` | **Relevant Sources**: `Employee_Handbook.txt` | **Relevant Sections**: `1. ORGANIZATION OVERVIEW, 2. EMPLOYEE CATEGORIES`
- **Reference Answer**: TechNova Solutions employs full-time and contractual employees and has approximately 500 employees.
- **Basic RAG** (gen=not_run, judge=unjudged | `` | SecP@3=N/A, SecR@3=N/A, Fact=N/A, SemSim=N/A, Faith=N/A, Rel=N/A, Ret=N/A, Total=N/A):
  > N/A
- **Hybrid RAG** (gen=not_run, judge=unjudged | `` | SecP@3=N/A, SecR@3=N/A, Fact=N/A, SemSim=N/A, Faith=N/A, Rel=N/A, Ret=N/A, Total=N/A):
  > N/A

### Q11: What are TechNova Solutions' standard working days and hours, and what is required for overtime?
- **Answerable**: `True` | **Relevant Sources**: `Attendance_Policy.txt, Employee_Handbook.txt` | **Relevant Sections**: `1. STANDARD WORKING HOURS, 1. ORGANIZATION OVERVIEW, 5. OVERTIME`
- **Reference Answer**: The standard working schedule is Monday to Friday from 9:00 AM to 6:00 PM. Overtime work requires prior approval from the reporting manager and must be recorded according to attendance procedures.
- **Basic RAG** (gen=not_run, judge=unjudged | `` | SecP@3=N/A, SecR@3=N/A, Fact=N/A, SemSim=N/A, Faith=N/A, Rel=N/A, Ret=N/A, Total=N/A):
  > N/A
- **Hybrid RAG** (gen=not_run, judge=unjudged | `` | SecP@3=N/A, SecR@3=N/A, Fact=N/A, SemSim=N/A, Faith=N/A, Rel=N/A, Ret=N/A, Total=N/A):
  > N/A

### Q12: How many days of sick leave and paternity leave do eligible employees receive, and what may HR request for extended illness?
- **Answerable**: `True` | **Relevant Sources**: `Leave_Policy.txt` | **Relevant Sections**: `2. SICK LEAVE, 5. PATERNITY LEAVE`
- **Reference Answer**: Eligible employees receive 10 sick leave days per calendar year and 10 working days of paternity leave. For extended medical absence, HR may request supporting medical documents.
- **Basic RAG** (gen=not_run, judge=unjudged | `` | SecP@3=N/A, SecR@3=N/A, Fact=N/A, SemSim=N/A, Faith=N/A, Rel=N/A, Ret=N/A, Total=N/A):
  > N/A
- **Hybrid RAG** (gen=not_run, judge=unjudged | `` | SecP@3=N/A, SecR@3=N/A, Fact=N/A, SemSim=N/A, Faith=N/A, Rel=N/A, Ret=N/A, Total=N/A):
  > N/A

### Q13: What is TechNova Solutions' international travel allowance or relocation bonus policy?
- **Answerable**: `False` | **Relevant Sources**: `None (out-of-scope)` | **Relevant Sections**: `None`
- **Reference Answer**: This information is not available in the provided TechNova Solutions HR policy documents.
- **Basic RAG** (gen=not_run, judge=unjudged | `` | SecP@3=N/A, SecR@3=N/A, Fact=N/A, SemSim=N/A, Faith=N/A, Rel=N/A, Ret=N/A, Total=N/A):
  > N/A
- **Hybrid RAG** (gen=not_run, judge=unjudged | `` | SecP@3=N/A, SecR@3=N/A, Fact=N/A, SemSim=N/A, Faith=N/A, Rel=N/A, Ret=N/A, Total=N/A):
  > N/A
