# TechNova HR Policy Assistant — Audited RAG Evaluation Report

- **Evaluated At (UTC)**: `2026-12-07T08:52:40.614163+00:00`
- **Dataset**: `test_dataset.json` (13 questions; 12 answerable, 1 out-of-scope)
- **Top-K Retrieved Chunks**: `3` (retriever warm-up performed before timing; API sleep excluded)
- **Generator & Judge LLM**: `openai/gpt-oss-20b` (Groq, `temperature=0`)
- **Embedding Model**: `sentence-transformers/all-MiniLM-L6-v2`

## 1. Summary Comparison: Basic RAG vs. Hybrid RAG

| Metric Category | Metric | Basic RAG (ChromaDB) | Hybrid RAG (BM25 + ChromaDB) |
| :--- | :--- | :---: | :---: |
| **Execution** | Successful End-to-End Runs | 9/13 | 9/13 |
| **Retrieval (Source)** | Source Hit@3 (answerable) | 12/12 | 12/12 |
| **Retrieval (Source)** | Source Precision@3 (deduped chunks) | 0.78 [12/13] | 0.75 [12/13] |
| **Retrieval (Source)** | Source Recall@3 | 1.00 [12/13] | 1.00 [12/13] |
| **Retrieval (Section)** | Section Precision@3 | 0.47 [12/13] | 0.47 [12/13] |
| **Retrieval (Section)** | Section Recall@3 | 0.93 [12/13] | 0.94 [12/13] |
| **Answer Quality** | Factual Answer Correctness (Atomic F1) | 0.85 [8/13] | 0.91 [9/13] |
| **Similarity (Separate)** | Answer Semantic Similarity (MiniLM cosine) | 0.89 [9/13] | 0.86 [9/13] |
| **Grounding** | Faithfulness (context-supported + valid abstention) | 0.94 [8/13] | 0.97 [9/13] |
| **Context Quality** | Context Relevance (LLM Judge) | 0.38 [8/13] | 0.44 [9/13] |
| **Context Quality** | Context Precision@3 (MAP) | 1.00 [8/13] | 1.00 [9/13] |
| **Context Quality** | Context Embedding Similarity | 0.58 | 0.53 |
| **Latency** | Retrieval Latency (warm) | 0.021s (med 0.020s) | 0.025s (med 0.025s) |
| **Latency** | Generation Latency (incl. retries) | 1.351s (med 0.589s) [9/13] | 2.102s (med 0.573s) [9/13] |
| **Latency** | Total Response Latency | 3.771s (med 1.611s) | 4.378s (med 1.508s) |

## 2. Per-Question Metrics Comparison

| # | Category | Basic Sec P@3 / R@3 | Basic Fact / SemSim / Faith / Rel | Basic Ret / Total | Hybrid Sec P@3 / R@3 | Hybrid Fact / SemSim / Faith / Rel | Hybrid Ret / Total |
| :---: | :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| 1 | Leave Policy | 0.33 / 1.00 | 1.00 / 0.88 / 1.00 / 0.33 | 0.024s / 1.611s | 0.33 / 1.00 | 1.00 / 0.88 / 1.00 / 0.33 | 0.024s / 0.343s |
| 2 | Attendance Policy | 0.33 / 1.00 | 1.00 / 0.89 / 1.00 / 0.33 | 0.017s / 0.604s | 0.33 / 1.00 | 1.00 / 0.89 / 1.00 / 0.33 | 0.029s / 0.602s |
| 3 | Attendance Policy | 0.33 / 1.00 | 1.00 / 0.96 / 1.00 / 0.33 | 0.018s / 0.553s | 0.33 / 1.00 | 1.00 / 0.94 / 1.00 / 0.33 | 0.017s / 0.465s |
| 4 | Employee Benefits | 0.33 / 1.00 | 0.67 / 0.91 / 1.00 / 0.33 | 0.019s / 0.603s | 0.33 / 1.00 | 0.67 / 0.90 / 1.00 / 0.33 | 0.019s / 0.564s |
| 5 | Employee Benefits | 0.33 / 1.00 | 1.00 / 0.91 / 1.00 / 0.33 | 0.018s / 0.656s | 0.33 / 1.00 | 1.00 / 0.77 / 1.00 / 0.67 | 0.041s / 1.508s |
| 6 | Employee Benefits | 0.33 / 1.00 | 0.50 / 0.92 / 1.00 / 0.33 | 0.022s / 4.644s | 0.33 / 1.00 | 0.50 / 0.92 / 1.00 / 0.33 | 0.019s / 6.609s |
| 7 | Leave Policy | 0.33 / 1.00 | 1.00 / 0.92 / 1.00 / 0.33 | 0.024s / 0.521s | 0.33 / 1.00 | 1.00 / 0.94 / 1.00 / 0.33 | 0.027s / 0.561s |
| 8 | Hybrid Work | 0.67 / 1.00 | 0.67 / 0.72 / 0.50 / 0.67 | 0.025s / 2.547s | 0.67 / 1.00 | 1.00 / 0.72 / 1.00 / 0.67 | 0.022s / 7.692s |
| 9 | Security & Conduct | 1.00 / 1.00 | N/A / 0.87 / N/A / N/A | 0.020s / 0.609s | 0.67 / 0.67 | 1.00 / 0.77 / 0.75 / 0.67 | 0.027s / 0.798s |
| 10 | Company Overview | 0.33 / 0.50 | N/A / N/A / N/A / N/A | 0.019s / 9.172s | 0.67 / 1.00 | N/A / N/A / N/A / N/A | 0.025s / 9.169s |
| 11 | Attendance Policy | 0.67 / 0.67 | N/A / N/A / N/A / N/A | 0.027s / 9.188s | 0.67 / 0.67 | N/A / N/A / N/A / N/A | 0.024s / 9.184s |
| 12 | Leave Policy | 0.67 / 1.00 | N/A / N/A / N/A / N/A | 0.024s / 9.169s | 0.67 / 1.00 | N/A / N/A / N/A / N/A | 0.030s / 10.257s |
| 13 | Out of Scope | N/A / N/A | N/A / N/A / N/A / N/A | 0.020s / 9.147s | N/A / N/A | N/A / N/A / N/A / N/A | 0.025s / 9.162s |

## 3. Metrics Not Calculated / Errors

- Q9 (basic judge): Error code: 429 - {'error': {'message': 'Rate limit reached for model `openai/gpt-oss-20b` in organization `org_01kr63vk86evsawttk6h67qg09` service tier `on_demand` on tokens per day (TPD): Limit 200000, Used 198059, Requested 2513. Please try again in 4m7.104s. Need more tokens? Upgrade to Dev Tier today at https://console.groq.com/settings/billing', 'type': 'tokens', 'code': 'rate_limit_exceeded'}}
- Q10 (basic): Generation failed: Error code: 429 - {'error': {'message': 'Rate limit reached for model `openai/gpt-oss-20b` in organization `org_01kr63vk86evsawttk6h67qg09` service tier `on_demand` on tokens per day (TPD): Limit 200000, Used 199975, Requested 1599. Please try again in 11m19.968s. Need more tokens? Upgrade to Dev Tier today at https://console.groq.com/settings/billing', 'type': 'tokens', 'code': 'rate_limit_exceeded'}}
- Q10 (basic judge): Generation failed: Error code: 429 - {'error': {'message': 'Rate limit reached for model `openai/gpt-oss-20b` in organization `org_01kr63vk86evsawttk6h67qg09` service tier `on_demand` on tokens per day (TPD): Limit 200000, Used 199975, Requested 1599. Please try again in 11m19.968s. Need more tokens? Upgrade to Dev Tier today at https://console.groq.com/settings/billing', 'type': 'tokens', 'code': 'rate_limit_exceeded'}}
- Q10 (hybrid): Generation failed: Error code: 429 - {'error': {'message': 'Rate limit reached for model `openai/gpt-oss-20b` in organization `org_01kr63vk86evsawttk6h67qg09` service tier `on_demand` on tokens per day (TPD): Limit 200000, Used 199950, Requested 1398. Please try again in 9m42.336s. Need more tokens? Upgrade to Dev Tier today at https://console.groq.com/settings/billing', 'type': 'tokens', 'code': 'rate_limit_exceeded'}}
- Q10 (hybrid judge): Generation failed: Error code: 429 - {'error': {'message': 'Rate limit reached for model `openai/gpt-oss-20b` in organization `org_01kr63vk86evsawttk6h67qg09` service tier `on_demand` on tokens per day (TPD): Limit 200000, Used 199950, Requested 1398. Please try again in 9m42.336s. Need more tokens? Upgrade to Dev Tier today at https://console.groq.com/settings/billing', 'type': 'tokens', 'code': 'rate_limit_exceeded'}}
- Q11 (basic): Generation failed: Error code: 429 - {'error': {'message': 'Rate limit reached for model `openai/gpt-oss-20b` in organization `org_01kr63vk86evsawttk6h67qg09` service tier `on_demand` on tokens per day (TPD): Limit 200000, Used 199925, Requested 1414. Please try again in 9m38.448s. Need more tokens? Upgrade to Dev Tier today at https://console.groq.com/settings/billing', 'type': 'tokens', 'code': 'rate_limit_exceeded'}}
- Q11 (basic judge): Generation failed: Error code: 429 - {'error': {'message': 'Rate limit reached for model `openai/gpt-oss-20b` in organization `org_01kr63vk86evsawttk6h67qg09` service tier `on_demand` on tokens per day (TPD): Limit 200000, Used 199925, Requested 1414. Please try again in 9m38.448s. Need more tokens? Upgrade to Dev Tier today at https://console.groq.com/settings/billing', 'type': 'tokens', 'code': 'rate_limit_exceeded'}}
- Q11 (hybrid): Generation failed: Error code: 429 - {'error': {'message': 'Rate limit reached for model `openai/gpt-oss-20b` in organization `org_01kr63vk86evsawttk6h67qg09` service tier `on_demand` on tokens per day (TPD): Limit 200000, Used 199900, Requested 1414. Please try again in 9m27.648s. Need more tokens? Upgrade to Dev Tier today at https://console.groq.com/settings/billing', 'type': 'tokens', 'code': 'rate_limit_exceeded'}}
- Q11 (hybrid judge): Generation failed: Error code: 429 - {'error': {'message': 'Rate limit reached for model `openai/gpt-oss-20b` in organization `org_01kr63vk86evsawttk6h67qg09` service tier `on_demand` on tokens per day (TPD): Limit 200000, Used 199900, Requested 1414. Please try again in 9m27.648s. Need more tokens? Upgrade to Dev Tier today at https://console.groq.com/settings/billing', 'type': 'tokens', 'code': 'rate_limit_exceeded'}}
- Q12 (basic): Generation failed: Error code: 429 - {'error': {'message': 'Rate limit reached for model `openai/gpt-oss-20b` in organization `org_01kr63vk86evsawttk6h67qg09` service tier `on_demand` on tokens per day (TPD): Limit 200000, Used 199876, Requested 1552. Please try again in 10m16.896s. Need more tokens? Upgrade to Dev Tier today at https://console.groq.com/settings/billing', 'type': 'tokens', 'code': 'rate_limit_exceeded'}}
- Q12 (basic judge): Generation failed: Error code: 429 - {'error': {'message': 'Rate limit reached for model `openai/gpt-oss-20b` in organization `org_01kr63vk86evsawttk6h67qg09` service tier `on_demand` on tokens per day (TPD): Limit 200000, Used 199876, Requested 1552. Please try again in 10m16.896s. Need more tokens? Upgrade to Dev Tier today at https://console.groq.com/settings/billing', 'type': 'tokens', 'code': 'rate_limit_exceeded'}}
- Q12 (hybrid): Generation failed: Error code: 429 - {'error': {'message': 'Rate limit reached for model `openai/gpt-oss-20b` in organization `org_01kr63vk86evsawttk6h67qg09` service tier `on_demand` on tokens per day (TPD): Limit 200000, Used 199848, Requested 1391. Please try again in 8m55.248s. Need more tokens? Upgrade to Dev Tier today at https://console.groq.com/settings/billing', 'type': 'tokens', 'code': 'rate_limit_exceeded'}}
- Q12 (hybrid judge): Generation failed: Error code: 429 - {'error': {'message': 'Rate limit reached for model `openai/gpt-oss-20b` in organization `org_01kr63vk86evsawttk6h67qg09` service tier `on_demand` on tokens per day (TPD): Limit 200000, Used 199848, Requested 1391. Please try again in 8m55.248s. Need more tokens? Upgrade to Dev Tier today at https://console.groq.com/settings/billing', 'type': 'tokens', 'code': 'rate_limit_exceeded'}}
- Q13 (basic): Generation failed: Error code: 429 - {'error': {'message': 'Rate limit reached for model `openai/gpt-oss-20b` in organization `org_01kr63vk86evsawttk6h67qg09` service tier `on_demand` on tokens per day (TPD): Limit 200000, Used 199824, Requested 1406. Please try again in 8m51.36s. Need more tokens? Upgrade to Dev Tier today at https://console.groq.com/settings/billing', 'type': 'tokens', 'code': 'rate_limit_exceeded'}}
- Q13 (basic judge): Generation failed: Error code: 429 - {'error': {'message': 'Rate limit reached for model `openai/gpt-oss-20b` in organization `org_01kr63vk86evsawttk6h67qg09` service tier `on_demand` on tokens per day (TPD): Limit 200000, Used 199824, Requested 1406. Please try again in 8m51.36s. Need more tokens? Upgrade to Dev Tier today at https://console.groq.com/settings/billing', 'type': 'tokens', 'code': 'rate_limit_exceeded'}}
- Q13 (hybrid): Generation failed: Error code: 429 - {'error': {'message': 'Rate limit reached for model `openai/gpt-oss-20b` in organization `org_01kr63vk86evsawttk6h67qg09` service tier `on_demand` on tokens per day (TPD): Limit 200000, Used 199799, Requested 1406. Please try again in 8m40.559999999s. Need more tokens? Upgrade to Dev Tier today at https://console.groq.com/settings/billing', 'type': 'tokens', 'code': 'rate_limit_exceeded'}}
- Q13 (hybrid judge): Generation failed: Error code: 429 - {'error': {'message': 'Rate limit reached for model `openai/gpt-oss-20b` in organization `org_01kr63vk86evsawttk6h67qg09` service tier `on_demand` on tokens per day (TPD): Limit 200000, Used 199799, Requested 1406. Please try again in 8m40.559999999s. Need more tokens? Upgrade to Dev Tier today at https://console.groq.com/settings/billing', 'type': 'tokens', 'code': 'rate_limit_exceeded'}}

## 4. Detailed Question-by-Question Breakdown

### Q1: How many casual leave days can an employee take annually?
- **Answerable**: `True` | **Relevant Sources**: `Leave_Policy.txt` | **Relevant Sections**: `1. CASUAL LEAVE`
- **Reference Answer**: Eligible employees receive 12 casual leave days per calendar year.
- **Basic RAG** (`Leave_Policy.txt, Leave_Policy.txt, Leave_Policy.txt` | SecP@3=0.33, SecR@3=1.00, Fact=1.00, SemSim=0.88, Faith=1.00, Rel=0.33, Ret=0.024s, Total=1.611s):
  > An employee is entitled to **12 casual leave days per calendar year**.
- **Hybrid RAG** (`Leave_Policy.txt, Employee_Benefits.txt, Leave_Policy.txt` | SecP@3=0.33, SecR@3=1.00, Fact=1.00, SemSim=0.88, Faith=1.00, Rel=0.33, Ret=0.024s, Total=0.343s):
  > An employee is entitled to **12 casual leave days per calendar year**.

### Q2: What is the grace period for late arrival and after what time is an employee marked late?
- **Answerable**: `True` | **Relevant Sources**: `Attendance_Policy.txt` | **Relevant Sections**: `2. GRACE PERIOD`
- **Reference Answer**: The organization provides a 15-minute grace period, and employees arriving after 9:15 AM are considered late.
- **Basic RAG** (`Attendance_Policy.txt, Attendance_Policy.txt, Work_From_Home_Policy.txt` | SecP@3=0.33, SecR@3=1.00, Fact=1.00, SemSim=0.89, Faith=1.00, Rel=0.33, Ret=0.017s, Total=0.604s):
  > **Grace period:** 15 minutes  
**Late arrival threshold:** Employees arriving after **9:15 AM** are considered late.
- **Hybrid RAG** (`Attendance_Policy.txt, Attendance_Policy.txt, Code_of_Conduct.txt` | SecP@3=0.33, SecR@3=1.00, Fact=1.00, SemSim=0.89, Faith=1.00, Rel=0.33, Ret=0.029s, Total=0.602s):
  > **Grace period:** 15 minutes.  
**Late arrival threshold:** Employees arriving after 9:15 AM are considered late.

### Q3: When is an absence classified as a half-day absence?
- **Answerable**: `True` | **Relevant Sources**: `Attendance_Policy.txt` | **Relevant Sections**: `4. HALF-DAY ABSENCE`
- **Reference Answer**: An absence exceeding four working hours may be classified as a half-day absence, subject to manager and HR review.
- **Basic RAG** (`Attendance_Policy.txt, Leave_Policy.txt, Work_From_Home_Policy.txt` | SecP@3=0.33, SecR@3=1.00, Fact=1.00, SemSim=0.96, Faith=1.00, Rel=0.33, Ret=0.018s, Total=0.553s):
  > An absence is classified as a half‑day absence when it **exceeds four working hours**, and this classification is subject to review by the employee’s manager and HR.
- **Hybrid RAG** (`Attendance_Policy.txt, Leave_Policy.txt, Attendance_Policy.txt` | SecP@3=0.33, SecR@3=1.00, Fact=1.00, SemSim=0.94, Faith=1.00, Rel=0.33, Ret=0.017s, Total=0.465s):
  > An absence is classified as a half‑day when it exceeds **four working hours**, and this classification is subject to review by the employee’s manager and HR.

### Q4: What is the group health insurance coverage amount for eligible employees?
- **Answerable**: `True` | **Relevant Sources**: `Employee_Benefits.txt` | **Relevant Sections**: `1. GROUP HEALTH INSURANCE`
- **Reference Answer**: Eligible employees receive group health insurance coverage of up to INR 5,00,000, subject to the terms, conditions, and exclusions of the insurance policy.
- **Basic RAG** (`Employee_Benefits.txt, Employee_Benefits.txt, Employee_Benefits.txt` | SecP@3=0.33, SecR@3=1.00, Fact=0.67, SemSim=0.91, Faith=1.00, Rel=0.33, Ret=0.019s, Total=0.603s):
  > The group health insurance coverage for eligible employees is up to **INR 5,00,000**.
- **Hybrid RAG** (`Employee_Benefits.txt, Leave_Policy.txt, Employee_Benefits.txt` | SecP@3=0.33, SecR@3=1.00, Fact=0.67, SemSim=0.90, Faith=1.00, Rel=0.33, Ret=0.019s, Total=0.564s):
  > The group health insurance coverage for eligible employees is **up to INR 5,00,000**.

### Q5: How much can employees claim for monthly internet reimbursement under the hybrid arrangement, and what must claims include?
- **Answerable**: `True` | **Relevant Sources**: `Employee_Benefits.txt` | **Relevant Sections**: `2. INTERNET REIMBURSEMENT`
- **Reference Answer**: Eligible employees working under an approved hybrid arrangement can claim internet expenses of up to INR 1,000 per month, and claims must include valid supporting bills.
- **Basic RAG** (`Employee_Benefits.txt, Work_From_Home_Policy.txt, Employee_Benefits.txt` | SecP@3=0.33, SecR@3=1.00, Fact=1.00, SemSim=0.91, Faith=1.00, Rel=0.33, Ret=0.018s, Total=0.656s):
  > Employees can claim **up to INR 1,000 per month** for internet expenses when they are on the approved hybrid arrangement.  
Claims must include **valid supporting bills** (and be submitted through the designated HR reimbursement process with the required supporting documents).
- **Hybrid RAG** (`Employee_Benefits.txt, Employee_Benefits.txt, Work_From_Home_Policy.txt` | SecP@3=0.33, SecR@3=1.00, Fact=1.00, SemSim=0.77, Faith=1.00, Rel=0.67, Ret=0.041s, Total=1.508s):
  > **Monthly internet reimbursement (hybrid arrangement)**  
- **Amount:** Up to **INR 1,000** per month.  
- **Required documentation:** Claims must include **valid supporting bills** (and be submitted through the designated HR process with the required supporting documents).

### Q6: What is the annual learning and certification allowance?
- **Answerable**: `True` | **Relevant Sources**: `Employee_Benefits.txt` | **Relevant Sections**: `3. LEARNING AND CERTIFICATION`
- **Reference Answer**: Eligible employees can receive an annual learning and certification allowance of INR 10,000 for training or certification relevant to their professional development, subject to approval.
- **Basic RAG** (`Employee_Benefits.txt, Employee_Benefits.txt, Work_From_Home_Policy.txt` | SecP@3=0.33, SecR@3=1.00, Fact=0.50, SemSim=0.92, Faith=1.00, Rel=0.33, Ret=0.022s, Total=4.644s):
  > The annual learning and certification allowance is **INR 10,000** for eligible employees.
- **Hybrid RAG** (`Employee_Benefits.txt, Code_of_Conduct.txt, Employee_Benefits.txt` | SecP@3=0.33, SecR@3=1.00, Fact=0.50, SemSim=0.92, Faith=1.00, Rel=0.33, Ret=0.019s, Total=6.609s):
  > The annual learning and certification allowance is **INR 10,000** for eligible employees.

### Q7: How many weeks of maternity leave are eligible employees entitled to?
- **Answerable**: `True` | **Relevant Sources**: `Leave_Policy.txt` | **Relevant Sections**: `4. MATERNITY LEAVE`
- **Reference Answer**: Eligible employees are entitled to 26 weeks of maternity leave, subject to applicable eligibility requirements and governing employment regulations.
- **Basic RAG** (`Leave_Policy.txt, Leave_Policy.txt, Leave_Policy.txt` | SecP@3=0.33, SecR@3=1.00, Fact=1.00, SemSim=0.92, Faith=1.00, Rel=0.33, Ret=0.024s, Total=0.521s):
  > Eligible employees are entitled to **26 weeks of maternity leave**.
- **Hybrid RAG** (`Leave_Policy.txt, Leave_Policy.txt, Leave_Policy.txt` | SecP@3=0.33, SecR@3=1.00, Fact=1.00, SemSim=0.94, Faith=1.00, Rel=0.33, Ret=0.027s, Total=0.561s):
  > Eligible employees are entitled to **26 weeks** of maternity leave.

### Q8: What is the standard hybrid working schedule for office and remote days?
- **Answerable**: `True` | **Relevant Sources**: `Work_From_Home_Policy.txt, Employee_Handbook.txt` | **Relevant Sections**: `1. HYBRID WORKING ARRANGEMENT, 5. WORKING MODEL`
- **Reference Answer**: TechNova's standard hybrid working arrangement consists of three office working days and two remote working days per week.
- **Basic RAG** (`Work_From_Home_Policy.txt, Employee_Handbook.txt, Work_From_Home_Policy.txt` | SecP@3=0.67, SecR@3=1.00, Fact=0.67, SemSim=0.72, Faith=0.50, Rel=0.67, Ret=0.025s, Total=2.547s):
  > The standard hybrid schedule is **three office days and two remote days per week**.  
This applies to eligible roles and requires manager approval.
- **Hybrid RAG** (`Work_From_Home_Policy.txt, Employee_Handbook.txt, Attendance_Policy.txt` | SecP@3=0.67, SecR@3=1.00, Fact=1.00, SemSim=0.72, Faith=1.00, Rel=0.67, Ret=0.022s, Total=7.692s):
  > The standard hybrid schedule is **three office days and two remote days each week**.  
This applies to eligible roles and requires manager approval.

### Q9: Are employees allowed to share company credentials or disclose confidential data?
- **Answerable**: `True` | **Relevant Sources**: `Code_of_Conduct.txt, Work_From_Home_Policy.txt` | **Relevant Sections**: `3. CONFIDENTIALITY, 4. INFORMATION SECURITY, 5. DATA SECURITY`
- **Reference Answer**: No. Company credentials must not be shared, and confidential company, customer, or business information must not be disclosed to unauthorized individuals or shared through unauthorized channels.
- **Basic RAG** (`Code_of_Conduct.txt, Work_From_Home_Policy.txt, Code_of_Conduct.txt` | SecP@3=1.00, SecR@3=1.00, Fact=N/A, SemSim=0.87, Faith=N/A, Rel=N/A, Ret=0.020s, Total=0.609s):
  > **Answer**

No.  
- **Company credentials** must **not** be shared (Code of Conduct – Information Security).  
- **Confidential data** (company, customer, or business information) must **not** be disclosed to unauthorized individuals or shared through unauthorized channels (Code of Conduct – Confidentiality and Work‑From‑Home – Data Security).  

Employees must protect all confidential information and use only approved devices and systems.
- **Hybrid RAG** (`Code_of_Conduct.txt, Work_From_Home_Policy.txt, Code_of_Conduct.txt` | SecP@3=0.67, SecR@3=0.67, Fact=1.00, SemSim=0.77, Faith=0.75, Rel=0.67, Ret=0.027s, Total=0.798s):
  > **Answer**

No.  
Employees are required to **protect confidential company information** and **must not disclose it to unauthorized individuals or through unauthorized channels**. This applies to all company credentials and any confidential data, whether accessed on approved devices or while working remotely.

### Q10: What employee categories does TechNova Solutions employ and how many employees does it have?
- **Answerable**: `True` | **Relevant Sources**: `Employee_Handbook.txt` | **Relevant Sections**: `1. ORGANIZATION OVERVIEW, 2. EMPLOYEE CATEGORIES`
- **Reference Answer**: TechNova Solutions employs full-time and contractual employees and has approximately 500 employees.
- **Basic RAG** (`Employee_Handbook.txt, Employee_Benefits.txt, Work_From_Home_Policy.txt` | SecP@3=0.33, SecR@3=0.50, Fact=N/A, SemSim=N/A, Faith=N/A, Rel=N/A, Ret=0.019s, Total=9.172s):
  > N/A
- **Hybrid RAG** (`Employee_Handbook.txt, Employee_Handbook.txt, Employee_Benefits.txt` | SecP@3=0.67, SecR@3=1.00, Fact=N/A, SemSim=N/A, Faith=N/A, Rel=N/A, Ret=0.025s, Total=9.169s):
  > N/A

### Q11: What are TechNova Solutions' standard working days and hours, and what is required for overtime?
- **Answerable**: `True` | **Relevant Sources**: `Attendance_Policy.txt, Employee_Handbook.txt` | **Relevant Sections**: `1. STANDARD WORKING HOURS, 1. ORGANIZATION OVERVIEW, 5. OVERTIME`
- **Reference Answer**: The standard working schedule is Monday to Friday from 9:00 AM to 6:00 PM. Overtime work requires prior approval from the reporting manager and must be recorded according to attendance procedures.
- **Basic RAG** (`Attendance_Policy.txt, Employee_Handbook.txt, Work_From_Home_Policy.txt` | SecP@3=0.67, SecR@3=0.67, Fact=N/A, SemSim=N/A, Faith=N/A, Rel=N/A, Ret=0.027s, Total=9.188s):
  > N/A
- **Hybrid RAG** (`Attendance_Policy.txt, Employee_Handbook.txt, Work_From_Home_Policy.txt` | SecP@3=0.67, SecR@3=0.67, Fact=N/A, SemSim=N/A, Faith=N/A, Rel=N/A, Ret=0.024s, Total=9.184s):
  > N/A

### Q12: How many days of sick leave and paternity leave do eligible employees receive, and what may HR request for extended illness?
- **Answerable**: `True` | **Relevant Sources**: `Leave_Policy.txt` | **Relevant Sections**: `2. SICK LEAVE, 5. PATERNITY LEAVE`
- **Reference Answer**: Eligible employees receive 10 sick leave days per calendar year and 10 working days of paternity leave. For extended medical absence, HR may request supporting medical documents.
- **Basic RAG** (`Leave_Policy.txt, Leave_Policy.txt, Leave_Policy.txt` | SecP@3=0.67, SecR@3=1.00, Fact=N/A, SemSim=N/A, Faith=N/A, Rel=N/A, Ret=0.024s, Total=9.169s):
  > N/A
- **Hybrid RAG** (`Leave_Policy.txt, Leave_Policy.txt, Leave_Policy.txt` | SecP@3=0.67, SecR@3=1.00, Fact=N/A, SemSim=N/A, Faith=N/A, Rel=N/A, Ret=0.030s, Total=10.257s):
  > N/A

### Q13: What is TechNova Solutions' international travel allowance or relocation bonus policy?
- **Answerable**: `False` | **Relevant Sources**: `None (out-of-scope)` | **Relevant Sections**: `None`
- **Reference Answer**: This information is not available in the provided TechNova Solutions HR policy documents.
- **Basic RAG** (`Employee_Benefits.txt, Leave_Policy.txt, Work_From_Home_Policy.txt` | SecP@3=N/A, SecR@3=N/A, Fact=N/A, SemSim=N/A, Faith=N/A, Rel=N/A, Ret=0.020s, Total=9.147s):
  > N/A
- **Hybrid RAG** (`Employee_Benefits.txt, Attendance_Policy.txt, Leave_Policy.txt` | SecP@3=N/A, SecR@3=N/A, Fact=N/A, SemSim=N/A, Faith=N/A, Rel=N/A, Ret=0.025s, Total=9.162s):
  > N/A
