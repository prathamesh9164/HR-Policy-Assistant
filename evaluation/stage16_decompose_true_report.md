# TechNova HR Policy Assistant — Audited RAG Evaluation Report

- **Evaluated At (UTC)**: `2026-12-07T16:16:35.481561+00:00`
- **Dataset**: `test_dataset.json` (13 questions; 12 answerable, 1 out-of-scope)
- **Top-K Retrieved Chunks**: `3` (retriever warm-up performed before timing; API sleep excluded)
- **Hybrid Query Decomposition**: `True`
- **Generator & Judge LLM**: `openai/gpt-oss-20b` (Groq, `temperature=0`)
- **Embedding Model**: `sentence-transformers/all-MiniLM-L6-v2`

## 1. Summary Comparison: Basic RAG vs. Hybrid RAG

| Metric Category | Metric | Basic RAG (ChromaDB) | Hybrid RAG (BM25 + ChromaDB) |
| :--- | :--- | :---: | :---: |
| **Execution** | Successful End-to-End Runs | 3/13 | 4/13 |
| **Retrieval (Source)** | Source Hit@3 (answerable) | 12/12 | 12/12 |
| **Retrieval (Source)** | Source Precision@3 (deduped chunks) | 0.78 [12/13] | 0.75 [12/13] |
| **Retrieval (Source)** | Source Recall@3 | 1.00 [12/13] | 1.00 [12/13] |
| **Retrieval (Section)** | Section Precision@3 | 0.47 [12/13] | 0.53 [12/13] |
| **Retrieval (Section)** | Section Recall@3 | 0.93 [12/13] | 1.00 [12/13] |
| **Answer Quality** | Factual Answer Correctness (Atomic F1) | 1.00 [2/13] | 1.00 [1/13] |
| **Similarity (Separate)** | Answer Semantic Similarity (MiniLM cosine) | 0.91 [3/13] | 0.77 [4/13] |
| **Grounding** | Faithfulness (context-supported + valid abstention) | 1.00 [2/13] | 1.00 [1/13] |
| **Context Quality** | Context Relevance (LLM Judge) | 0.33 [2/13] | 0.33 [1/13] |
| **Context Quality** | Context Precision@3 (MAP) | 1.00 [2/13] | 1.00 [1/13] |
| **Context Quality** | Context Embedding Similarity | 0.58 | 0.55 |
| **Latency** | Retrieval Latency (warm) | 0.009s (med 0.009s) | 0.017s (med 0.010s) |
| **Latency** | Generation Latency (incl. retries) | 10.331s (med 3.673s) [3/13] | 21.401s (med 2.239s) [4/13] |
| **Latency** | Total Response Latency | 14.154s (med 9.438s) | 13.120s (med 9.369s) |

## 2. Per-Question Metrics Comparison

| # | Category | Basic Sec P@3 / R@3 | Basic Fact / SemSim / Faith / Rel | Basic Ret / Total | Hybrid Sec P@3 / R@3 | Hybrid Fact / SemSim / Faith / Rel | Hybrid Ret / Total |
| :---: | :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| 1 | Leave Policy | 0.33 / 1.00 | 1.00 / 0.88 / 1.00 / 0.33 | 0.009s / 3.683s | 0.33 / 1.00 | 1.00 / 0.88 / 1.00 / 0.33 | 0.009s / 0.749s |
| 2 | Attendance Policy | 0.33 / 1.00 | 1.00 / 0.89 / 1.00 / 0.33 | 0.011s / 0.567s | 0.33 / 1.00 | N/A / 0.89 / N/A / N/A | 0.029s / 0.616s |
| 3 | Attendance Policy | 0.33 / 1.00 | N/A / 0.96 / N/A / N/A | 0.009s / 26.771s | 0.33 / 1.00 | N/A / N/A / N/A / N/A | 0.010s / 9.439s |
| 4 | Employee Benefits | 0.33 / 1.00 | N/A / N/A / N/A / N/A | 0.009s / 9.334s | 0.33 / 1.00 | N/A / N/A / N/A / N/A | 0.009s / 9.338s |
| 5 | Employee Benefits | 0.33 / 1.00 | N/A / N/A / N/A / N/A | 0.009s / 67.681s | 0.33 / 1.00 | N/A / 0.77 / N/A / N/A | 0.027s / 3.766s |
| 6 | Employee Benefits | 0.33 / 1.00 | N/A / N/A / N/A / N/A | 0.009s / 9.359s | 0.33 / 1.00 | N/A / N/A / N/A / N/A | 0.010s / 9.310s |
| 7 | Leave Policy | 0.33 / 1.00 | N/A / N/A / N/A / N/A | 0.009s / 9.384s | 0.33 / 1.00 | N/A / N/A / N/A / N/A | 0.010s / 9.456s |
| 8 | Hybrid Work | 0.67 / 1.00 | N/A / N/A / N/A / N/A | 0.010s / 9.438s | 0.67 / 1.00 | N/A / N/A / N/A / N/A | 0.009s / 9.351s |
| 9 | Security & Conduct | 1.00 / 1.00 | N/A / N/A / N/A / N/A | 0.008s / 9.395s | 1.00 / 1.00 | N/A / N/A / N/A / N/A | 0.011s / 9.372s |
| 10 | Company Overview | 0.33 / 0.50 | N/A / N/A / N/A / N/A | 0.009s / 9.473s | 0.67 / 1.00 | N/A / N/A / N/A / N/A | 0.026s / 9.438s |
| 11 | Attendance Policy | 0.67 / 0.67 | N/A / N/A / N/A / N/A | 0.010s / 9.466s | 1.00 / 1.00 | N/A / N/A / N/A / N/A | 0.026s / 9.369s |
| 12 | Leave Policy | 0.67 / 1.00 | N/A / N/A / N/A / N/A | 0.011s / 9.505s | 0.67 / 1.00 | N/A / N/A / N/A / N/A | 0.028s / 9.815s |
| 13 | Out of Scope | N/A / N/A | N/A / N/A / N/A / N/A | 0.010s / 9.947s | N/A / N/A | N/A / 0.53 / N/A / N/A | 0.010s / 80.547s |

## 3. Metrics Not Calculated / Errors

- Q2 (hybrid judge): Error code: 429 - {'error': {'message': 'Rate limit reached for model `openai/gpt-oss-20b` in organization `org_01kr63vk86evsawttk6h67qg09` service tier `on_demand` on tokens per day (TPD): Limit 200000, Used 199429, Requested 1164. Please try again in 4m16.176s. Need more tokens? Upgrade to Dev Tier today at https://console.groq.com/settings/billing', 'type': 'tokens', 'code': 'rate_limit_exceeded'}}
- Q3 (basic judge): Error code: 429 - {'error': {'message': 'Rate limit reached for model `openai/gpt-oss-20b` in organization `org_01kr63vk86evsawttk6h67qg09` service tier `on_demand` on tokens per day (TPD): Limit 200000, Used 199796, Requested 1171. Please try again in 6m57.744s. Need more tokens? Upgrade to Dev Tier today at https://console.groq.com/settings/billing', 'type': 'tokens', 'code': 'rate_limit_exceeded'}}
- Q3 (hybrid): Generation failed: Error code: 429 - {'error': {'message': 'Rate limit reached for model `openai/gpt-oss-20b` in organization `org_01kr63vk86evsawttk6h67qg09` service tier `on_demand` on tokens per day (TPD): Limit 200000, Used 199771, Requested 651. Please try again in 3m2.304s. Need more tokens? Upgrade to Dev Tier today at https://console.groq.com/settings/billing', 'type': 'tokens', 'code': 'rate_limit_exceeded'}}
- Q3 (hybrid judge): Generation failed: Error code: 429 - {'error': {'message': 'Rate limit reached for model `openai/gpt-oss-20b` in organization `org_01kr63vk86evsawttk6h67qg09` service tier `on_demand` on tokens per day (TPD): Limit 200000, Used 199771, Requested 651. Please try again in 3m2.304s. Need more tokens? Upgrade to Dev Tier today at https://console.groq.com/settings/billing', 'type': 'tokens', 'code': 'rate_limit_exceeded'}}
- Q4 (basic): Generation failed: Error code: 429 - {'error': {'message': 'Rate limit reached for model `openai/gpt-oss-20b` in organization `org_01kr63vk86evsawttk6h67qg09` service tier `on_demand` on tokens per day (TPD): Limit 200000, Used 199746, Requested 654. Please try again in 2m52.8s. Need more tokens? Upgrade to Dev Tier today at https://console.groq.com/settings/billing', 'type': 'tokens', 'code': 'rate_limit_exceeded'}}
- Q4 (basic judge): Generation failed: Error code: 429 - {'error': {'message': 'Rate limit reached for model `openai/gpt-oss-20b` in organization `org_01kr63vk86evsawttk6h67qg09` service tier `on_demand` on tokens per day (TPD): Limit 200000, Used 199746, Requested 654. Please try again in 2m52.8s. Need more tokens? Upgrade to Dev Tier today at https://console.groq.com/settings/billing', 'type': 'tokens', 'code': 'rate_limit_exceeded'}}
- Q4 (hybrid): Generation failed: Error code: 429 - {'error': {'message': 'Rate limit reached for model `openai/gpt-oss-20b` in organization `org_01kr63vk86evsawttk6h67qg09` service tier `on_demand` on tokens per day (TPD): Limit 200000, Used 199721, Requested 418. Please try again in 1m0.047999999s. Need more tokens? Upgrade to Dev Tier today at https://console.groq.com/settings/billing', 'type': 'tokens', 'code': 'rate_limit_exceeded'}}
- Q4 (hybrid judge): Generation failed: Error code: 429 - {'error': {'message': 'Rate limit reached for model `openai/gpt-oss-20b` in organization `org_01kr63vk86evsawttk6h67qg09` service tier `on_demand` on tokens per day (TPD): Limit 200000, Used 199721, Requested 418. Please try again in 1m0.047999999s. Need more tokens? Upgrade to Dev Tier today at https://console.groq.com/settings/billing', 'type': 'tokens', 'code': 'rate_limit_exceeded'}}
- Q5 (basic): Generation failed: Error code: 429 - {'error': {'message': 'Rate limit reached for model `openai/gpt-oss-20b` in organization `org_01kr63vk86evsawttk6h67qg09` service tier `on_demand` on tokens per day (TPD): Limit 200000, Used 199561, Requested 648. Please try again in 1m30.288s. Need more tokens? Upgrade to Dev Tier today at https://console.groq.com/settings/billing', 'type': 'tokens', 'code': 'rate_limit_exceeded'}}
- Q5 (basic judge): Generation failed: Error code: 429 - {'error': {'message': 'Rate limit reached for model `openai/gpt-oss-20b` in organization `org_01kr63vk86evsawttk6h67qg09` service tier `on_demand` on tokens per day (TPD): Limit 200000, Used 199561, Requested 648. Please try again in 1m30.288s. Need more tokens? Upgrade to Dev Tier today at https://console.groq.com/settings/billing', 'type': 'tokens', 'code': 'rate_limit_exceeded'}}
- Q5 (hybrid judge): Error code: 429 - {'error': {'message': 'Rate limit reached for model `openai/gpt-oss-20b` in organization `org_01kr63vk86evsawttk6h67qg09` service tier `on_demand` on tokens per day (TPD): Limit 200000, Used 199978, Requested 1232. Please try again in 8m42.72s. Need more tokens? Upgrade to Dev Tier today at https://console.groq.com/settings/billing', 'type': 'tokens', 'code': 'rate_limit_exceeded'}}
- Q6 (basic): Generation failed: Error code: 429 - {'error': {'message': 'Rate limit reached for model `openai/gpt-oss-20b` in organization `org_01kr63vk86evsawttk6h67qg09` service tier `on_demand` on tokens per day (TPD): Limit 200000, Used 199953, Requested 535. Please try again in 3m30.816s. Need more tokens? Upgrade to Dev Tier today at https://console.groq.com/settings/billing', 'type': 'tokens', 'code': 'rate_limit_exceeded'}}
- Q6 (basic judge): Generation failed: Error code: 429 - {'error': {'message': 'Rate limit reached for model `openai/gpt-oss-20b` in organization `org_01kr63vk86evsawttk6h67qg09` service tier `on_demand` on tokens per day (TPD): Limit 200000, Used 199953, Requested 535. Please try again in 3m30.816s. Need more tokens? Upgrade to Dev Tier today at https://console.groq.com/settings/billing', 'type': 'tokens', 'code': 'rate_limit_exceeded'}}
- Q6 (hybrid): Generation failed: Error code: 429 - {'error': {'message': 'Rate limit reached for model `openai/gpt-oss-20b` in organization `org_01kr63vk86evsawttk6h67qg09` service tier `on_demand` on tokens per day (TPD): Limit 200000, Used 199928, Requested 629. Please try again in 4m0.624s. Need more tokens? Upgrade to Dev Tier today at https://console.groq.com/settings/billing', 'type': 'tokens', 'code': 'rate_limit_exceeded'}}
- Q6 (hybrid judge): Generation failed: Error code: 429 - {'error': {'message': 'Rate limit reached for model `openai/gpt-oss-20b` in organization `org_01kr63vk86evsawttk6h67qg09` service tier `on_demand` on tokens per day (TPD): Limit 200000, Used 199928, Requested 629. Please try again in 4m0.624s. Need more tokens? Upgrade to Dev Tier today at https://console.groq.com/settings/billing', 'type': 'tokens', 'code': 'rate_limit_exceeded'}}
- Q7 (basic): Generation failed: Error code: 429 - {'error': {'message': 'Rate limit reached for model `openai/gpt-oss-20b` in organization `org_01kr63vk86evsawttk6h67qg09` service tier `on_demand` on tokens per day (TPD): Limit 200000, Used 199903, Requested 533. Please try again in 3m8.352s. Need more tokens? Upgrade to Dev Tier today at https://console.groq.com/settings/billing', 'type': 'tokens', 'code': 'rate_limit_exceeded'}}
- Q7 (basic judge): Generation failed: Error code: 429 - {'error': {'message': 'Rate limit reached for model `openai/gpt-oss-20b` in organization `org_01kr63vk86evsawttk6h67qg09` service tier `on_demand` on tokens per day (TPD): Limit 200000, Used 199903, Requested 533. Please try again in 3m8.352s. Need more tokens? Upgrade to Dev Tier today at https://console.groq.com/settings/billing', 'type': 'tokens', 'code': 'rate_limit_exceeded'}}
- Q7 (hybrid): Generation failed: Error code: 429 - {'error': {'message': 'Rate limit reached for model `openai/gpt-oss-20b` in organization `org_01kr63vk86evsawttk6h67qg09` service tier `on_demand` on tokens per day (TPD): Limit 200000, Used 199877, Requested 533. Please try again in 2m57.12s. Need more tokens? Upgrade to Dev Tier today at https://console.groq.com/settings/billing', 'type': 'tokens', 'code': 'rate_limit_exceeded'}}
- Q7 (hybrid judge): Generation failed: Error code: 429 - {'error': {'message': 'Rate limit reached for model `openai/gpt-oss-20b` in organization `org_01kr63vk86evsawttk6h67qg09` service tier `on_demand` on tokens per day (TPD): Limit 200000, Used 199877, Requested 533. Please try again in 2m57.12s. Need more tokens? Upgrade to Dev Tier today at https://console.groq.com/settings/billing', 'type': 'tokens', 'code': 'rate_limit_exceeded'}}
- Q8 (basic): Generation failed: Error code: 429 - {'error': {'message': 'Rate limit reached for model `openai/gpt-oss-20b` in organization `org_01kr63vk86evsawttk6h67qg09` service tier `on_demand` on tokens per day (TPD): Limit 200000, Used 199852, Requested 549. Please try again in 2m53.232s. Need more tokens? Upgrade to Dev Tier today at https://console.groq.com/settings/billing', 'type': 'tokens', 'code': 'rate_limit_exceeded'}}
- Q8 (basic judge): Generation failed: Error code: 429 - {'error': {'message': 'Rate limit reached for model `openai/gpt-oss-20b` in organization `org_01kr63vk86evsawttk6h67qg09` service tier `on_demand` on tokens per day (TPD): Limit 200000, Used 199852, Requested 549. Please try again in 2m53.232s. Need more tokens? Upgrade to Dev Tier today at https://console.groq.com/settings/billing', 'type': 'tokens', 'code': 'rate_limit_exceeded'}}
- Q8 (hybrid): Generation failed: Error code: 429 - {'error': {'message': 'Rate limit reached for model `openai/gpt-oss-20b` in organization `org_01kr63vk86evsawttk6h67qg09` service tier `on_demand` on tokens per day (TPD): Limit 200000, Used 199827, Requested 566. Please try again in 2m49.776s. Need more tokens? Upgrade to Dev Tier today at https://console.groq.com/settings/billing', 'type': 'tokens', 'code': 'rate_limit_exceeded'}}
- Q8 (hybrid judge): Generation failed: Error code: 429 - {'error': {'message': 'Rate limit reached for model `openai/gpt-oss-20b` in organization `org_01kr63vk86evsawttk6h67qg09` service tier `on_demand` on tokens per day (TPD): Limit 200000, Used 199827, Requested 566. Please try again in 2m49.776s. Need more tokens? Upgrade to Dev Tier today at https://console.groq.com/settings/billing', 'type': 'tokens', 'code': 'rate_limit_exceeded'}}
- Q9 (basic): Generation failed: Error code: 429 - {'error': {'message': 'Rate limit reached for model `openai/gpt-oss-20b` in organization `org_01kr63vk86evsawttk6h67qg09` service tier `on_demand` on tokens per day (TPD): Limit 200000, Used 199802, Requested 617. Please try again in 3m1.008s. Need more tokens? Upgrade to Dev Tier today at https://console.groq.com/settings/billing', 'type': 'tokens', 'code': 'rate_limit_exceeded'}}
- Q9 (basic judge): Generation failed: Error code: 429 - {'error': {'message': 'Rate limit reached for model `openai/gpt-oss-20b` in organization `org_01kr63vk86evsawttk6h67qg09` service tier `on_demand` on tokens per day (TPD): Limit 200000, Used 199802, Requested 617. Please try again in 3m1.008s. Need more tokens? Upgrade to Dev Tier today at https://console.groq.com/settings/billing', 'type': 'tokens', 'code': 'rate_limit_exceeded'}}
- Q9 (hybrid): Generation failed: Error code: 429 - {'error': {'message': 'Rate limit reached for model `openai/gpt-oss-20b` in organization `org_01kr63vk86evsawttk6h67qg09` service tier `on_demand` on tokens per day (TPD): Limit 200000, Used 199776, Requested 634. Please try again in 2m57.12s. Need more tokens? Upgrade to Dev Tier today at https://console.groq.com/settings/billing', 'type': 'tokens', 'code': 'rate_limit_exceeded'}}
- Q9 (hybrid judge): Generation failed: Error code: 429 - {'error': {'message': 'Rate limit reached for model `openai/gpt-oss-20b` in organization `org_01kr63vk86evsawttk6h67qg09` service tier `on_demand` on tokens per day (TPD): Limit 200000, Used 199776, Requested 634. Please try again in 2m57.12s. Need more tokens? Upgrade to Dev Tier today at https://console.groq.com/settings/billing', 'type': 'tokens', 'code': 'rate_limit_exceeded'}}
- Q10 (basic): Generation failed: Error code: 429 - {'error': {'message': 'Rate limit reached for model `openai/gpt-oss-20b` in organization `org_01kr63vk86evsawttk6h67qg09` service tier `on_demand` on tokens per day (TPD): Limit 200000, Used 199751, Requested 689. Please try again in 3m10.08s. Need more tokens? Upgrade to Dev Tier today at https://console.groq.com/settings/billing', 'type': 'tokens', 'code': 'rate_limit_exceeded'}}
- Q10 (basic judge): Generation failed: Error code: 429 - {'error': {'message': 'Rate limit reached for model `openai/gpt-oss-20b` in organization `org_01kr63vk86evsawttk6h67qg09` service tier `on_demand` on tokens per day (TPD): Limit 200000, Used 199751, Requested 689. Please try again in 3m10.08s. Need more tokens? Upgrade to Dev Tier today at https://console.groq.com/settings/billing', 'type': 'tokens', 'code': 'rate_limit_exceeded'}}
- Q10 (hybrid): Generation failed: Error code: 429 - {'error': {'message': 'Rate limit reached for model `openai/gpt-oss-20b` in organization `org_01kr63vk86evsawttk6h67qg09` service tier `on_demand` on tokens per day (TPD): Limit 200000, Used 199725, Requested 575. Please try again in 2m9.6s. Need more tokens? Upgrade to Dev Tier today at https://console.groq.com/settings/billing', 'type': 'tokens', 'code': 'rate_limit_exceeded'}}
- Q10 (hybrid judge): Generation failed: Error code: 429 - {'error': {'message': 'Rate limit reached for model `openai/gpt-oss-20b` in organization `org_01kr63vk86evsawttk6h67qg09` service tier `on_demand` on tokens per day (TPD): Limit 200000, Used 199725, Requested 575. Please try again in 2m9.6s. Need more tokens? Upgrade to Dev Tier today at https://console.groq.com/settings/billing', 'type': 'tokens', 'code': 'rate_limit_exceeded'}}
- Q11 (basic): Generation failed: Error code: 429 - {'error': {'message': 'Rate limit reached for model `openai/gpt-oss-20b` in organization `org_01kr63vk86evsawttk6h67qg09` service tier `on_demand` on tokens per day (TPD): Limit 200000, Used 199700, Requested 591. Please try again in 2m5.711999999s. Need more tokens? Upgrade to Dev Tier today at https://console.groq.com/settings/billing', 'type': 'tokens', 'code': 'rate_limit_exceeded'}}
- Q11 (basic judge): Generation failed: Error code: 429 - {'error': {'message': 'Rate limit reached for model `openai/gpt-oss-20b` in organization `org_01kr63vk86evsawttk6h67qg09` service tier `on_demand` on tokens per day (TPD): Limit 200000, Used 199700, Requested 591. Please try again in 2m5.711999999s. Need more tokens? Upgrade to Dev Tier today at https://console.groq.com/settings/billing', 'type': 'tokens', 'code': 'rate_limit_exceeded'}}
- Q11 (hybrid): Generation failed: Error code: 429 - {'error': {'message': 'Rate limit reached for model `openai/gpt-oss-20b` in organization `org_01kr63vk86evsawttk6h67qg09` service tier `on_demand` on tokens per day (TPD): Limit 200000, Used 199675, Requested 573. Please try again in 1m47.136s. Need more tokens? Upgrade to Dev Tier today at https://console.groq.com/settings/billing', 'type': 'tokens', 'code': 'rate_limit_exceeded'}}
- Q11 (hybrid judge): Generation failed: Error code: 429 - {'error': {'message': 'Rate limit reached for model `openai/gpt-oss-20b` in organization `org_01kr63vk86evsawttk6h67qg09` service tier `on_demand` on tokens per day (TPD): Limit 200000, Used 199675, Requested 573. Please try again in 1m47.136s. Need more tokens? Upgrade to Dev Tier today at https://console.groq.com/settings/billing', 'type': 'tokens', 'code': 'rate_limit_exceeded'}}
- Q12 (basic): Generation failed: Error code: 429 - {'error': {'message': 'Rate limit reached for model `openai/gpt-oss-20b` in organization `org_01kr63vk86evsawttk6h67qg09` service tier `on_demand` on tokens per day (TPD): Limit 200000, Used 199649, Requested 659. Please try again in 2m13.055999999s. Need more tokens? Upgrade to Dev Tier today at https://console.groq.com/settings/billing', 'type': 'tokens', 'code': 'rate_limit_exceeded'}}
- Q12 (basic judge): Generation failed: Error code: 429 - {'error': {'message': 'Rate limit reached for model `openai/gpt-oss-20b` in organization `org_01kr63vk86evsawttk6h67qg09` service tier `on_demand` on tokens per day (TPD): Limit 200000, Used 199649, Requested 659. Please try again in 2m13.055999999s. Need more tokens? Upgrade to Dev Tier today at https://console.groq.com/settings/billing', 'type': 'tokens', 'code': 'rate_limit_exceeded'}}
- Q12 (hybrid): Generation failed: Error code: 429 - {'error': {'message': 'Rate limit reached for model `openai/gpt-oss-20b` in organization `org_01kr63vk86evsawttk6h67qg09` service tier `on_demand` on tokens per day (TPD): Limit 200000, Used 199623, Requested 642. Please try again in 1m54.48s. Need more tokens? Upgrade to Dev Tier today at https://console.groq.com/settings/billing', 'type': 'tokens', 'code': 'rate_limit_exceeded'}}
- Q12 (hybrid judge): Generation failed: Error code: 429 - {'error': {'message': 'Rate limit reached for model `openai/gpt-oss-20b` in organization `org_01kr63vk86evsawttk6h67qg09` service tier `on_demand` on tokens per day (TPD): Limit 200000, Used 199623, Requested 642. Please try again in 1m54.48s. Need more tokens? Upgrade to Dev Tier today at https://console.groq.com/settings/billing', 'type': 'tokens', 'code': 'rate_limit_exceeded'}}
- Q13 (basic): Generation failed: Error code: 429 - {'error': {'message': 'Rate limit reached for model `openai/gpt-oss-20b` in organization `org_01kr63vk86evsawttk6h67qg09` service tier `on_demand` on tokens per day (TPD): Limit 200000, Used 199597, Requested 680. Please try again in 1m59.664s. Need more tokens? Upgrade to Dev Tier today at https://console.groq.com/settings/billing', 'type': 'tokens', 'code': 'rate_limit_exceeded'}}
- Q13 (basic judge): Generation failed: Error code: 429 - {'error': {'message': 'Rate limit reached for model `openai/gpt-oss-20b` in organization `org_01kr63vk86evsawttk6h67qg09` service tier `on_demand` on tokens per day (TPD): Limit 200000, Used 199597, Requested 680. Please try again in 1m59.664s. Need more tokens? Upgrade to Dev Tier today at https://console.groq.com/settings/billing', 'type': 'tokens', 'code': 'rate_limit_exceeded'}}
- Q13 (hybrid judge): Error code: 429 - {'error': {'message': 'Rate limit reached for model `openai/gpt-oss-20b` in organization `org_01kr63vk86evsawttk6h67qg09` service tier `on_demand` on tokens per day (TPD): Limit 200000, Used 199915, Requested 1059. Please try again in 7m0.768s. Need more tokens? Upgrade to Dev Tier today at https://console.groq.com/settings/billing', 'type': 'tokens', 'code': 'rate_limit_exceeded'}}

## 4. Detailed Question-by-Question Breakdown

### Q1: How many casual leave days can an employee take annually?
- **Answerable**: `True` | **Relevant Sources**: `Leave_Policy.txt` | **Relevant Sections**: `1. CASUAL LEAVE`
- **Reference Answer**: Eligible employees receive 12 casual leave days per calendar year.
- **Basic RAG** (`Leave_Policy.txt, Leave_Policy.txt, Leave_Policy.txt` | SecP@3=0.33, SecR@3=1.00, Fact=1.00, SemSim=0.88, Faith=1.00, Rel=0.33, Ret=0.009s, Total=3.683s):
  > An employee is entitled to **12 casual leave days per calendar year**.
- **Hybrid RAG** (`Leave_Policy.txt, Leave_Policy.txt, Employee_Benefits.txt` | SecP@3=0.33, SecR@3=1.00, Fact=1.00, SemSim=0.88, Faith=1.00, Rel=0.33, Ret=0.009s, Total=0.749s):
  > An employee is entitled to **12 casual leave days per calendar year**.

### Q2: What is the grace period for late arrival and after what time is an employee marked late?
- **Answerable**: `True` | **Relevant Sources**: `Attendance_Policy.txt` | **Relevant Sections**: `2. GRACE PERIOD`
- **Reference Answer**: The organization provides a 15-minute grace period, and employees arriving after 9:15 AM are considered late.
- **Basic RAG** (`Attendance_Policy.txt, Attendance_Policy.txt, Work_From_Home_Policy.txt` | SecP@3=0.33, SecR@3=1.00, Fact=1.00, SemSim=0.89, Faith=1.00, Rel=0.33, Ret=0.011s, Total=0.567s):
  > **Grace period:** 15 minutes  
**Late arrival threshold:** Employees arriving after **9:15 AM** are considered late.
- **Hybrid RAG** (`Attendance_Policy.txt, Attendance_Policy.txt, Work_From_Home_Policy.txt` | SecP@3=0.33, SecR@3=1.00, Fact=N/A, SemSim=0.89, Faith=N/A, Rel=N/A, Ret=0.029s, Total=0.616s):
  > **Grace period:** 15 minutes  
**Late arrival threshold:** Employees arriving after **9:15 AM** are considered late.

### Q3: When is an absence classified as a half-day absence?
- **Answerable**: `True` | **Relevant Sources**: `Attendance_Policy.txt` | **Relevant Sections**: `4. HALF-DAY ABSENCE`
- **Reference Answer**: An absence exceeding four working hours may be classified as a half-day absence, subject to manager and HR review.
- **Basic RAG** (`Attendance_Policy.txt, Leave_Policy.txt, Work_From_Home_Policy.txt` | SecP@3=0.33, SecR@3=1.00, Fact=N/A, SemSim=0.96, Faith=N/A, Rel=N/A, Ret=0.009s, Total=26.771s):
  > An absence is classified as a half‑day absence when it **exceeds four working hours**, and this classification is subject to review by the employee’s manager and HR.
- **Hybrid RAG** (`Attendance_Policy.txt, Leave_Policy.txt, Work_From_Home_Policy.txt` | SecP@3=0.33, SecR@3=1.00, Fact=N/A, SemSim=N/A, Faith=N/A, Rel=N/A, Ret=0.010s, Total=9.439s):
  > N/A

### Q4: What is the group health insurance coverage amount for eligible employees?
- **Answerable**: `True` | **Relevant Sources**: `Employee_Benefits.txt` | **Relevant Sections**: `1. GROUP HEALTH INSURANCE`
- **Reference Answer**: Eligible employees receive group health insurance coverage of up to INR 5,00,000, subject to the terms, conditions, and exclusions of the insurance policy.
- **Basic RAG** (`Employee_Benefits.txt, Employee_Benefits.txt, Employee_Benefits.txt` | SecP@3=0.33, SecR@3=1.00, Fact=N/A, SemSim=N/A, Faith=N/A, Rel=N/A, Ret=0.009s, Total=9.334s):
  > N/A
- **Hybrid RAG** (`Employee_Benefits.txt, Employee_Benefits.txt, Leave_Policy.txt` | SecP@3=0.33, SecR@3=1.00, Fact=N/A, SemSim=N/A, Faith=N/A, Rel=N/A, Ret=0.009s, Total=9.338s):
  > N/A

### Q5: How much can employees claim for monthly internet reimbursement under the hybrid arrangement, and what must claims include?
- **Answerable**: `True` | **Relevant Sources**: `Employee_Benefits.txt` | **Relevant Sections**: `2. INTERNET REIMBURSEMENT`
- **Reference Answer**: Eligible employees working under an approved hybrid arrangement can claim internet expenses of up to INR 1,000 per month, and claims must include valid supporting bills.
- **Basic RAG** (`Employee_Benefits.txt, Work_From_Home_Policy.txt, Employee_Benefits.txt` | SecP@3=0.33, SecR@3=1.00, Fact=N/A, SemSim=N/A, Faith=N/A, Rel=N/A, Ret=0.009s, Total=67.681s):
  > N/A
- **Hybrid RAG** (`Employee_Benefits.txt, Employee_Benefits.txt, Work_From_Home_Policy.txt` | SecP@3=0.33, SecR@3=1.00, Fact=N/A, SemSim=0.77, Faith=N/A, Rel=N/A, Ret=0.027s, Total=3.766s):
  > **Monthly internet reimbursement (hybrid arrangement)**  
- **Amount:** Up to **INR 1,000** per month.  
- **Required documentation:** Claims must include **valid supporting bills** (and be submitted through the designated HR process with the required supporting documents).

### Q6: What is the annual learning and certification allowance?
- **Answerable**: `True` | **Relevant Sources**: `Employee_Benefits.txt` | **Relevant Sections**: `3. LEARNING AND CERTIFICATION`
- **Reference Answer**: Eligible employees can receive an annual learning and certification allowance of INR 10,000 for training or certification relevant to their professional development, subject to approval.
- **Basic RAG** (`Employee_Benefits.txt, Employee_Benefits.txt, Work_From_Home_Policy.txt` | SecP@3=0.33, SecR@3=1.00, Fact=N/A, SemSim=N/A, Faith=N/A, Rel=N/A, Ret=0.009s, Total=9.359s):
  > N/A
- **Hybrid RAG** (`Employee_Benefits.txt, Employee_Benefits.txt, Code_of_Conduct.txt` | SecP@3=0.33, SecR@3=1.00, Fact=N/A, SemSim=N/A, Faith=N/A, Rel=N/A, Ret=0.010s, Total=9.310s):
  > N/A

### Q7: How many weeks of maternity leave are eligible employees entitled to?
- **Answerable**: `True` | **Relevant Sources**: `Leave_Policy.txt` | **Relevant Sections**: `4. MATERNITY LEAVE`
- **Reference Answer**: Eligible employees are entitled to 26 weeks of maternity leave, subject to applicable eligibility requirements and governing employment regulations.
- **Basic RAG** (`Leave_Policy.txt, Leave_Policy.txt, Leave_Policy.txt` | SecP@3=0.33, SecR@3=1.00, Fact=N/A, SemSim=N/A, Faith=N/A, Rel=N/A, Ret=0.009s, Total=9.384s):
  > N/A
- **Hybrid RAG** (`Leave_Policy.txt, Leave_Policy.txt, Leave_Policy.txt` | SecP@3=0.33, SecR@3=1.00, Fact=N/A, SemSim=N/A, Faith=N/A, Rel=N/A, Ret=0.010s, Total=9.456s):
  > N/A

### Q8: What is the standard hybrid working schedule for office and remote days?
- **Answerable**: `True` | **Relevant Sources**: `Work_From_Home_Policy.txt, Employee_Handbook.txt` | **Relevant Sections**: `1. HYBRID WORKING ARRANGEMENT, 5. WORKING MODEL`
- **Reference Answer**: TechNova's standard hybrid working arrangement consists of three office working days and two remote working days per week.
- **Basic RAG** (`Work_From_Home_Policy.txt, Employee_Handbook.txt, Work_From_Home_Policy.txt` | SecP@3=0.67, SecR@3=1.00, Fact=N/A, SemSim=N/A, Faith=N/A, Rel=N/A, Ret=0.010s, Total=9.438s):
  > N/A
- **Hybrid RAG** (`Work_From_Home_Policy.txt, Employee_Handbook.txt, Attendance_Policy.txt` | SecP@3=0.67, SecR@3=1.00, Fact=N/A, SemSim=N/A, Faith=N/A, Rel=N/A, Ret=0.009s, Total=9.351s):
  > N/A

### Q9: Are employees allowed to share company credentials or disclose confidential data?
- **Answerable**: `True` | **Relevant Sources**: `Code_of_Conduct.txt, Work_From_Home_Policy.txt` | **Relevant Sections**: `3. CONFIDENTIALITY, 4. INFORMATION SECURITY, 5. DATA SECURITY`
- **Reference Answer**: No. Company credentials must not be shared, and confidential company, customer, or business information must not be disclosed to unauthorized individuals or shared through unauthorized channels.
- **Basic RAG** (`Code_of_Conduct.txt, Work_From_Home_Policy.txt, Code_of_Conduct.txt` | SecP@3=1.00, SecR@3=1.00, Fact=N/A, SemSim=N/A, Faith=N/A, Rel=N/A, Ret=0.008s, Total=9.395s):
  > N/A
- **Hybrid RAG** (`Code_of_Conduct.txt, Work_From_Home_Policy.txt, Code_of_Conduct.txt` | SecP@3=1.00, SecR@3=1.00, Fact=N/A, SemSim=N/A, Faith=N/A, Rel=N/A, Ret=0.011s, Total=9.372s):
  > N/A

### Q10: What employee categories does TechNova Solutions employ and how many employees does it have?
- **Answerable**: `True` | **Relevant Sources**: `Employee_Handbook.txt` | **Relevant Sections**: `1. ORGANIZATION OVERVIEW, 2. EMPLOYEE CATEGORIES`
- **Reference Answer**: TechNova Solutions employs full-time and contractual employees and has approximately 500 employees.
- **Basic RAG** (`Employee_Handbook.txt, Employee_Benefits.txt, Work_From_Home_Policy.txt` | SecP@3=0.33, SecR@3=0.50, Fact=N/A, SemSim=N/A, Faith=N/A, Rel=N/A, Ret=0.009s, Total=9.473s):
  > N/A
- **Hybrid RAG** (`Employee_Handbook.txt, Employee_Benefits.txt, Employee_Handbook.txt` | SecP@3=0.67, SecR@3=1.00, Fact=N/A, SemSim=N/A, Faith=N/A, Rel=N/A, Ret=0.026s, Total=9.438s):
  > N/A

### Q11: What are TechNova Solutions' standard working days and hours, and what is required for overtime?
- **Answerable**: `True` | **Relevant Sources**: `Attendance_Policy.txt, Employee_Handbook.txt` | **Relevant Sections**: `1. STANDARD WORKING HOURS, 1. ORGANIZATION OVERVIEW, 5. OVERTIME`
- **Reference Answer**: The standard working schedule is Monday to Friday from 9:00 AM to 6:00 PM. Overtime work requires prior approval from the reporting manager and must be recorded according to attendance procedures.
- **Basic RAG** (`Attendance_Policy.txt, Employee_Handbook.txt, Work_From_Home_Policy.txt` | SecP@3=0.67, SecR@3=0.67, Fact=N/A, SemSim=N/A, Faith=N/A, Rel=N/A, Ret=0.010s, Total=9.466s):
  > N/A
- **Hybrid RAG** (`Attendance_Policy.txt, Attendance_Policy.txt, Employee_Handbook.txt` | SecP@3=1.00, SecR@3=1.00, Fact=N/A, SemSim=N/A, Faith=N/A, Rel=N/A, Ret=0.026s, Total=9.369s):
  > N/A

### Q12: How many days of sick leave and paternity leave do eligible employees receive, and what may HR request for extended illness?
- **Answerable**: `True` | **Relevant Sources**: `Leave_Policy.txt` | **Relevant Sections**: `2. SICK LEAVE, 5. PATERNITY LEAVE`
- **Reference Answer**: Eligible employees receive 10 sick leave days per calendar year and 10 working days of paternity leave. For extended medical absence, HR may request supporting medical documents.
- **Basic RAG** (`Leave_Policy.txt, Leave_Policy.txt, Leave_Policy.txt` | SecP@3=0.67, SecR@3=1.00, Fact=N/A, SemSim=N/A, Faith=N/A, Rel=N/A, Ret=0.011s, Total=9.505s):
  > N/A
- **Hybrid RAG** (`Leave_Policy.txt, Leave_Policy.txt, Leave_Policy.txt` | SecP@3=0.67, SecR@3=1.00, Fact=N/A, SemSim=N/A, Faith=N/A, Rel=N/A, Ret=0.028s, Total=9.815s):
  > N/A

### Q13: What is TechNova Solutions' international travel allowance or relocation bonus policy?
- **Answerable**: `False` | **Relevant Sources**: `None (out-of-scope)` | **Relevant Sections**: `None`
- **Reference Answer**: This information is not available in the provided TechNova Solutions HR policy documents.
- **Basic RAG** (`Employee_Benefits.txt, Leave_Policy.txt, Work_From_Home_Policy.txt` | SecP@3=N/A, SecR@3=N/A, Fact=N/A, SemSim=N/A, Faith=N/A, Rel=N/A, Ret=0.010s, Total=9.947s):
  > N/A
- **Hybrid RAG** (`Employee_Benefits.txt, Leave_Policy.txt, Attendance_Policy.txt` | SecP@3=N/A, SecR@3=N/A, Fact=N/A, SemSim=0.53, Faith=N/A, Rel=N/A, Ret=0.010s, Total=80.547s):
  > I’m sorry, but the provided HR policy context does not contain any information about an international travel allowance or relocation bonus policy.
