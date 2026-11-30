# TechNova Solutions — HR Policy Assistant

[![Live App on Streamlit](https://static.streamlit.io/badges/streamlit_badge_black_white.svg)](https://hr-policy-assistant-prathamesh.streamlit.app/)
**Live Demo:** https://hr-policy-assistant-prathamesh.streamlit.app/

![TechNova HR Policy Assistant Banner](assets/TechNova%20HR%20Policy%20Assistant%20Infographic.png)

---

## What Does This Project Do?

Imagine you just joined TechNova Solutions (a fictional IT company with 500 employees). You have questions like:

- *"How many casual leaves do I get?"*
- *"What time am I marked late?"*
- *"How much health insurance do I get?"*

You could dig through 6 different HR policy documents to find the answer… or you could just **type your question** into this app and get an instant, accurate answer — along with the exact document it came from.

That's what this project does. It's an **AI-powered HR chatbot** that:
1. **Reads** all 6 HR policy documents
2. **Finds** the most relevant paragraphs for your question
3. **Generates** a clear answer using an AI model (LLM)
4. **Shows** you which document the answer came from

---

## But Wait — Why Can't We Just Ask ChatGPT Directly?

Great question. Here's the problem:

> **ChatGPT / any LLM has never seen TechNova's internal HR policies.** If you ask it *"How many casual leaves do I get at TechNova?"*, it will either say *"I don't know"* or worse — **make up a wrong answer** (this is called **hallucination**).

**RAG (Retrieval-Augmented Generation)** solves this:

```
Instead of: "Hey AI, answer this question from your training data"
We do:      "Hey AI, here are the actual HR policy paragraphs — answer ONLY from these"
```

This way the AI **never makes stuff up** — it only answers from real company documents.

---

## The 6 HR Policy Documents

All documents live in the `data/` folder. Here's what each one contains:

| Document | What's Inside | Example Facts |
| :--- | :--- | :--- |
| `Attendance_Policy.txt` | Working hours, late arrival rules, overtime | 9 AM – 6 PM schedule, 15-min grace period, late after 9:15 AM |
| `Code_of_Conduct.txt` | Professional behavior, confidentiality rules | Don't share credentials, report violations to HR |
| `Employee_Benefits.txt` | Insurance, reimbursements, learning budget | Health insurance up to ₹5,00,000, internet ₹1,000/month, learning ₹10,000/year |
| `Employee_Handbook.txt` | Company overview, employee types, onboarding | ~500 employees, full-time & contractual, hybrid model |
| `Leave_Policy.txt` | All types of leave and how to apply | 12 casual, 10 sick, 15 earned, 26 weeks maternity, 10 days paternity |
| `Work_From_Home_Policy.txt` | WFH rules, eligibility, data security | 3 days office + 2 days remote per week |

---

## How Does RAG Work? (Step by Step, Plain English)

Think of it like a **smart librarian**:

### Step 1: Break Documents Into Small Pieces ("Chunks")

The 6 documents are too long to feed entirely into an AI. So we **split** them into smaller pieces of ~500 characters each. This gives us **18 chunks** total.

> **Why 500 characters?** Small enough that each chunk talks about one specific rule (like "casual leave = 12 days"), but big enough to include the full context.

> **What is `chunk_overlap=100`?** The last 100 characters of one chunk are repeated at the start of the next chunk. This prevents cutting a sentence in half at the boundary.

📄 **Code:** `basic_rag/text_splitter.py`

---

### Step 2: Convert Each Chunk Into Numbers ("Embeddings")

Computers can't understand text directly. So we convert each chunk into a list of **384 numbers** (called a "vector" or "embedding") that capture the **meaning** of the text.

> **Example:** The sentence *"Employees get 12 casual leave days"* might become `[0.055, 0.003, 0.050, ...]` — a list of 384 decimal numbers.
>
> Two sentences with **similar meaning** will have **similar numbers**, even if the words are different. So *"How many casual leaves do I get?"* will be numerically close to *"Employees get 12 casual leave days"*.

We use a small, free model called **`all-MiniLM-L6-v2`** from HuggingFace. It runs entirely on your CPU — no GPU, no paid API, no internet needed after the first download.

📄 **Code:** `basic_rag/embedding_model.py`

---

### Step 3: Store the Chunks in a Database ("Vector Store")

We save all 18 chunks (along with their 384-number embeddings) into a database called **ChromaDB**. This database is specially designed to quickly find chunks whose numbers are most similar to a question's numbers.

> **Think of it like:** A filing cabinet where documents are organized by *meaning*, not alphabetically. When you ask a question, ChromaDB finds the 3 chunks whose meaning is closest to your question.

The database is saved locally in `basic_rag/chroma_db/` — no cloud service needed.

📄 **Code:** `basic_rag/vector_store.py`

---

### Step 4: User Asks a Question → Find Relevant Chunks ("Retrieval")

When you type *"How many casual leave days can I take?"*:
1. Your question is converted into 384 numbers (using the same embedding model from Step 2)
2. ChromaDB compares your question's numbers against all 18 stored chunks
3. It returns the **top 3 most similar chunks** (which will be from `Leave_Policy.txt`)

📄 **Code:** `basic_rag/vector_store.py` → `similarity_search(query, k=3)`

---

### Step 5: Send Chunks + Question to the AI ("Generation")

Now we build a **prompt** (a carefully written instruction) for the AI:

```
SYSTEM: You are an HR Policy Assistant for TechNova Solutions.
        Answer ONLY from the provided context. Don't make stuff up.

USER:   Here are the relevant HR policy paragraphs:
        [chunk 1 from Leave_Policy.txt]
        [chunk 2 from Leave_Policy.txt]
        [chunk 3 from Leave_Policy.txt]

        Question: How many casual leave days can I take?
```

The AI reads ONLY those 3 chunks and generates:
> *"Employees are entitled to **12 casual leave days per calendar year**."*

We use **Groq** (a fast, free API) to run the AI model `openai/gpt-oss-20b` with `temperature=0` (which means: give the most factual, deterministic answer — no creative randomness).

📄 **Code:** `basic_rag/rag_chain.py`

---

## The Complete Pipeline (Visual Summary)

```
 Your Question: "How many casual leaves do I get?"
       │
       ▼
 ┌─────────────────────────────────────────────────┐
 │  STEP 1: document_loader.py                     │
 │  Load 6 .txt files from data/ folder            │
 └──────────────────────┬──────────────────────────┘
                        ▼
 ┌─────────────────────────────────────────────────┐
 │  STEP 2: text_splitter.py                       │
 │  Split into 18 chunks (500 chars, 100 overlap)  │
 └──────────────────────┬──────────────────────────┘
                        ▼
 ┌─────────────────────────────────────────────────┐
 │  STEP 3: embedding_model.py                     │
 │  Convert each chunk → 384 numbers (MiniLM)      │
 └──────────────────────┬──────────────────────────┘
                        ▼
 ┌─────────────────────────────────────────────────┐
 │  STEP 4: vector_store.py                        │
 │  Save 18 chunks + embeddings into ChromaDB      │
 │  Then: find top 3 chunks matching your question │
 └──────────────────────┬──────────────────────────┘
                        ▼
 ┌─────────────────────────────────────────────────┐
 │  STEP 5: rag_chain.py                           │
 │  Prompt template + 3 chunks → Groq LLM → Answer │
 └──────────────────────┬──────────────────────────┘
                        ▼
 Answer: "You get 12 casual leave days per year."
 Source: Leave_Policy.txt
```

**That's Basic RAG (Version 1)!** All the code for this lives in the `basic_rag/` folder.

---

## Version 2: Hybrid RAG — What's Different and Why?

Basic RAG uses only **semantic search** (finding chunks by meaning). But what if the user searches for an exact number or specific term?

**Example problem:**
- User asks: *"What is the 15-minute grace period?"*
- Semantic search understands the **concept** of "grace period" but might miss the exact term "15-minute" if other chunks are conceptually similar.

**Solution: Combine two types of search!**

### Two Search Methods, Side by Side

| | **Semantic Search (ChromaDB)** | **Keyword Search (BM25)** |
| :--- | :--- | :--- |
| **How it works** | Compares meaning using 384-number vectors | Counts exact word matches (like Google search) |
| **Good at** | Understanding paraphrased questions | Finding exact terms, numbers, amounts |
| **Example** | *"medical time off"* → finds *"Sick Leave"* | *"15-minute"* → finds chunks containing "15-minute" |
| **Weakness** | Might miss exact keywords/numbers | Doesn't understand synonyms or meaning |

### How Hybrid RAG Combines Them

```
 Your Question
       │
       ├──────────────────────┐
       ▼                      ▼
 BM25 Keyword Search    ChromaDB Semantic Search
 (finds exact words)    (finds similar meaning)
   Top 3 results          Top 3 results
       │                      │
       └──────────┬───────────┘
                  ▼
    Reciprocal Rank Fusion (RRF)
    (merges both lists — chunks that
     appear in BOTH lists rank highest)
                  │
                  ▼
        Top 3 Combined Chunks
                  │
                  ▼
     Groq LLM → Grounded Answer
```

> **What is Reciprocal Rank Fusion (RRF)?**
>
> Imagine BM25 gives you results ranked: A, B, C
> And ChromaDB gives you results ranked: B, D, A
>
> Chunk **B** appears high in BOTH lists → it gets the highest combined score.
> Chunk **A** appears in both but lower → it gets a medium score.
> Chunks **C** and **D** only appear in one list → lower scores.
>
> This way, chunks that are relevant in BOTH keyword AND meaning get priority.

The weights are set to `50% BM25 + 50% ChromaDB` — both search methods are equally important.

📄 **Code:** `hybrid_rag/bm25_retriever.py`, `hybrid_rag/hybrid_retriever.py`, `hybrid_rag/hybrid_rag_chain.py`

---

## Every File Explained (What It Does, Line by Line)

### `data/` folder

| File | Purpose |
| :--- | :--- |
| `create_hr_documents.py` | Script that creates the 6 `.txt` policy files |
| `validate_dataset.py` | Checks all 6 files exist and aren't empty; prints word counts |
| `*.txt` files | The actual HR policy documents (905 words total) |

### `basic_rag/` folder (Version 1 — Basic RAG)

| File | Key Function | What It Does |
| :--- | :--- | :--- |
| `document_loader.py` | `load_hr_documents()` | Finds all `.txt` files in `data/`, reads each one using LangChain's `TextLoader`, returns a list of 6 documents |
| `text_splitter.py` | `split_hr_documents()` | Takes those 6 documents and splits them into 18 smaller chunks using `RecursiveCharacterTextSplitter` |
| `embedding_model.py` | `get_embedding_model()` | Loads the HuggingFace `all-MiniLM-L6-v2` model that converts text → 384 numbers |
| `vector_store.py` | `build_vector_store()` | Takes 18 chunks → converts to embeddings → saves into ChromaDB at `basic_rag/chroma_db/` |
| `vector_store.py` | `load_vector_store()` | Opens the saved ChromaDB database from disk (used when answering questions) |
| `vector_store.py` | `search_hr_policies(query)` | Standalone test: searches ChromaDB and prints top 3 matching chunks |
| `rag_chain.py` | `answer_hr_question(question)` | The full pipeline: loads ChromaDB → finds top 3 chunks → builds prompt → sends to Groq → prints answer + sources |

### `hybrid_rag/` folder (Version 2 — Hybrid RAG)

| File | Key Function | What It Does |
| :--- | :--- | :--- |
| `bm25_retriever.py` | `get_bm25_retriever(k=3)` | Loads the same 18 chunks and builds a BM25 keyword search index over them |
| `hybrid_retriever.py` | `get_hybrid_retriever(k=3)` | Combines `BM25Retriever` + `ChromaDB.as_retriever()` using `EnsembleRetriever` with 50/50 weights |
| `hybrid_rag_chain.py` | `answer_hr_question(question)` | Same as basic_rag version, but uses the hybrid retriever instead of ChromaDB-only |

### `evaluation/` folder

| File | Purpose |
| :--- | :--- |
| `evaluate_rag.py` | Runs 10 HR questions through BOTH Basic RAG and Hybrid RAG, measures response time, checks if the correct source was found |
| `evaluation_results.json` | Raw results (every answer, source, and timing) in JSON format |
| `evaluation_report.md` | Formatted comparison table showing both systems side by side |

### Root files

| File | Purpose |
| :--- | :--- |
| `app.py` | The Streamlit web application — chat interface, mode toggle, sample question buttons, source display |
| `requirements.txt` | All Python packages needed (with exact version numbers) |
| `.env` | Your secret API key for Groq (not committed to Git — listed in `.gitignore`) |
| `.gitignore` | Tells Git to ignore `.env`, `chroma_db/`, `__pycache__/`, `.venv/`, etc. |

---

## The Streamlit Web App (`app.py`)

The web app has three special features beyond the basic pipeline:

### Feature 1: Chat Interface with Memory

Instead of a one-shot question box, the app keeps a **conversation history** using `st.session_state.messages`. This means you can ask follow-up questions:

```
You:  "How many casual leaves do I get?"
Bot:  "12 casual leave days per year."
You:  "How do I apply for it?"          ← follow-up!
Bot:  "Submit leave requests through the HR system with manager approval."
```

The app detects short follow-ups (6 words or fewer) and automatically combines them with your previous question before searching, so the retriever finds the right documents.

### Feature 2: Clickable Sample Questions

5 pre-written questions appear as buttons in the sidebar. Click one and it instantly runs — great for demos and testing.

### Feature 3: Basic RAG vs Hybrid RAG Toggle

A radio button in the sidebar lets you switch between:
- **Hybrid RAG (BM25 + ChromaDB)** — the improved version
- **Basic RAG (ChromaDB only)** — the simpler version

Each answer shows which mode was used and the exact response time, so you can compare them live.

---

## Testing & Evaluation Results

We tested both systems with **10 carefully chosen questions** — at least one from each of the 6 policy documents. Each question has a known correct answer so we can verify accuracy.

### Summary

| Metric | Basic RAG | Hybrid RAG |
| :--- | :---: | :---: |
| **Correct source found (out of 10)** | 10/10 (100%) | 10/10 (100%) |
| **Answer accuracy** | 10/10 (100%) | 10/10 (100%) |
| **Average response time** | 0.63 seconds | 0.71 seconds |

### Sample Question & Answer

**Question:** *"How many casual leave days can an employee take annually?"*

| | Basic RAG | Hybrid RAG |
| :--- | :--- | :--- |
| **Answer** | "An employee is entitled to **12 casual leave days per calendar year**." | "Employees are entitled to **12 casual leave days per calendar year** (subject to eligibility)." |
| **Source found** | Leave_Policy.txt ✅ | Leave_Policy.txt ✅ |
| **Time** | 0.85s | 0.93s |

> **Why are both 100%?** With only 18 chunks from 6 small documents, both search methods find the right chunks easily. The real advantage of Hybrid RAG shows up with **hundreds of documents** where exact keywords (like `₹5,00,000` or `9:15 AM`) might get lost in pure semantic search.

Full results with all 10 questions: see `evaluation/evaluation_report.md`

---

## Tech Stack Explained (What Each Library Does)

| Library | Why We Need It |
| :--- | :--- |
| **`langchain`** | The main framework that connects everything — loading documents, splitting text, calling the AI, building chains |
| **`langchain-community`** | Provides `TextLoader` (reads .txt files) and `BM25Retriever` (keyword search) |
| **`langchain-text-splitters`** | Provides `RecursiveCharacterTextSplitter` to break documents into chunks |
| **`langchain-huggingface`** | Connects LangChain to the HuggingFace embedding model (`all-MiniLM-L6-v2`) |
| **`langchain-chroma`** | Connects LangChain to the ChromaDB vector database |
| **`langchain-classic`** | Provides `EnsembleRetriever` for combining BM25 + ChromaDB (Reciprocal Rank Fusion) |
| **`langchain-groq`** | Connects LangChain to the Groq API (for fast LLM responses) |
| **`sentence-transformers`** | The actual embedding model that converts text → 384-dim vectors (runs locally on CPU) |
| **`chromadb`** | The vector database that stores and searches embeddings |
| **`rank-bm25`** | The BM25 algorithm for keyword-based document ranking |
| **`streamlit`** | Builds the interactive web app (chat UI, buttons, sidebar, expandable sections) |
| **`python-dotenv`** | Reads the `GROQ_API_KEY` from your `.env` file so you don't hardcode secrets |
| **`pypdf`** | (Installed for future use) Can read PDF files if you want to add PDF policy documents later |

---

## Important Settings & Why They Were Chosen

| Setting | Value | Why This Value |
| :--- | :--- | :--- |
| `chunk_size` | 500 characters | Each chunk covers 1-2 policy rules — small enough to be focused, big enough to have context |
| `chunk_overlap` | 100 characters | Prevents sentences from being cut off at chunk boundaries |
| `k` (top results) | 3 chunks | Enough context for good answers, but not so much that irrelevant text dilutes the prompt |
| `temperature` | 0 | Makes the AI give the same factual answer every time (no randomness/creativity) |
| Embedding model | `all-MiniLM-L6-v2` | Small (80 MB), fast (runs on CPU), 384 dimensions — good balance of quality and speed |
| LLM | `openai/gpt-oss-20b` via Groq | Free, fast inference; available on the Groq free tier |
| RRF weights | 50% BM25, 50% ChromaDB | Equal importance to keywords and meaning |
| `normalize_embeddings` | True | Makes cosine similarity calculations faster and more consistent |

---

## Challenges We Faced & How We Solved Them

### Challenge 1: Gemini API Quota Exhausted
- **Problem:** We originally used Google's Gemini as the LLM. It hit the free tier limit (20 requests/day) and started returning `429 RESOURCE_EXHAUSTED` errors.
- **Solution:** Switched to **Groq** (`langchain-groq`), which provides faster responses with higher free-tier limits.

### Challenge 2: Model Not Found on Groq
- **Problem:** The first Groq model we tried (`llama-3.1-8b-instant`) returned `404 model_not_found` — not every model is available on every API key.
- **Solution:** Listed all available models using the Groq API and picked `openai/gpt-oss-20b`.

### Challenge 3: Switching from FAISS to ChromaDB
- **Problem:** We originally used FAISS as the vector database. When switching to ChromaDB, re-running the build script would **duplicate chunks** (adding 18 new chunks on top of the existing 18).
- **Solution:** Added `shutil.rmtree()` to delete the old ChromaDB folder before rebuilding, so it always has exactly 18 chunks.

### Challenge 4: Streamlit Secrets Crash
- **Problem:** The app tried to read `st.secrets` even when no `.streamlit/secrets.toml` file existed locally, crashing with `StreamlitSecretNotFoundError`.
- **Solution:** Wrapped the `st.secrets` access in a `try/except` block so it gracefully falls back to `.env`.

---

## How to Run This Project

### Prerequisites
- Python 3.11
- A free Groq API key (get one from [console.groq.com](https://console.groq.com))

### Step-by-Step Setup

```powershell
# 1. Create and activate virtual environment
python -m venv .venv
.\.venv\Scripts\Activate.ps1

# 2. Install all required packages
pip install -r requirements.txt

# 3. Create a .env file in the project root with your API key
# File contents:
#   GROQ_API_KEY=your_groq_api_key_here
#   GROQ_MODEL=openai/gpt-oss-20b

# 4. Verify the dataset (should say "All six documents are available")
python data\validate_dataset.py

# 5. Build the ChromaDB vector database
python -m basic_rag.vector_store

# 6. Test Basic RAG from the command line
python -m basic_rag.rag_chain

# 7. Test Hybrid RAG from the command line
python -m hybrid_rag.hybrid_rag_chain

# 8. Run the 10-question evaluation
python -m evaluation.evaluate_rag

# 9. Launch the Streamlit web app
streamlit run app.py
```

The app will open at `http://localhost:8501`. Try typing a question or clicking a sample question in the sidebar!

---

## Project Folder Structure

```
HR-Policy-Assistant/
│
├── data/                          ← The 6 HR policy text files
│   ├── Attendance_Policy.txt
│   ├── Code_of_Conduct.txt
│   ├── Employee_Benefits.txt
│   ├── Employee_Handbook.txt
│   ├── Leave_Policy.txt
│   ├── Work_From_Home_Policy.txt
│   ├── create_hr_documents.py     ← Script that generated the .txt files
│   └── validate_dataset.py        ← Script to verify all 6 files are intact
│
├── basic_rag/                     ← Version 1: Basic RAG (semantic search only)
│   ├── document_loader.py         ← Reads .txt files from data/
│   ├── text_splitter.py           ← Splits documents → 18 chunks
│   ├── embedding_model.py         ← Loads MiniLM embedding model (text → 384 numbers)
│   ├── vector_store.py            ← Builds/loads ChromaDB + similarity search
│   ├── rag_chain.py               ← Full pipeline: retrieve → prompt → Groq → answer
│   └── chroma_db/                 ← ChromaDB database files (auto-generated, gitignored)
│
├── hybrid_rag/                    ← Version 2: Hybrid RAG (keyword + semantic search)
│   ├── bm25_retriever.py          ← BM25 keyword search over the 18 chunks
│   ├── hybrid_retriever.py        ← Combines BM25 + ChromaDB using RRF (50/50)
│   └── hybrid_rag_chain.py        ← Full pipeline using hybrid retriever
│
├── evaluation/                    ← Testing & comparison
│   ├── evaluate_rag.py            ← Runs 10 questions on both systems, measures everything
│   ├── evaluation_results.json    ← Raw results data
│   └── evaluation_report.md       ← Formatted comparison table
│
├── assets/                        ← Project showcase banner
│   └── TechNova HR Policy Assistant Infographic.png
│
├── app.py                         ← Streamlit web app (chat UI + mode toggle + samples)
├── requirements.txt               ← All Python packages with version numbers
├── .env                           ← Your Groq API key (secret, not committed to Git)
├── .gitignore                     ← Files Git should ignore
└── README.md                      ← This file
```

---

## Future Improvements

- **PDF Upload:** Let HR staff upload new `.pdf` policy documents directly in the web app
- **Section-Based Chunking:** Split documents by numbered section headers instead of fixed character count
- **Metadata Filtering:** Let users search within a specific policy category (e.g., "only search Leave policies")
- **Cross-Encoder Reranking:** Add a second-stage reranker to improve precision on larger datasets
