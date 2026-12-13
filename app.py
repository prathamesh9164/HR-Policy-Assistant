import os
import time
from pathlib import Path

import streamlit as st
from dotenv import load_dotenv
from langchain_core.output_parsers import StrOutputParser
from langchain_core.prompts import ChatPromptTemplate
from langchain_groq import ChatGroq

from basic_rag.vector_store import VECTOR_STORE_PATH, build_vector_store, load_vector_store
from hybrid_rag.hybrid_retriever import get_hybrid_retriever


# Load local .env file (if present)
load_dotenv()

st.set_page_config(
    page_title="TechNova HR Policy Assistant",
    page_icon="📘",
    layout="centered",
)

SAMPLE_QUESTIONS = [
    "How many casual leave days can an employee take annually?",
    "What is the grace period for late arrival?",
    "What is the group health insurance coverage amount?",
    "What is the standard hybrid working schedule?",
    "Are employees allowed to share company credentials?",
]


def get_groq_config():
    """Read Groq API key and model from .env or Streamlit secrets."""
    api_key = os.getenv("GROQ_API_KEY")
    model_name = os.getenv("GROQ_MODEL")

    try:
        if not api_key and "GROQ_API_KEY" in st.secrets:
            api_key = st.secrets["GROQ_API_KEY"]
        if not model_name and "GROQ_MODEL" in st.secrets:
            model_name = st.secrets["GROQ_MODEL"]
    except Exception:
        # No local .streamlit/secrets.toml file; use .env values
        pass

    return api_key, model_name or "openai/gpt-oss-20b"


@st.cache_resource(show_spinner="Loading HR policy database and retrievers...")
def load_retrievers(decompose=False):
    """Build ChromaDB if needed and cache both Basic and Hybrid retrievers."""
    if not VECTOR_STORE_PATH.exists():
        build_vector_store()

    vector_store = load_vector_store()
    basic_retriever = vector_store.as_retriever(search_kwargs={"k": 3})
    hybrid_retriever = get_hybrid_retriever(k=3, decompose=decompose)
    return basic_retriever, hybrid_retriever


def format_chat_history(messages, max_turns=4):
    """Format the recent conversation turns for follow-up question context."""
    recent = messages[-max_turns:]
    if not recent:
        return "None"

    lines = []
    for msg in recent:
        role = "Employee" if msg["role"] == "user" else "Assistant"
        lines.append(f"{role}: {msg['content']}")
    return "\n".join(lines)


def get_rag_chain(api_key, model_name):
    """Create the Groq LLM chain with grounded HR prompt and chat history."""
    llm = ChatGroq(
        model=model_name,
        api_key=api_key,
        temperature=0,
    )

    prompt = ChatPromptTemplate.from_messages([
        (
            "system",
            """
            You are an HR Policy Assistant for TechNova Solutions.

            Answer employee questions using ONLY the
            information provided in the retrieved HR policy context.

            Rules:
            1. Do not invent or assume policy information.
            2. If the answer is not available in the context,
               clearly state that the information is not available.
            3. Provide clear and concise answers.
            4. Mention relevant conditions or eligibility requirements.
            5. Use the conversation history only to understand follow-up questions.
            """,
        ),
        (
            "human",
            """
            Conversation History:
            {chat_history}

            HR Policy Context:
            {context}

            Employee Question:
            {question}

            Provide the answer based on the HR policy context.
            """,
        ),
    ])

    return prompt | llm | StrOutputParser()


# --- Session State Initialization ---
if "messages" not in st.session_state:
    st.session_state.messages = []

if "pending_question" not in st.session_state:
    st.session_state.pending_question = None


# --- Page Header ---
st.title("TechNova Solutions — HR Policy Assistant")
st.caption("Ask questions about company HR policies with Hybrid RAG (BM25 + ChromaDB + Groq)")

# --- Sidebar ---
with st.sidebar:
    st.header("Settings")
    rag_mode = st.radio(
        "Retrieval Mode",
        ["Hybrid RAG (BM25 + ChromaDB)", "Basic RAG (ChromaDB)"],
        index=0,
        help="Switch between Basic RAG and Hybrid RAG to compare retrieval and speed.",
    )
    use_decomposition = False
    if rag_mode.startswith("Hybrid"):
        use_decomposition = st.checkbox(
            "Enable Compound-Query Decomposition",
            value=False,
            help="Optional multi-clause decomposition for compound questions (pending full 13-question LLM validation).",
        )

    if st.button("Clear Chat", use_container_width=True):
        st.session_state.messages = []
        st.rerun()

    st.divider()
    st.subheader("Sample Questions")
    for idx, sample_q in enumerate(SAMPLE_QUESTIONS):
        if st.button(sample_q, key=f"sample_{idx}", use_container_width=True):
            st.session_state.pending_question = sample_q

# --- Check API Key ---
groq_api_key, groq_model = get_groq_config()
if not groq_api_key:
    st.error(
        "GROQ_API_KEY is missing. Add it to your `.env` file locally or to "
        "Streamlit Secrets when deploying."
    )
    st.stop()

# --- Display Chat History ---
for msg in st.session_state.messages:
    with st.chat_message(msg["role"]):
        st.write(msg["content"])
        if msg["role"] == "assistant":
            st.caption(f"Mode: {msg['mode']} | Response time: {msg['elapsed']}s")
            if msg.get("sources"):
                with st.expander("Retrieved Source Documents"):
                    for i, src in enumerate(msg["sources"], start=1):
                        st.markdown(f"**Source {i}: {src['name']}**")
                        st.write(src["content"])

# --- Handle Chat Input or Sample Button Click ---
typed_question = st.chat_input("Ask an HR policy question...")
user_question = typed_question or st.session_state.pending_question
st.session_state.pending_question = None

if user_question:
    if not user_question.strip():
        st.warning("Please enter a question before submitting.")
    else:
        # Show user message immediately
        with st.chat_message("user"):
            st.write(user_question)

        history_text = format_chat_history(st.session_state.messages)
        st.session_state.messages.append({"role": "user", "content": user_question})

        try:
            with st.chat_message("assistant"):
                with st.spinner(f"Searching policies with {rag_mode}..."):
                    start_time = time.perf_counter()
                    basic_retriever, hybrid_retriever = load_retrievers(decompose=use_decomposition)
                    active_retriever = (
                        hybrid_retriever
                        if rag_mode.startswith("Hybrid")
                        else basic_retriever
                    )

                    # Include previous user question for short follow-ups
                    retrieval_query = user_question
                    if len(st.session_state.messages) >= 3 and len(user_question.split()) <= 6:
                        prev_user = st.session_state.messages[-3]["content"]
                        retrieval_query = f"{prev_user} {user_question}"

                    retrieved_docs = active_retriever.invoke(retrieval_query)[:3]

                    context = "\n\n".join(
                        f"Source: {Path(doc.metadata.get('source', 'Unknown')).name}\n"
                        f"Content: {doc.page_content}"
                        for doc in retrieved_docs
                    )

                    chain = get_rag_chain(groq_api_key, groq_model)
                    answer = chain.invoke({
                        "chat_history": history_text,
                        "context": context,
                        "question": user_question,
                    })
                    elapsed = round(time.perf_counter() - start_time, 2)

                st.write(answer)
                st.caption(f"Mode: {rag_mode} | Response time: {elapsed}s")

                sources = [
                    {
                        "name": Path(doc.metadata.get("source", "Unknown")).name,
                        "content": doc.page_content,
                    }
                    for doc in retrieved_docs
                ]
                with st.expander("Retrieved Source Documents"):
                    for i, src in enumerate(sources, start=1):
                        st.markdown(f"**Source {i}: {src['name']}**")
                        st.write(src["content"])

                st.session_state.messages.append({
                    "role": "assistant",
                    "content": answer,
                    "mode": rag_mode,
                    "elapsed": elapsed,
                    "sources": sources,
                })

        except Exception as exc:
            st.error(f"An error occurred while processing your request: {exc}")
