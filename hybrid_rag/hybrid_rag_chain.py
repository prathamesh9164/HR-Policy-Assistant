import os
from pathlib import Path

from dotenv import load_dotenv
from langchain_core.output_parsers import StrOutputParser
from langchain_core.prompts import ChatPromptTemplate
from langchain_groq import ChatGroq

from hybrid_rag.hybrid_retriever import get_hybrid_retriever


# Load environment variables from .env
load_dotenv()

GROQ_API_KEY = os.getenv("GROQ_API_KEY")
GROQ_MODEL = os.getenv("GROQ_MODEL", "openai/gpt-oss-20b")

if not GROQ_API_KEY:
    raise ValueError("GROQ_API_KEY not found in .env file")


# Initialize Groq LLM
llm = ChatGroq(
    model=GROQ_MODEL,
    temperature=0,
)


# Define the RAG prompt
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
        """,
    ),
    (
        "human",
        """
        HR Policy Context:
        {context}

        Employee Question:
        {question}

        Provide the answer based on the HR policy context.
        """,
    ),
])


# Build the LCEL chain
rag_chain = prompt | llm | StrOutputParser()


def answer_hr_question(question, retriever=None, top_k=3, decompose=False):
    """Retrieve context with Hybrid Search and generate an answer using Groq."""

    if retriever is None:
        retriever = get_hybrid_retriever(k=top_k, decompose=decompose)

    print("\nRetrieving relevant HR policies (Hybrid Search)...")
    retrieved_docs = retriever.invoke(question)[:top_k]

    # Combine the retrieved chunks into one context string
    context = "\n\n".join(
        f"Source: {Path(doc.metadata.get('source', 'Unknown')).name}\n"
        f"Content: {doc.page_content}"
        for doc in retrieved_docs
    )

    print("Generating answer using Groq...")
    response = rag_chain.invoke({
        "context": context,
        "question": question,
    })

    print("\n" + "=" * 60)
    print("HYBRID RAG - HR POLICY ASSISTANT RESPONSE")
    print("=" * 60)
    print("\nQuestion:", question)
    print("\nAnswer:", response)
    print("\nRetrieved Sources:")

    for i, doc in enumerate(retrieved_docs, start=1):
        print(f"{i}. {Path(doc.metadata.get('source', 'Unknown')).name}")

    print("=" * 60)

    return response, retrieved_docs


if __name__ == "__main__":
    sample_question = "How many casual leave days can an employee take annually?"
    answer_hr_question(sample_question)
