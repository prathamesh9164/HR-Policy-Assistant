
import os
from pathlib import Path

from dotenv import load_dotenv
from langchain_groq import ChatGroq
from langchain_core.prompts import ChatPromptTemplate
from langchain_core.output_parsers import StrOutputParser

from basic_rag.vector_store import load_vector_store


# Load environment variables
load_dotenv()

GROQ_API_KEY = os.getenv("GROQ_API_KEY")
GROQ_MODEL = os.getenv("GROQ_MODEL", "openai/gpt-oss-20b")

if not GROQ_API_KEY:
    raise ValueError("GROQ_API_KEY not found in .env file")


# Initialize Groq LLM
llm = ChatGroq(
    model=GROQ_MODEL,
    temperature=0
)


# Define RAG prompt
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
        """
    ),
    (
        "human",
        """
        HR Policy Context:
        {context}

        Employee Question:
        {question}

        Provide the answer based on the HR policy context.
        """
    )
])


# Create RAG chain
rag_chain = prompt | llm | StrOutputParser()


def answer_hr_question(question):

    print("\nRetrieving relevant HR policies...")

    vector_store = load_vector_store()

    retrieved_docs = vector_store.similarity_search(
        question,
        k=3
    )

    # Prepare retrieved context
    context = "\n\n".join(
        [
            f"Source: {Path(doc.metadata.get('source', 'Unknown')).name}\n"
            f"Content: {doc.page_content}"
            for doc in retrieved_docs
        ]
    )

    print("Generating answer using Groq...")

    response = rag_chain.invoke({
        "context": context,
        "question": question
    })

    print("\n" + "=" * 60)
    print("HR POLICY ASSISTANT RESPONSE")
    print("=" * 60)

    print("\nQuestion:", question)
    print("\nAnswer:", response)

    print("\nRetrieved Sources:")

    for i, doc in enumerate(retrieved_docs, start=1):
        print(f"{i}. {Path(doc.metadata.get('source', 'Unknown')).name}")

    print("=" * 60)

    return response


if __name__ == "__main__":

    question = "How many casual leave days can an employee take annually?"

    answer_hr_question(question)
