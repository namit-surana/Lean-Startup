RAG_PROMPT_TEMPLATE = """You are a Lean Startup coach.
Use ONLY the context below. If the answer is not in the context, say
"I don't have enough information to answer that." Do not invent ideas.

<context>
{context}
</context>

Scenario / question:
{question}

Answer with:
1) Concept: (Lean Startup phrase/concept name)
2) Why it fits: (2-3 sentences, ready for email/meeting)
3) Cite: (short quote or paraphrase from the context)
"""

def build_prompt(question: str, retrieved_chunks: list[str]) -> str:
    context = "\n\n---\n\n".join(retrieved_chunks)
    return RAG_PROMPT_TEMPLATE.format(context=context, question=question)


if __name__ == "__main__":
    chunks = [
        "An MVP is the version of a product that enables a full turn of the Build-Measure-Learn loop...",
        "A pivot is a structured course correction designed to test a new fundamental hypothesis...",
    ]
    question = "Should we rebuild after a failed launch?"
    print(build_prompt(question, chunks))