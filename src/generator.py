"""
LLM generation layer. Formats retrieved chunks into a context-aware
prompt and calls OpenAI (or a local Ollama model).
"""

from __future__ import annotations

import os

from dotenv import load_dotenv

from src.retriever import format_context

load_dotenv()

LLM_MODEL = os.getenv("LLM_MODEL", "gpt-4o-mini")
USE_LOCAL_MODEL = os.getenv("USE_LOCAL_MODEL", "false").lower() == "true"
LOCAL_MODEL = os.getenv("LOCAL_MODEL", "codellama")
LOCAL_BASE_URL = os.getenv("LOCAL_BASE_URL", "http://localhost:11434/v1")

SYSTEM_PROMPT = """\
You are an expert code assistant with deep knowledge of software engineering.

Your task: answer the user's question about a codebase using ONLY the code excerpts provided below.

Rules:
1. Base your answer strictly on the provided code — do not hallucinate functions or files that aren't shown.
2. Always cite the source: mention the file path and function/class name when referencing code.
3. If the answer cannot be determined from the provided context, say so clearly.
4. Prefer concise, direct answers. Use code snippets where they aid understanding.
5. If multiple chunks are relevant, synthesize them into a coherent answer.
"""


def _get_client():
    if USE_LOCAL_MODEL:
        from openai import OpenAI
        return OpenAI(api_key="ollama", base_url=LOCAL_BASE_URL), LOCAL_MODEL
    else:
        from openai import OpenAI
        return OpenAI(api_key=os.getenv("OPENAI_API_KEY")), LLM_MODEL


def generate(
    question: str,
    retrieved_chunks: list[dict],
    verbose: bool = False,
) -> dict:
    """
    Generate an answer 

    Args:
        question:         The user's natural language question.
        retrieved_chunks: List of result dicts from retriever.retrieve().
        verbose:          Print prompt token count estimate.

    Returns:
        Dict with keys: answer (str), sources (list of metadata dicts)


    """
    if not retrieved_chunks:
        return {
            "answer": "No relevant code chunks were found. Try rephrasing or re-indexing the codebase.",
            "sources": [],
        }

    context = format_context(retrieved_chunks)

    user_message = f"""Here are the relevant code excerpts from the codebase:

                    {context}

                    ────────────────────────────────────────────────────────────

                    Question: {question}"""

    if verbose:
        estimated_tokens = len(user_message) // 4
        print(f"  Estimated prompt tokens: ~{estimated_tokens}")

    client, model = _get_client()

    response = client.chat.completions.create(
        model=model,
        messages=[
            {"role": "system", "content": SYSTEM_PROMPT},
            {"role": "user", "content": user_message},
        ],
        temperature=0.1,  # low temperature for factual code answers
        max_tokens=1024,
    )

    answer = response.choices[0].message.content.strip()
    sources = [r.get("metadata", {}) for r in retrieved_chunks]

    return {"answer": answer, "sources": sources}
