
import os
from google import genai
from google.genai import types
from citations import build_context


DEFAULT_GEMINI_MODEL = "gemini-3.5-flash-lite"


def create_gemini_client():
    """Create a Gemini client using GEMINI_API_KEY from the environment."""

    api_key = os.getenv("GEMINI_API_KEY")

    if not api_key:
        raise RuntimeError(
            "GEMINI_API_KEY is missing. Add it to your .env file."
        )

    return genai.Client(api_key=api_key)


def generate_answer(
    question: str,
    retrieved_chunks: list,
    client=None,
    model_name: str = DEFAULT_GEMINI_MODEL
) -> str:

    """
    Generate an answer grounded in retrieved passages.
    The model is instructed to cite only the supplied [S#] labels.
    """

    if not retrieved_chunks:
        return (
            "I could not find sufficient relevant evidence in the "
            "available documents to answer this question."
        )

    if client is None:
        client = create_gemini_client()

    context = build_context(retrieved_chunks)

    prompt = f"""
You are an evidence-based research assistant.

Answer the user's question using ONLY the
information provided in the retrieved context.

Follow these rules:

1. Give a clear, direct answer.
2. Combine information from different passages
   when they discuss the same topic.
3. Do not repeat the same fact in different words.
4. If sources provide slightly different figures,
   preserve those differences instead of silently
   changing or ignoring them.
5. Include citations such as [S1] and [S2]
   for the information used.
6. Do not introduce information from outside
   the retrieved context.
7. If the context does not contain sufficient
   information, say so clearly.
8. If multiple passages support an answer,
   cite all relevant passages.
9. Do not invent citations or source labels.
10. Keep the answer concise and avoid repetition.

Retrieved Context:
{context}

Question:
{question}

Provide a concise, well-organized answer:
"""

    response = client.models.generate_content(
        model=model_name,
        contents=prompt,
        config=types.GenerateContentConfig(
            temperature=0.2
        )
    )

    answer = getattr(response, "text", None)

    if not answer:
        raise RuntimeError("Gemini returned an empty response.")

    return answer.strip()

