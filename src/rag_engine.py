import os
from google import genai
from google.genai import types

SYSTEM_PROMPT = """You are a strict Document Intelligence Assistant.
Answer the user's question ONLY using the provided context excerpts below.
- Cite the document name and page number inline (e.g., [report.pdf, Page 4]).
- If the answer cannot be found in the provided context, respond with:
  "I could not find information to answer this question in the uploaded documents."
- Do not use outside knowledge or assume facts not explicitly written in the excerpts."""


def generate_grounded_answer(
    question: str,
    retrieved_chunks: list[dict],
    api_key: str | None = None,
    model: str = "gemini-3.8-flash",
) -> str:
    if not retrieved_chunks:
        return "I could not find information to answer this question in the uploaded documents."

    resolved_key = api_key or os.getenv("GEMINI_API_KEY")
    if not resolved_key:
        return "Missing Gemini API key. Please enter your free Google AI Studio key in the sidebar or set GEMINI_API_KEY."

    context_blocks = []
    for idx, chunk in enumerate(retrieved_chunks, start=1):
        context_blocks.append(
            f"--- Excerpt {idx} (Source: {chunk['source']}, Page: {chunk['page']}) ---\n"
            f"{chunk['text']}"
        )

    formatted_context = "\n\n".join(context_blocks)
    user_prompt = f"Context:\n{formatted_context}\n\nQuestion: {question}"

    client = genai.Client(api_key=resolved_key)
    response = client.models.generate_content(
        model=model,
        contents=user_prompt,
        config=types.GenerateContentConfig(
            system_instruction=SYSTEM_PROMPT,
            temperature=0.1,
        ),
    )
    return response.text