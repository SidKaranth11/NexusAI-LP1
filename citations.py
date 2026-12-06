from typing import List, Dict
import re


def build_context(retrieved_chunks):

    context_parts = []

    for i, chunk in enumerate(retrieved_chunks, start=1):

        label = f"[S{i}]"

        document_id = chunk.get("document_id", "Unknown")
        title = chunk.get("title", "Untitled")

        passage = f"""
{label}
Document ID: {document_id}
Title: {title}

{chunk['text']}
"""

        context_parts.append(passage)

    return "\n\n".join(context_parts)


def extract_citation_ids(answer: str) -> List[str]:
    """Find citation labels such as [S1] in a generated answer."""
    found = re.findall(r"\[(S\d+)\]", answer)
    return list(dict.fromkeys(found))


def validate_citations(answer: str, retrieved_chunks: List[Dict]) -> List[Dict]:
    """
    Return only retrieved sources whose labels were actually cited.
    This prevents the UI from displaying invented source names.
    """
    cited_ids = set(extract_citation_ids(answer))
    return [
        chunk for chunk in retrieved_chunks
        if chunk.get("source_id") in cited_ids
    ]
