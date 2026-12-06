from typing import List, Dict
from embeddings import embed_query


def retrieve_chunks(
    query: str,
    model,
    index,
    chunks: List[Dict],
    top_k: int = 4
) -> List[Dict]:
    """
    Retrieve the top_k most similar chunks.
    Returns text, metadata and cosine similarity score.
    """
    if not query.strip():
        return []
    if top_k <= 0:
        raise ValueError("top_k must be greater than zero.")

    query_vector = embed_query(query, model)
    k = min(top_k, index.ntotal)

    scores, indices = index.search(query_vector, k)

    results = []
    for score, position in zip(scores[0], indices[0]):
        if position < 0:
            continue

        chunk = chunks[int(position)]
        results.append({
            "text": chunk["text"],
            "source": chunk["source"],
            "chunk_id": chunk["chunk_id"],
            "score": float(score)
        })

    return results
