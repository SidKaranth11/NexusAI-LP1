from typing import List, Dict
import numpy as np
from sentence_transformers import SentenceTransformer


DEFAULT_MODEL_NAME = "sentence-transformers/all-MiniLM-L6-v2"


def load_embedding_model(model_name: str = DEFAULT_MODEL_NAME):
    """Load the embedding model. The first run downloads model files."""
    return SentenceTransformer(model_name)


def generate_embeddings(chunks: List[Dict], model) -> np.ndarray:
    """Convert chunk text into normalized float32 embedding vectors."""
    texts = [chunk["text"] for chunk in chunks]

    vectors = model.encode(
        texts,
        convert_to_numpy=True,
        normalize_embeddings=True,
        show_progress_bar=True
    )

    return np.asarray(vectors, dtype="float32")


def embed_query(query: str, model) -> np.ndarray:
    """Embed one user question using the same model as the documents."""
    vector = model.encode(
        [query],
        convert_to_numpy=True,
        normalize_embeddings=True
    )
    return np.asarray(vector, dtype="float32")
