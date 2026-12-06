from pathlib import Path
from typing import List, Dict, Tuple
import json
import faiss
import numpy as np


def create_vector_store(embeddings: np.ndarray):
    """
    Build an exact FAISS inner-product index.
    Since embeddings are normalized, inner product equals cosine similarity.
    """
    embeddings = np.asarray(embeddings, dtype="float32")

    if embeddings.ndim != 2 or embeddings.shape[0] == 0:
        raise ValueError("Embeddings must be a non-empty 2D array.")

    dimension = embeddings.shape[1]
    index = faiss.IndexFlatIP(dimension)
    index.add(embeddings)
    return index


def save_vector_store(index, chunks: List[Dict], folder_path: str):
    """Save the FAISS index and matching chunk metadata/text."""
    folder = Path(folder_path)
    folder.mkdir(parents=True, exist_ok=True)

    faiss.write_index(index, str(folder / "index.faiss"))

    with (folder / "chunks.json").open("w", encoding="utf-8") as file:
        json.dump(chunks, file, ensure_ascii=False, indent=2)


def load_vector_store(folder_path: str) -> Tuple:
    """Load the FAISS index and its matching chunks."""
    folder = Path(folder_path)
    index_path = folder / "index.faiss"
    chunks_path = folder / "chunks.json"

    if not index_path.exists() or not chunks_path.exists():
        raise FileNotFoundError(
            "Vector index not found. Run 'python main.py --build' first."
        )

    index = faiss.read_index(str(index_path))

    with chunks_path.open("r", encoding="utf-8") as file:
        chunks = json.load(file)

    if index.ntotal != len(chunks):
        raise ValueError(
            "The FAISS index and chunks.json do not match. Rebuild the index."
        )

    return index, chunks
