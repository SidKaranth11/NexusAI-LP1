from typing import Dict, List
from langchain_text_splitters import RecursiveCharacterTextSplitter


def split_documents(
    documents: List[Dict[str, str]],
    chunk_size: int = 700,
    chunk_overlap: int = 120
) -> List[Dict]:
    """
    Split documents into overlapping text chunks.

    chunk_size and chunk_overlap are measured in characters, not tokens.
    Each chunk keeps its original document name and a per-document chunk ID.
    """
    if chunk_size <= 0:
        raise ValueError("chunk_size must be greater than zero.")
    if chunk_overlap < 0 or chunk_overlap >= chunk_size:
        raise ValueError("chunk_overlap must be >= 0 and smaller than chunk_size.")

    splitter = RecursiveCharacterTextSplitter(
        chunk_size=chunk_size,
        chunk_overlap=chunk_overlap,
        separators=["\n\n", "\n", ". ", " ", ""],
        length_function=len
    )

    all_chunks = []

    for document in documents:
        pieces = splitter.split_text(document["text"])

        for chunk_id, piece in enumerate(pieces):
            cleaned_piece = piece.strip()
            if not cleaned_piece:
                continue

            all_chunks.append({
                "text": cleaned_piece,
                "source": document["source"],
                 "document_id": document["document_id"],
                "title": document["title"],
                "chunk_id": chunk_id
            })

    if not all_chunks:
        raise ValueError("Chunking produced no chunks. Check your input documents.")

    return all_chunks
