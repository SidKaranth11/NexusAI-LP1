import argparse
import os
from dotenv import load_dotenv

from ingestion import load_documents
from chunking import split_documents
from embeddings import load_embedding_model, generate_embeddings
from vector_store import create_vector_store, save_vector_store, load_vector_store
from retrieval import retrieve_chunks
from generation import create_gemini_client, generate_answer
from citations import validate_citations


DATASET_FOLDER = "dataset"
VECTOR_FOLDER = "vector_db"


def build_index():
    """Run the offline indexing pipeline: documents -> chunks -> vectors -> FAISS."""
    print("\n[1/4] Loading TXT documents...")
    documents = load_documents(DATASET_FOLDER)
    print(f"Loaded {len(documents)} documents.")

    print("\n[2/4] Splitting documents into chunks...")
    chunks = split_documents(
        documents,
        chunk_size=700,
        chunk_overlap=120
    )
    print(f"Created {len(chunks)} chunks.")

    print("\n[3/4] Loading embedding model and generating embeddings...")
    embedding_model = load_embedding_model()
    embeddings = generate_embeddings(chunks, embedding_model)
    print(f"Generated {len(embeddings)} embeddings.")
    print(f"Embedding dimensions: {embeddings.shape[1]}")

    print("\n[4/4] Building and saving FAISS index...")
    index = create_vector_store(embeddings)
    save_vector_store(index, chunks, VECTOR_FOLDER)

    print("\nIndex built successfully.")
    print(f"Saved index and chunks in: {VECTOR_FOLDER}/")


def ask_question(question: str, top_k: int = 4, min_score: float = 0.30):
    """Run query embedding -> retrieval -> evidence check -> Gemini generation."""
    load_dotenv()

    index, chunks = load_vector_store(VECTOR_FOLDER)
    embedding_model = load_embedding_model()

    results = retrieve_chunks(
        question,
        embedding_model,
        index,
        chunks,
        top_k=top_k
    )

    if not results:
        print("\nInsufficient evidence: no passages were retrieved.")
        return

    print("\nRetrieved passages:")
    for i, result in enumerate(results, start=1):
        print(
            f"\n{i}. {result['source']} | chunk {result['chunk_id']} "
            f"| similarity {result['score']:.3f}"
        )
        print(result["text"][:500])

    # This is a starting threshold, not a universal relevance boundary.
    # Tune it against labeled questions from your own dataset.
    if results[0]["score"] < min_score:
        print(
            "\nInsufficient evidence: the best retrieval score was "
            f"{results[0]['score']:.3f}, below threshold {min_score:.3f}."
        )
        return

    client = create_gemini_client()
    answer = generate_answer(question, results, client=client)

    print("\nAnswer:\n")
    print(answer)

    cited_sources = validate_citations(answer, results)
    print("\nCited sources:")
    if cited_sources:
        for source in cited_sources:
            print(
                f"- {source['source']} | chunk {source['chunk_id']} "
                f"| label [{source['source_id']}]"
            )
    else:
        print("- The answer did not include a valid retrieved source label.")


def main():
    parser = argparse.ArgumentParser(
        description="TXT-based evidence-grounded RAG research assistant"
    )
    parser.add_argument(
        "--build",
        action="store_true",
        help="Read TXT files, create chunks and build the FAISS index."
    )
    parser.add_argument(
        "--question",
        type=str,
        help="Ask a question from the indexed documents."
    )
    parser.add_argument(
        "--top-k",
        type=int,
        default=4,
        help="Number of passages to retrieve (default: 4)."
    )
    parser.add_argument(
        "--min-score",
        type=float,
        default=0.30,
        help="Initial cosine-similarity threshold (default: 0.30)."
    )

    args = parser.parse_args()

    if args.build:
        build_index()
    elif args.question:
        ask_question(args.question, args.top_k, args.min_score)
    else:
        parser.print_help()


if __name__ == "__main__":
    main()
