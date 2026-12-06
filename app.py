import streamlit as st
from dotenv import load_dotenv

from embeddings import load_embedding_model
from vector_store import load_vector_store
from retrieval import retrieve_chunks
from generation import create_gemini_client, generate_answer
from citations import validate_citations


VECTOR_FOLDER = "vector_db"
DEFAULT_TOP_K = 4
DEFAULT_MIN_SCORE = 0.30


@st.cache_resource
def get_index_and_chunks():
    return load_vector_store(VECTOR_FOLDER)


@st.cache_resource
def get_embedding_model():
    return load_embedding_model()


@st.cache_resource
def get_gemini_client():
    return create_gemini_client()


def main():
    load_dotenv()

    st.set_page_config(
        page_title="Evidence-Based AI Research Assistant",
        page_icon="📚",
        layout="wide"
    )

    st.title("📚 Evidence-Based AI Research Assistant")
    st.write(
        "Ask questions about the TXT documents in the knowledge base. "
        "Answers are generated using retrieved passages."
    )

    with st.sidebar:
        st.header("Retrieval settings")
        top_k = st.slider("Number of passages (Top-K)", 1, 10, DEFAULT_TOP_K)
        min_score = st.slider(
            "Minimum similarity score",
            min_value=0.0,
            max_value=1.0,
            value=DEFAULT_MIN_SCORE,
            step=0.05,
            help="Starting threshold only. Tune it using your own evaluation questions."
        )
        st.caption("Rebuild the index after adding or changing TXT documents.")

    question = st.text_input(
        "Enter your question",
        placeholder="What information do the documents provide about ...?"
    )

    if st.button("Ask", type="primary") and question.strip():
        try:
            with st.spinner("Searching the knowledge base..."):
                index, chunks = get_index_and_chunks()
                embedding_model = get_embedding_model()

                results = retrieve_chunks(
                    question,
                    embedding_model,
                    index,
                    chunks,
                    top_k=top_k
                )

            if not results:
                st.warning("No passages were retrieved.")
                return

            st.subheader("Retrieved evidence")
            for i, item in enumerate(results, start=1):
                with st.expander(
                    f"{i}. {item['source']} | chunk {item['chunk_id']} "
                    f"| similarity {item['score']:.3f}",
                    expanded=(i == 1)
                ):
                    st.write(item["text"])

            if results[0]["score"] < min_score:
                st.warning(
                    "I could not find sufficient relevant evidence in the "
                    "documents to answer this question reliably."
                )
                return

            with st.spinner("Generating an evidence-based answer..."):
                client = get_gemini_client()
                answer = generate_answer(question, results, client=client)

            st.subheader("Answer")
            st.markdown(answer)

            cited_sources = validate_citations(answer, results)
            st.subheader("Validated cited sources")

            if cited_sources:
                for source in cited_sources:
                    st.write(
                        f"- [{source['source_id']}] {source['source']} "
                        f"(chunk {source['chunk_id']})"
                    )
            else:
                st.info(
                    "The answer did not contain a citation label that could "
                    "be matched to the retrieved passages. Inspect the evidence above."
                )

        except FileNotFoundError as error:
            st.error(str(error))
            st.info("First run: python main.py --build")
        except Exception as error:
            st.error(f"Something went wrong: {error}")


if __name__ == "__main__":
    main()
