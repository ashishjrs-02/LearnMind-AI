from time import perf_counter

from src.youtube_loader import fetch_transcript
from src.text_splitter import split_documents

from src.vector_store import (
    create_vector_store,
    get_retriever
)

from src.rag_chain import create_rag_chain

from src.citations import (
    get_cited_sources,
    get_invalid_citations,
    format_timestamp
)


def display_banner():
    """
    Display application information.
    """

    print("=" * 60)
    print("               LEARNMIND AI")
    print("       Intelligent Learning Assistant")
    print("          YouTube RAG Chatbot")
    print("=" * 60)


def initialize_chatbot(url: str):
    """
    Prepare the complete RAG pipeline.
    """

    start_time = perf_counter()

    print("\n[1/4] Fetching YouTube transcript...")

    documents = fetch_transcript(url)

    print("Transcript documents:", len(documents))

    print("\n[2/4] Splitting documents...")

    chunks = split_documents(documents)

    print("Total chunks:", len(chunks))

    print("\n[3/4] Creating FAISS vector store...")

    vector_store = create_vector_store(chunks)

    print("Stored vectors:", vector_store.index.ntotal)

    print("\n[4/4] Initializing RAG chain...")

    retriever = get_retriever(
        vector_store,
        k=4
    )

    rag_chain = create_rag_chain(retriever)

    elapsed_time = perf_counter() - start_time

    print("\nChatbot initialized successfully!")

    print(
        f"Initialization time: {elapsed_time:.2f} seconds"
    )

    return rag_chain


def display_sources(answer, documents):
    """
    Display valid sources cited in the answer.
    """

    sources = get_cited_sources(
        answer,
        documents
    )

    invalid_citations = get_invalid_citations(
        answer,
        len(documents)
    )

    if invalid_citations:

        print(
            "\nWarning: Invalid citations detected:",
            invalid_citations
        )

    if not sources:

        print("\nNo valid sources cited.")
        return

    print("\n" + "-" * 60)
    print("CITED SOURCES")
    print("-" * 60)

    for source in sources:

        start = source["start"]
        end = source["end"]

        start_label = (
            format_timestamp(start)
            if start is not None
            else "Unknown"
        )

        end_label = (
            format_timestamp(end)
            if end is not None
            else "Unknown"
        )

        print(
            f"\n[{source['citation_id']}] "
            f"Chunk {source['chunk_id']}"
        )

        print(
            f"Timestamp: {start_label} - {end_label}"
        )

        print("Watch:", source["url"])


def chat_loop(rag_chain):
    """
    Handle continuous user interaction.
    """

    print("\nYou can now ask questions about the video.")
    print("Type 'exit' or 'quit' to close the chatbot.")

    while True:

        question = input("\nYou: ").strip()

        if question.lower() in ("exit", "quit"):

            break

        if not question:

            print("Please enter a valid question.")
            continue

        try:

            start_time = perf_counter()

            result = rag_chain.invoke(question)

            answer = result["answer"]

            documents = result["documents"]

            elapsed_time = perf_counter() - start_time

            print("\nLearnMind AI:")
            print(answer)

            display_sources(answer, documents)

            print(
                f"\nResponse time: {elapsed_time:.2f} seconds"
            )

        except Exception as error:

            print("\nUnable to generate an answer.")
            print("Reason:", error)
            print("Please try again.")


def main():
    """
    Main application entry point.
    """

    display_banner()

    try:

        url = input(
            "\nEnter YouTube video URL: "
        ).strip()

        if not url:

            print("YouTube URL cannot be empty.")
            return

        rag_chain = initialize_chatbot(url)

        chat_loop(rag_chain)

    except KeyboardInterrupt:

        print("\n\nChatbot stopped by user.")

    except EOFError:

        print("\nInput stream closed.")

    except ValueError as error:

        print("\nInvalid input:", error)

    except Exception as error:

        print("\nApplication error:", error)

    finally:

        print("\nThank you for using LearnMind AI!")


if __name__ == "__main__":
    main()