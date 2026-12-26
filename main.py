
from time import perf_counter

from src.video_index import get_or_create_video_index

from src.vector_store import get_retriever

from src.rag_chain import create_rag_chain

from src.citations import (
    get_cited_sources,
    get_invalid_citations,
    format_timestamp
)


# ==========================================
# 1. Display application banner
# ==========================================

def display_banner():

    print("=" * 60)
    print("               LEARNMIND AI")
    print("       Intelligent Learning Assistant")
    print("          YouTube RAG Chatbot")
    print("=" * 60)


# ==========================================
# 2. Initialize chatbot with caching
# ==========================================

def initialize_chatbot(url: str):

    start_time = perf_counter()

    print("\nInitializing video index...")

    # Create new index or load existing index
    vector_store, cache_hit = (
        get_or_create_video_index(url)
    )

    # Display cache status
    if cache_hit:
        print("\nIndex source: Saved cache")
    else:
        print("\nIndex source: Newly generated")

    print(
        "Total vectors:",
        vector_store.index.ntotal
    )

    print(
        "Vector dimensions:",
        vector_store.index.d
    )

    # Create retriever
    print("\nInitializing retriever...")

    retriever = get_retriever(
        vector_store,
        k=4
    )

    # Create RAG chain
    print("Initializing RAG chain...")

    rag_chain = create_rag_chain(
        retriever
    )

    elapsed_time = (
        perf_counter() - start_time
    )

    print("\nChatbot initialized successfully!")

    print(
        f"Total initialization time: "
        f"{elapsed_time:.2f} seconds"
    )

    return rag_chain


# ==========================================
# 3. Display cited sources
# ==========================================

def display_sources(answer, documents):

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
            f"Timestamp: "
            f"{start_label} - {end_label}"
        )

        print("Watch:", source["url"])


# ==========================================
# 4. Chat loop
# ==========================================

def chat_loop(rag_chain):

    print("\nYou can now ask questions about the video.")

    print("Type 'exit' or 'quit' to close the chatbot.")

    while True:

        question = input("\nYou: ").strip()

        # Exit condition
        if question.lower() in ("exit", "quit"):
            break

        # Empty question validation
        if not question:

            print("Please enter a valid question.")
            continue

        try:

            start_time = perf_counter()

            # Execute RAG chain
            result = rag_chain.invoke(question)

            answer = result["answer"]

            documents = result["documents"]

            elapsed_time = (
                perf_counter() - start_time
            )

            # Display answer
            print("\nLearnMind AI:")

            print(answer)

            # Display cited sources
            display_sources(
                answer,
                documents
            )

            print(
                f"\nResponse time: "
                f"{elapsed_time:.2f} seconds"
            )

        except Exception as error:

            print("\nUnable to generate an answer.")

            print("Reason:", error)

            print("Please try again.")


# ==========================================
# 5. Main application
# ==========================================

def main():

    display_banner()

    try:

        url = input(
            "\nEnter YouTube video URL: "
        ).strip()

        if not url:

            print("YouTube URL cannot be empty.")
            return

        # Initialize chatbot once
        rag_chain = initialize_chatbot(url)

        # Start question-answer loop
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


# ==========================================
# 6. Entry point
# ==========================================

if __name__ == "__main__":
    main()
