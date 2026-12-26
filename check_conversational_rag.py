
from time import perf_counter

from src.chat_memory import ChatMemory

from src.video_index import (
    get_or_create_video_index
)

from src.vector_store import get_retriever

from src.conversational_rag import (
    create_conversational_rag_chain,
    ask_question
)

from src.citations import (
    get_cited_sources,
    get_invalid_citations,
    format_timestamp
)


# ==========================================
# 1. Display cited sources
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
            "\nInvalid citations:",
            invalid_citations
        )

    if not sources:

        print("\nNo valid sources cited.")

        return

    print("\nCITED SOURCES")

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
# 2. Main testing program
# ==========================================

def main():

    print("=" * 60)

    print("LearnMind AI - Conversational RAG Test")

    print("=" * 60)

    url = "https://youtu.be/kqtD5dpn9C8"

    # Load cached video index
    vector_store, cache_hit = (
        get_or_create_video_index(url)
    )

    print("\nCache used:", cache_hit)

    # Create retriever
    retriever = get_retriever(
        vector_store,
        k=4
    )

    # Create conversational memory
    memory = ChatMemory(max_turns=5)

    # Initialize RAG chain
    rag_chain = (
        create_conversational_rag_chain(
            retriever
        )
    )

    print("\nConversational chatbot ready!")

    print("Type 'exit' to stop.")

    # ==================================
    # 3. Conversation loop
    # ==================================

    while True:

        try:

            question = input(
                "\nYou: "
            ).strip()

            if question.lower() in (
                "exit",
                "quit"
            ):

                break

            if not question:

                print(
                    "Please enter a valid question."
                )

                continue

            start_time = perf_counter()

            # Execute conversational RAG
            result = ask_question(

                question=question,

                memory=memory,

                rag_chain=rag_chain
            )

            elapsed_time = (
                perf_counter() - start_time
            )

            print("\nOriginal question:")

            print(result["question"])

            print("\nRetrieval query:")

            print(result["retrieval_query"])

            print(
                "\nNormalization failed:",
                result["normalization_failed"]
            )

            print(
                "\nRetrieved chunk IDs:",
                [
                    doc.metadata.get("chunk_id")
                    for doc in result["documents"]
                ]
            )

            print("\nLearnMind AI:")

            print(result["answer"])

            display_sources(

                result["answer"],

                result["documents"]
            )

            print(
                "\nConversation turns:",
                result["history_turns"]
            )

            print(
                f"Response time: "
                f"{elapsed_time:.2f} seconds"
            )

        except KeyboardInterrupt:

            print("\nChatbot stopped.")

            break

        except EOFError:

            print("\nInput stream closed.")

            break

        except Exception as error:

            print(
                "\nUnable to process question:",
                error
            )

    print("\n" + "=" * 60)

    print("FINAL CONVERSATION HISTORY")

    print("=" * 60)

    for index, message in enumerate(
        memory.get_history(),
        start=1
    ):

        print(
            f"\n{index}. "
            f"{message.type.upper()}: "
            f"{message.content}"
        )

    print(
        "\nTotal conversation turns:",
        memory.get_turn_count()
    )

    print("\nTesting completed.")


if __name__ == "__main__":

    main()
