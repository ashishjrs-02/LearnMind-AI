
from time import perf_counter

from src.video_index import (
    get_or_create_video_index
)

from src.vector_store import get_retriever

from src.chat_memory import ChatMemory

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
# 1. Application banner
# ==========================================

def display_banner():

    print("=" * 60)
    print("               LEARNMIND AI")
    print("       Intelligent Learning Assistant")
    print("       Conversational YouTube RAG")
    print("=" * 60)


# ==========================================
# 2. Display available commands
# ==========================================

def display_help():

    print("\n" + "=" * 60)
    print("AVAILABLE COMMANDS")
    print("=" * 60)

    print("/help     - Show available commands")
    print("/history  - Show conversation history")
    print("/clear    - Clear conversation memory")
    print("/stats    - Show session statistics")
    print("/debug    - Toggle debug mode")
    print("exit      - Close the chatbot")
    print("quit      - Close the chatbot")


# ==========================================
# 3. Initialize chatbot
# ==========================================

def initialize_chatbot(url: str):

    start_time = perf_counter()

    print("\nInitializing video index...")

    vector_store, cache_hit = (
        get_or_create_video_index(url)
    )

    print(
        "\nIndex source:",
        "Saved cache" if cache_hit
        else "Newly generated"
    )

    print(
        "Total vectors:",
        vector_store.index.ntotal
    )

    print(
        "Vector dimensions:",
        vector_store.index.d
    )

    # Create FAISS retriever
    retriever = get_retriever(
        vector_store,
        k=4
    )

    # Create conversational RAG chain
    rag_chain = (
        create_conversational_rag_chain(
            retriever
        )
    )

    elapsed_time = (
        perf_counter() - start_time
    )

    print("\nChatbot initialized successfully!")

    print(
        f"Initialization time: "
        f"{elapsed_time:.2f} seconds"
    )

    return rag_chain


# ==========================================
# 4. Display conversation history
# ==========================================

def display_history(memory: ChatMemory):

    history = memory.get_history()

    if not history:

        print("\nConversation history is empty.")

        return

    print("\n" + "=" * 60)
    print("CONVERSATION HISTORY")
    print("=" * 60)

    for index, message in enumerate(
        history,
        start=1
    ):

        role = (
            "You"
            if message.type == "human"
            else "LearnMind AI"
        )

        print(
            f"\n{index}. {role}:"
        )

        print(message.content)


# ==========================================
# 5. Display session statistics
# ==========================================

def display_stats(
    memory: ChatMemory,
    response_times: list[float],
    session_start: float,
    debug_mode: bool
):

    session_duration = (
        perf_counter() - session_start
    )

    total_questions = len(response_times)

    average_time = (

        sum(response_times) / total_questions

        if total_questions > 0

        else 0.0
    )

    print("\n" + "=" * 60)
    print("SESSION STATISTICS")
    print("=" * 60)

    print(
        "Successful responses:",
        total_questions
    )

    print(
        "Current memory turns:",
        memory.get_turn_count()
    )

    print(
        "Total stored messages:",
        len(memory.get_history())
    )

    print(
        "Recent context messages:",
        len(memory.get_recent_history())
    )

    print(
        f"Average response time: "
        f"{average_time:.2f} seconds"
    )

    print(
        f"Session duration: "
        f"{session_duration:.2f} seconds"
    )

    print(
        "Debug mode:",
        "ON" if debug_mode else "OFF"
    )


# ==========================================
# 6. Display source citations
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

    # Warn about invalid citation numbers
    if invalid_citations:

        print(
            "\nWarning: Invalid citations:",
            invalid_citations
        )

    # Handle missing citations
    if not sources:

        print("\nNo valid sources cited.")

        print(
            "Note: This may be an unsupported "
            "question or a citation-generation "
            "failure. Verify the answer before "
            "relying on it."
        )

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
# 7. Display debugging information
# ==========================================

def display_debug(result: dict):

    print("\n" + "-" * 60)
    print("RETRIEVAL DEBUG INFORMATION")
    print("-" * 60)

    print(
        "Original question:",
        result["question"]
    )

    print(
        "Retrieval query:",
        result["retrieval_query"]
    )

    print(
        "Normalization failed:",
        result["normalization_failed"]
    )

    print(
        "Retrieved documents:",
        len(result["documents"])
    )

    print(
        "Retrieved chunk IDs:",
        [
            doc.metadata.get("chunk_id")
            for doc in result["documents"]
        ]
    )

    print(
        "Conversation turns:",
        result["history_turns"]
    )


# ==========================================
# 8. Conversational chatbot loop
# ==========================================

def chat_loop(rag_chain):

    # Create memory once per session
    memory = ChatMemory(max_turns=5)

    # Store successful response times
    response_times = []

    # Track session duration
    session_start = perf_counter()

    # Debug mode is disabled initially
    debug_mode = False

    print("\nYou can now ask questions.")

    print("Type /help to view commands.")

    while True:

        question = input(
            "\nYou: "
        ).strip()

        # ----------------------------------
        # Exit command
        # ----------------------------------

        if question.lower() in (
            "exit",
            "quit"
        ):

            break

        # ----------------------------------
        # Empty input validation
        # ----------------------------------

        if not question:

            print(
                "Please enter a valid question."
            )

            continue

        command = question.lower()

        # ----------------------------------
        # Help command
        # ----------------------------------

        if command == "/help":

            display_help()

            continue

        # ----------------------------------
        # History command
        # ----------------------------------

        if command == "/history":

            display_history(memory)

            continue

        # ----------------------------------
        # Clear memory command
        # ----------------------------------

        if command == "/clear":

            memory.clear()

            print(
                "\nConversation memory cleared."
            )

            print(
                "The video index remains available."
            )

            continue

        # ----------------------------------
        # Statistics command
        # ----------------------------------

        if command == "/stats":

            display_stats(
                memory,
                response_times,
                session_start,
                debug_mode
            )

            continue

        # ----------------------------------
        # Debug command
        # ----------------------------------

        if command == "/debug":

            debug_mode = not debug_mode

            print(
                "\nDebug mode:",
                "ON" if debug_mode else "OFF"
            )

            continue

        # ----------------------------------
        # Unknown command validation
        # ----------------------------------

        if command.startswith("/"):

            print(
                "\nUnknown command."
            )

            print(
                "Type /help to view commands."
            )

            continue

        # ----------------------------------
        # Process normal user question
        # ----------------------------------

        try:

            start_time = perf_counter()

            result = ask_question(

                question=question,

                memory=memory,

                rag_chain=rag_chain
            )

            elapsed_time = (
                perf_counter() - start_time
            )

            response_times.append(
                elapsed_time
            )

            # Display debug information
            if debug_mode:

                display_debug(result)

            # Warn about degraded retrieval
            if result["normalization_failed"]:

                print(
                    "\nWarning: Query normalization "
                    "failed. Using the original question."
                )

            print("\nLearnMind AI:")

            print(result["answer"])

            display_sources(

                result["answer"],

                result["documents"]
            )

            print(
                f"\nResponse time: "
                f"{elapsed_time:.2f} seconds"
            )

        except Exception as error:

            print(
                "\nUnable to generate an answer."
            )

            print(
                "Error type:",
                type(error).__name__
            )

            print("Please try again.")

    # Display final session statistics
    display_stats(
        memory,
        response_times,
        session_start,
        debug_mode
    )


# ==========================================
# 9. Main application
# ==========================================

def main():

    display_banner()

    try:

        url = input(
            "\nEnter YouTube video URL: "
        ).strip()

        if not url:

            print(
                "YouTube URL cannot be empty."
            )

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

        print(
            "\nApplication error:",
            type(error).__name__
        )

    finally:

        print(
            "\nThank you for using LearnMind AI!"
        )


# ==========================================
# 10. Application entry point
# ==========================================

if __name__ == "__main__":

    main()
