
from time import perf_counter

from src.chat_memory import ChatMemory

from src.query_rewriter import (
    rewrite_question
)


def run_test(
    test_name: str,
    question: str,
    memory: ChatMemory
):

    print("\n" + "=" * 60)

    print(test_name)

    print("=" * 60)

    # Get recent conversation messages
    history = memory.get_recent_history()

    print("\nChat history:")

    if not history:

        print("No previous conversation.")

    else:

        for message in history:

            print(
                f"{message.type.upper()}: "
                f"{message.content}"
            )

    print("\nOriginal question:")

    print(question)

    # Start performance measurement
    start_time = perf_counter()

    # Rewrite question
    rewritten_question = rewrite_question(
        question=question,
        chat_history=history
    )

    elapsed_time = (
        perf_counter() - start_time
    )

    print("\nRewritten question:")

    print(rewritten_question)

    print(
        "\nQuestion changed:",
        question != rewritten_question
    )

    print(
        f"Rewriting time: "
        f"{elapsed_time:.2f} seconds"
    )


def main():

    print("=" * 60)

    print("LearnMind AI - Query Rewriter Test")

    print("=" * 60)

    # Create independent memory object
    memory = ChatMemory(max_turns=5)

    # ==================================
    # Test 1: Empty conversation history
    # ==================================

    run_test(
        test_name="TEST 1 - Empty History",
        question="What is Python?",
        memory=memory
    )

    # Store sample conversation
    memory.add_turn(
        question="What is Python?",
        answer=(
            "Python is a general-purpose "
            "programming language."
        )
    )

    # ==================================
    # Test 2: Follow-up question
    # ==================================

    run_test(
        test_name="TEST 2 - Follow-up Question",
        question="What are its uses?",
        memory=memory
    )

    # Store another conversation turn
    memory.add_turn(
        question="What are the uses of Python?",
        answer=(
            "Python is used for artificial "
            "intelligence, machine learning, "
            "web development and automation."
        )
    )

    # ==================================
    # Test 3: Context-dependent question
    # ==================================

    run_test(
        test_name="TEST 3 - Context Resolution",
        question=(
            "Which web framework does "
            "this language use?"
        ),
        memory=memory
    )

    # ==================================
    # Test 4: Independent question
    # ==================================

    run_test(
        test_name="TEST 4 - Independent Question",
        question="What is machine learning?",
        memory=memory
    )

    # ==================================
    # Test 5: Hinglish follow-up
    # ==================================

    run_test(
        test_name="TEST 5 - Hinglish Question",
        question="Iske kya kya uses hain?",
        memory=memory
    )

    # ==================================
    # Test 6: Empty question validation
    # ==================================

    print("\n" + "=" * 60)

    print("TEST 6 - Empty Question")

    print("=" * 60)

    try:

        rewrite_question(
            question="   ",
            chat_history=memory.get_recent_history()
        )

    except ValueError as error:

        print("Validation successful:", error)

    print("\nQuery rewriter testing completed.")


if __name__ == "__main__":
    main()
