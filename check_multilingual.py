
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

    history = memory.get_recent_history()

    print("\nHistory messages:", len(history))

    print("\nOriginal question:")
    print(question)

    start_time = perf_counter()

    retrieval_query = rewrite_question(
        question=question,
        chat_history=history
    )

    elapsed_time = (
        perf_counter() - start_time
    )

    print("\nNormalized retrieval query:")
    print(retrieval_query)

    print(
        "\nQuestion changed:",
        question != retrieval_query
    )

    print(
        f"Normalization time: "
        f"{elapsed_time:.2f} seconds"
    )

    return retrieval_query


def main():

    print("=" * 60)

    print("LearnMind AI - Multilingual Query Test")

    print("=" * 60)

    # Empty conversation history
    memory = ChatMemory(max_turns=5)

    # ==================================
    # Test 1: English
    # ==================================

    run_test(
        test_name="TEST 1 - English Question",
        question="What are the uses of Python?",
        memory=memory
    )

    # ==================================
    # Test 2: Hindi
    # ==================================

    run_test(
        test_name="TEST 2 - Hindi Question",
        question="पायथन के क्या उपयोग हैं?",
        memory=memory
    )

    # ==================================
    # Test 3: Hinglish
    # ==================================

    run_test(
        test_name="TEST 3 - Hinglish Question",
        question="Python ke kya kya uses hain?",
        memory=memory
    )

    # ==================================
    # Test 4: Answer language instruction
    # ==================================

    run_test(
        test_name="TEST 4 - Language Instruction",
        question=(
            "What are the uses of Python? "
            "Explain in Hindi."
        ),
        memory=memory
    )

    # Add previous conversation
    memory.add_turn(
        question="What is Python?",
        answer=(
            "Python is a general-purpose "
            "programming language."
        )
    )

    # ==================================
    # Test 5: English follow-up
    # ==================================

    run_test(
        test_name="TEST 5 - English Follow-up",
        question="What are its uses?",
        memory=memory
    )

    # ==================================
    # Test 6: Hinglish follow-up
    # ==================================

    run_test(
        test_name="TEST 6 - Hinglish Follow-up",
        question="Iske kya kya uses hain?",
        memory=memory
    )

    # ==================================
    # Test 7: Technical terms
    # ==================================

    run_test(
        test_name="TEST 7 - Technical Question",
        question=(
            "Python mein for loop "
            "kaise kaam karta hai?"
        ),
        memory=memory
    )

    print("\n" + "=" * 60)

    print("Multilingual testing completed.")

    print("=" * 60)


if __name__ == "__main__":
    main()
