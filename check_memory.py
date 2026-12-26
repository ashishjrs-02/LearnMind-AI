
from src.chat_memory import ChatMemory


def display_history(messages):

    for index, message in enumerate(
        messages,
        start=1
    ):

        print(
            f"{index}. "
            f"{message.type.upper()}: "
            f"{message.content}"
        )


def main():

    print("=" * 60)
    print("LearnMind AI - Chat Memory Test")
    print("=" * 60)

    # Create a memory window of 2 turns
    memory = ChatMemory(max_turns=2)

    print("\nInitially empty:", memory.is_empty())

    # Conversation turn 1
    memory.add_turn(
        question="What is Python?",
        answer="Python is a programming language."
    )

    # Conversation turn 2
    memory.add_turn(
        question="What are its uses?",
        answer="Python is used for AI and web development."
    )

    # Conversation turn 3
    memory.add_turn(
        question="Which framework is used?",
        answer="Django is a Python web framework."
    )

    # Display complete conversation
    print("\n" + "-" * 60)
    print("COMPLETE CHAT HISTORY")
    print("-" * 60)

    display_history(
        memory.get_history()
    )

    # Display recent conversation
    print("\n" + "-" * 60)
    print("RECENT CHAT HISTORY")
    print("-" * 60)

    display_history(
        memory.get_recent_history()
    )

    # Display memory statistics
    print("\n" + "-" * 60)
    print("MEMORY STATISTICS")
    print("-" * 60)

    print(
        "Total turns:",
        memory.get_turn_count()
    )

    print(
        "Total messages:",
        len(memory.get_history())
    )

    print(
        "Recent messages:",
        len(memory.get_recent_history())
    )

    print(
        "Memory empty:",
        memory.is_empty()
    )

    # Verify independent sessions
    second_memory = ChatMemory()

    print(
        "\nSecond session empty:",
        second_memory.is_empty()
    )

    # Clear first conversation
    print("\nClearing chat history...")

    memory.clear()

    print(
        "Total turns after clear:",
        memory.get_turn_count()
    )

    print(
        "Memory empty after clear:",
        memory.is_empty()
    )


if __name__ == "__main__":
    main()
