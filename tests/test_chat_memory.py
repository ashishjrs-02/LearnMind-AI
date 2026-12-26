
import pytest

from langchain_core.messages import (
    HumanMessage,
    AIMessage
)

from src.chat_memory import ChatMemory


# Test 1: Initially memory should be empty
def test_initial_memory():

    memory = ChatMemory()

    assert memory.is_empty() is True
    assert memory.get_turn_count() == 0
    assert memory.get_history() == []
    assert memory.get_recent_history() == []


# Test 2: Add a conversation turn
def test_add_turn():

    memory = ChatMemory()

    memory.add_turn(
        "What is Python?",
        "Python is a programming language."
    )

    history = memory.get_history()

    assert len(history) == 2
    assert memory.get_turn_count() == 1

    assert isinstance(history[0], HumanMessage)
    assert isinstance(history[1], AIMessage)

    assert history[0].content == "What is Python?"

    assert history[1].content == (
        "Python is a programming language."
    )


# Test 3: Multiple conversation turns
def test_multiple_turns():

    memory = ChatMemory()

    memory.add_turn("Question 1", "Answer 1")
    memory.add_turn("Question 2", "Answer 2")
    memory.add_turn("Question 3", "Answer 3")

    assert memory.get_turn_count() == 3
    assert len(memory.get_history()) == 6


# Test 4: Recent history window
def test_recent_history():

    memory = ChatMemory(max_turns=2)

    memory.add_turn("Question 1", "Answer 1")
    memory.add_turn("Question 2", "Answer 2")
    memory.add_turn("Question 3", "Answer 3")

    recent = memory.get_recent_history()

    assert len(recent) == 4

    assert recent[0].content == "Question 2"
    assert recent[1].content == "Answer 2"
    assert recent[2].content == "Question 3"
    assert recent[3].content == "Answer 3"

    # Complete history should remain available
    assert len(memory.get_history()) == 6


# Test 5: Clear memory
def test_clear_memory():

    memory = ChatMemory()

    memory.add_turn("Hello", "Hi")

    memory.clear()

    assert memory.is_empty() is True
    assert memory.get_turn_count() == 0
    assert memory.get_history() == []


# Test 6: Independent sessions
def test_session_isolation():

    memory1 = ChatMemory()
    memory2 = ChatMemory()

    memory1.add_turn("Hello", "Hi")

    assert memory1.get_turn_count() == 1
    assert memory2.get_turn_count() == 0

    assert memory2.is_empty() is True


# Test 7: Protect internal history list
def test_history_copy():

    memory = ChatMemory()

    memory.add_turn("Hello", "Hi")

    history = memory.get_history()

    history.clear()

    # Original memory should remain unchanged
    assert len(memory.get_history()) == 2


# Test 8: Remove unnecessary spaces
def test_whitespace_stripping():

    memory = ChatMemory()

    memory.add_turn(
        "  Hello  ",
        "  Hi  "
    )

    history = memory.get_history()

    assert history[0].content == "Hello"
    assert history[1].content == "Hi"


# Test 9: Invalid memory window sizes
@pytest.mark.parametrize(
    "max_turns",
    [0, -1, 1.5, "5", True, None]
)
def test_invalid_max_turns(max_turns):

    with pytest.raises(ValueError):

        ChatMemory(max_turns=max_turns)


# Test 10: Empty questions and answers
@pytest.mark.parametrize(
    "question, answer",
    [
        ("", "Answer"),
        ("   ", "Answer"),
        ("Question", ""),
        ("Question", "   ")
    ]
)
def test_invalid_turn(question, answer):

    memory = ChatMemory()

    with pytest.raises(ValueError):

        memory.add_turn(question, answer)

    # Invalid input should not modify memory
    assert memory.is_empty() is True
