
from unittest.mock import Mock

import pytest

from langchain_core.documents import Document

from src.chat_memory import ChatMemory

import src.conversational_rag as conversational_rag


# ==========================================
# Reusable mock RAG chain
# ==========================================

@pytest.fixture
def mock_rag_chain():

    chain = Mock()

    chain.invoke.return_value = {

        "question": "What are its uses?",

        "retrieval_query":
            "What are the uses of Python?",

        "documents": [

            Document(
                page_content=(
                    "Python is used for machine learning."
                ),
                metadata={"chunk_id": 2}
            )
        ],

        "answer":
            "Python is used for machine learning [1]."
    }

    return chain


# Test 1: Successful question processing
def test_successful_question(
    monkeypatch,
    mock_rag_chain
):

    memory = ChatMemory()

    mock_rewriter = Mock(
        return_value="What are the uses of Python?"
    )

    monkeypatch.setattr(
        conversational_rag,
        "rewrite_question",
        mock_rewriter
    )

    result = conversational_rag.ask_question(

        question="What are its uses?",

        memory=memory,

        rag_chain=mock_rag_chain
    )

    assert result["normalization_failed"] is False
    assert result["history_turns"] == 1

    assert memory.get_turn_count() == 1

    mock_rag_chain.invoke.assert_called_once_with({

        "question": "What are its uses?",

        "retrieval_query":
            "What are the uses of Python?"
    })


# Test 2: Previous history is passed to rewriter
def test_history_passed_to_rewriter(
    monkeypatch,
    mock_rag_chain
):

    memory = ChatMemory()

    memory.add_turn(
        "What is Python?",
        "Python is a programming language."
    )

    previous_history = memory.get_recent_history()

    mock_rewriter = Mock(
        return_value="What are the uses of Python?"
    )

    monkeypatch.setattr(
        conversational_rag,
        "rewrite_question",
        mock_rewriter
    )

    conversational_rag.ask_question(
        "What are its uses?",
        memory,
        mock_rag_chain
    )

    mock_rewriter.assert_called_once_with(

        question="What are its uses?",

        chat_history=previous_history
    )

    assert memory.get_turn_count() == 2


# Test 3: Normalization failure fallback
def test_normalization_fallback(
    monkeypatch,
    mock_rag_chain
):

    memory = ChatMemory()

    mock_rewriter = Mock(
        side_effect=RuntimeError("API unavailable")
    )

    monkeypatch.setattr(
        conversational_rag,
        "rewrite_question",
        mock_rewriter
    )

    mock_rag_chain.invoke.return_value[
        "retrieval_query"
    ] = "What are its uses?"

    result = conversational_rag.ask_question(
        "What are its uses?",
        memory,
        mock_rag_chain
    )

    assert result["normalization_failed"] is True

    mock_rag_chain.invoke.assert_called_once_with({

        "question": "What are its uses?",

        "retrieval_query": "What are its uses?"
    })

    assert memory.get_turn_count() == 1


# Test 4: Empty question validation
def test_empty_question(
    monkeypatch,
    mock_rag_chain
):

    memory = ChatMemory()

    mock_rewriter = Mock()

    monkeypatch.setattr(
        conversational_rag,
        "rewrite_question",
        mock_rewriter
    )

    with pytest.raises(ValueError):

        conversational_rag.ask_question(
            "   ",
            memory,
            mock_rag_chain
        )

    mock_rewriter.assert_not_called()

    mock_rag_chain.invoke.assert_not_called()

    assert memory.is_empty() is True


# Test 5: Answer generation failure
def test_generation_failure(
    monkeypatch,
    mock_rag_chain
):

    memory = ChatMemory()

    monkeypatch.setattr(

        conversational_rag,

        "rewrite_question",

        Mock(return_value="What is Python?")
    )

    mock_rag_chain.invoke.side_effect = (
        RuntimeError("Generation failed")
    )

    with pytest.raises(RuntimeError):

        conversational_rag.ask_question(
            "What is Python?",
            memory,
            mock_rag_chain
        )

    # Failed response should not enter memory
    assert memory.is_empty() is True


# Test 6: Empty model answer
def test_empty_answer(
    monkeypatch,
    mock_rag_chain
):

    memory = ChatMemory()

    monkeypatch.setattr(

        conversational_rag,

        "rewrite_question",

        Mock(return_value="What is Python?")
    )

    mock_rag_chain.invoke.return_value = {
        "answer": "   "
    }

    with pytest.raises(
        ValueError,
        match="empty answer"
    ):

        conversational_rag.ask_question(
            "What is Python?",
            memory,
            mock_rag_chain
        )

    assert memory.is_empty() is True


# Test 7: Original question preserved in memory
def test_original_question_preserved(
    monkeypatch,
    mock_rag_chain
):

    memory = ChatMemory()

    monkeypatch.setattr(

        conversational_rag,

        "rewrite_question",

        Mock(
            return_value="What are the uses of Python?"
        )
    )

    conversational_rag.ask_question(

        "Python ke kya uses hain?",

        memory,

        mock_rag_chain
    )

    history = memory.get_history()

    assert history[0].content == (
        "Python ke kya uses hain?"
    )
