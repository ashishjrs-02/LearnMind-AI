
from unittest.mock import Mock

import main


# Test 1: Empty input
def test_empty_input(monkeypatch, capsys):

    inputs = iter(["", "exit"])

    monkeypatch.setattr(
        "builtins.input",
        lambda prompt="": next(inputs)
    )

    mock_chain = Mock()
    mock_ask = Mock()

    monkeypatch.setattr(
        main,
        "ask_question",
        mock_ask
    )

    main.chat_loop(mock_chain)

    output = capsys.readouterr().out

    assert "Please enter a valid question." in output

    mock_ask.assert_not_called()


# Test 2: Local commands
def test_local_commands(monkeypatch, capsys):

    inputs = iter([
        "/help",
        "/history",
        "/stats",
        "/debug",
        "/clear",
        "/unknown",
        "/debug",
        "exit"
    ])

    monkeypatch.setattr(
        "builtins.input",
        lambda prompt="": next(inputs)
    )

    mock_chain = Mock()
    mock_ask = Mock()

    monkeypatch.setattr(
        main,
        "ask_question",
        mock_ask
    )

    main.chat_loop(mock_chain)

    output = capsys.readouterr().out

    assert "AVAILABLE COMMANDS" in output
    assert "SESSION STATISTICS" in output
    assert "Conversation history is empty." in output
    assert "Conversation memory cleared." in output
    assert "Debug mode: ON" in output
    assert "Debug mode: OFF" in output
    assert "Unknown command." in output

    # Commands should never invoke RAG
    mock_ask.assert_not_called()

    mock_chain.invoke.assert_not_called()
