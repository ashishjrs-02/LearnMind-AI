
from langchain_core.messages import (
    BaseMessage,
    HumanMessage,
    AIMessage
)


class ChatMemory:

    """
    Manage conversation history for a single
    LearnMind AI chat session.
    """

    def __init__(self, max_turns: int = 5):

        # Validate memory window size
        if (
            isinstance(max_turns, bool)
            or not isinstance(max_turns, int)
            or max_turns <= 0
        ):
            raise ValueError(
                "max_turns must be a positive integer."
            )

        # Maximum recent turns to use
        self.max_turns = max_turns

        # Store conversation messages
        self._messages: list[BaseMessage] = []


    def add_turn(
        self,
        question: str,
        answer: str
    ) -> None:

        # Validate inputs
        question = question.strip()
        answer = answer.strip()

        if not question:
            raise ValueError(
                "Question cannot be empty."
            )

        if not answer:
            raise ValueError(
                "Answer cannot be empty."
            )

        # Store user question
        self._messages.append(
            HumanMessage(content=question)
        )

        # Store AI response
        self._messages.append(
            AIMessage(content=answer)
        )


    def get_history(self) -> list[BaseMessage]:

        # Return a copy of the message list
        return self._messages.copy()


    def get_recent_history(
        self
    ) -> list[BaseMessage]:

        # Each turn contains two messages
        max_messages = self.max_turns * 2

        # Return the latest messages
        return self._messages[-max_messages:]


    def get_turn_count(self) -> int:

        # Two messages represent one turn
        return len(self._messages) // 2


    def is_empty(self) -> bool:

        return len(self._messages) == 0


    def clear(self) -> None:

        # Remove all stored messages
        self._messages.clear()
