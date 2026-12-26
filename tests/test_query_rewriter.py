
import pytest

from src.query_rewriter import rewrite_question


# Test invalid questions without making API calls
@pytest.mark.parametrize(
    "question",
    [
        "",
        " ",
        "   ",
        "\n",
        "\t"
    ]
)
def test_empty_question(question):

    with pytest.raises(
        ValueError,
        match="Question cannot be empty"
    ):

        rewrite_question(
            question=question,
            chat_history=[]
        )
