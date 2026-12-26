import pytest

from langchain_core.documents import Document

from src.citations import (
    extract_citation_ids,
    get_cited_sources,
    get_invalid_citations,
    format_timestamp
)


@pytest.mark.parametrize(
    "answer, expected",
    [
        ("Python is useful [2].", [2]),
        ("AI [1] and ML [2].", [1, 2]),
        ("Python [2] and Django [2].", [2]),
        ("No information available.", []),
        ("Source [4] and source [1].", [4, 1]),
        ("Invalid citation [abc].", [])
    ]
)
def test_extract_citation_ids(answer, expected):

    assert extract_citation_ids(answer) == expected


def test_get_cited_sources():

    documents = [
        Document(
            page_content="First document",
            metadata={"chunk_id": 10}
        ),

        Document(
            page_content="Second document",
            metadata={"chunk_id": 20}
        )
    ]

    sources = get_cited_sources(
        "Python is useful [2].",
        documents
    )

    assert len(sources) == 1

    assert sources[0]["citation_id"] == 2

    assert sources[0]["chunk_id"] == 20


def test_invalid_citations():

    answer = "Valid [2], invalid [0] and [9]."

    assert get_invalid_citations(
        answer,
        4
    ) == [0, 9]


def test_no_citations():

    assert get_cited_sources(
        "Information unavailable.",
        []
    ) == []


@pytest.mark.parametrize(
    "seconds, expected",
    [
        (0, "00:00:00"),
        (31.52, "00:00:31"),
        (60, "00:01:00"),
        (1378.56, "00:22:58"),
        (3600, "01:00:00")
    ]
)
def test_format_timestamp(seconds, expected):

    assert format_timestamp(seconds) == expected