import re

from langchain_core.documents import Document


def extract_citation_ids(answer: str) -> list[int]:
    """
    Extract unique citation numbers from an AI answer.
    """

    matches = re.findall(r"\[(\d+)\]", answer)

    citation_ids = list(
        dict.fromkeys(
            int(match) for match in matches
        )
    )

    return citation_ids


def get_cited_sources(
    answer: str,
    documents: list[Document]
) -> list[dict]:
    """
    Return only valid sources cited in the answer.
    """

    citation_ids = extract_citation_ids(answer)

    sources = []

    for citation_id in citation_ids:

        # Validate citation number
        if 1 <= citation_id <= len(documents):

            document = documents[citation_id - 1]

            metadata = document.metadata

            sources.append({
                "citation_id": citation_id,
                "chunk_id": metadata.get("chunk_id"),
                "start": metadata.get("start"),
                "end": metadata.get("end"),
                "url": metadata.get("url"),
                "content": document.page_content
            })

    return sources


def get_invalid_citations(
    answer: str,
    total_documents: int
) -> list[int]:
    """
    Identify citation numbers outside the document list.
    """

    return [
        citation_id
        for citation_id in extract_citation_ids(answer)
        if not 1 <= citation_id <= total_documents
    ]


def format_timestamp(seconds: float) -> str:
    """
    Convert seconds into HH:MM:SS format.
    """

    total_seconds = max(0, int(seconds))

    hours, remaining = divmod(total_seconds, 3600)

    minutes, seconds = divmod(remaining, 60)

    return f"{hours:02d}:{minutes:02d}:{seconds:02d}"