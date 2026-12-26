from langchain_core.documents import Document
from langchain_text_splitters import RecursiveCharacterTextSplitter


def split_documents(
    documents: list[Document],
    chunk_size: int = 800,
    chunk_overlap: int = 150
) -> list[Document]:
    """
    Split YouTube transcript documents into meaningful chunks
    while preserving timestamp metadata.
    """

    if not documents:
        return []

    # Combine transcript segments and record their positions
    parts = []
    positions = []
    cursor = 0

    for doc in documents:
        text = doc.page_content.strip()

        if not text:
            continue

        if parts:
            cursor += 1

        start_position = cursor
        cursor += len(text)

        positions.append(
            (start_position, cursor, doc.metadata)
        )

        parts.append(text)

    if not parts:
        return []

    full_text = " ".join(parts)

    # Initialize the text splitter
    splitter = RecursiveCharacterTextSplitter(
        chunk_size=chunk_size,
        chunk_overlap=chunk_overlap,
        length_function=len,
        add_start_index=True
    )

    # Generate chunks
    chunks = splitter.create_documents([full_text])

    # Restore timestamp metadata
    for index, chunk in enumerate(chunks):

        chunk_start = chunk.metadata["start_index"]
        chunk_end = chunk_start + len(chunk.page_content)

        matched_segments = [
            metadata
            for start, end, metadata in positions
            if start < chunk_end and end > chunk_start
        ]

        if matched_segments:
            first = matched_segments[0]
            last = matched_segments[-1]

            video_id = first["video_id"]
            start_time = first["start"]
            end_time = max(
                item["end"] for item in matched_segments
            )

            chunk.metadata.update({
                "source": "youtube",
                "video_id": video_id,
                "language": first["language"],
                "chunk_id": index + 1,
                "start": start_time,
                "end": end_time,
                "duration": end_time - start_time,
                "url": (
                    f"https://www.youtube.com/watch?v="
                    f"{video_id}&t={int(start_time)}s"
                )
            })

    return chunks