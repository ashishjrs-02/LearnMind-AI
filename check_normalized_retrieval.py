
from src.video_index import (
    get_or_create_video_index
)

from src.vector_store import get_retriever

from src.query_rewriter import (
    rewrite_question
)

from src.chat_memory import ChatMemory


def display_results(title, documents):

    print("\n" + "-" * 60)

    print(title)

    print("-" * 60)

    chunk_ids = []

    for index, document in enumerate(
        documents,
        start=1
    ):

        chunk_id = document.metadata.get(
            "chunk_id"
        )

        chunk_ids.append(chunk_id)

        print(
            f"\nRank {index} | "
            f"Chunk ID: {chunk_id}"
        )

        print(
            document.page_content[:200]
        )

    return chunk_ids


def main():

    print("=" * 60)

    print("LearnMind AI - Retrieval Comparison")

    print("=" * 60)

    url = (
        "https://youtu.be/kqtD5dpn9C8"
    )

    # Load existing cached vector store
    vector_store, cache_hit = (
        get_or_create_video_index(url)
    )

    print("\nCache used:", cache_hit)

    retriever = get_retriever(
        vector_store,
        k=4
    )

    memory = ChatMemory()

    original_question = (
        "Python ke kya kya uses hain? "
        "Explain in Hindi."
    )

    print("\nOriginal question:")
    print(original_question)

    # ==================================
    # 1. Retrieval without normalization
    # ==================================

    original_documents = retriever.invoke(
        original_question
    )

    original_ids = display_results(
        "WITHOUT QUERY NORMALIZATION",
        original_documents
    )

    # ==================================
    # 2. Normalize question
    # ==================================

    retrieval_query = rewrite_question(
        question=original_question,
        chat_history=memory.get_recent_history()
    )

    print("\nNormalized retrieval query:")
    print(retrieval_query)

    # ==================================
    # 3. Retrieval after normalization
    # ==================================

    normalized_documents = retriever.invoke(
        retrieval_query
    )

    normalized_ids = display_results(
        "WITH QUERY NORMALIZATION",
        normalized_documents
    )

    # ==================================
    # 4. Compare retrieval results
    # ==================================

    print("\n" + "=" * 60)

    print("RETRIEVAL COMPARISON")

    print("=" * 60)

    print(
        "Original retrieved chunks:",
        original_ids
    )

    print(
        "Normalized retrieved chunks:",
        normalized_ids
    )

    # Known relevant chunk for this test
    relevant_chunk = 2

    print(
        "\nRelevant chunk:",
        relevant_chunk
    )

    print(
        "Found before normalization:",
        relevant_chunk in original_ids
    )

    print(
        "Found after normalization:",
        relevant_chunk in normalized_ids
    )

    if relevant_chunk in normalized_ids:

        rank = (
            normalized_ids.index(
                relevant_chunk
            ) + 1
        )

        print(
            "Relevant chunk rank:",
            rank
        )

    else:

        print(
            "Relevant chunk was not retrieved."
        )


if __name__ == "__main__":
    main()
