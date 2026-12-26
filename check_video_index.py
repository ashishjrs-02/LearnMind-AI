
from time import perf_counter

from src.video_index import get_or_create_video_index
from src.vector_store import get_retriever
from src.citations import format_timestamp


def main():

    print("=" * 60)
    print("LearnMind AI - Persistent Video Index Test")
    print("=" * 60)

    url = input(
        "\nEnter YouTube video URL: "
    ).strip()

    # Create or load vector store
    start_time = perf_counter()

    vector_store, cache_hit = get_or_create_video_index(
        url
    )

    elapsed_time = perf_counter() - start_time

    print("\n" + "=" * 60)
    print("INDEX INFORMATION")
    print("=" * 60)

    print("Cache used:", cache_hit)

    print(
        "Total vectors:",
        vector_store.index.ntotal
    )

    print(
        "Vector dimensions:",
        vector_store.index.d
    )

    print(
        f"Initialization time: {elapsed_time:.2f} seconds"
    )

    # Create retriever
    retriever = get_retriever(
        vector_store,
        k=4
    )

    question = input(
        "\nEnter your question: "
    ).strip()

    if not question:
        print("Question cannot be empty.")
        return

    # Measure retrieval time
    start_time = perf_counter()

    documents = retriever.invoke(question)

    retrieval_time = perf_counter() - start_time

    print("\nRetrieved documents:", len(documents))

    for index, doc in enumerate(documents, start=1):

        metadata = doc.metadata

        print("\n" + "-" * 60)

        print("Result:", index)

        print(
            "Chunk ID:",
            metadata.get("chunk_id", "Unknown")
        )

        print(
            "Start:",
            format_timestamp(metadata.get("start", 0))
        )

        print(
            "End:",
            format_timestamp(metadata.get("end", 0))
        )

        print("\nContent:")
        print(doc.page_content)

        print("\nSource:", metadata.get("url"))

    print(
        f"\nRetrieval time: {retrieval_time:.2f} seconds"
    )


if __name__ == "__main__":
    main()
