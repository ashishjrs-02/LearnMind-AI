from time import perf_counter

from src.youtube_loader import fetch_transcript
from src.text_splitter import split_documents
from src.vector_store import create_vector_store, get_retriever


def main():

    print("=" * 50)
    print("LearnMind AI - FAISS Vector Store Test")
    print("=" * 50)

    url = input("\nEnter YouTube video URL: ")

    # Step 1: Fetch YouTube transcript
    print("\nFetching transcript...")

    documents = fetch_transcript(url)

    print("Original documents:", len(documents))

    # Step 2: Generate chunks
    chunks = split_documents(documents)

    print("Total chunks:", len(chunks))

    # Step 3: Create FAISS vector store
    print("\nCreating FAISS vector store...")

    start_time = perf_counter()

    vector_store = create_vector_store(chunks)

    elapsed_time = perf_counter() - start_time

    print("\nFAISS vector store created successfully!")

    print(
        "Index creation time:",
        round(elapsed_time, 2),
        "seconds"
    )

    # Step 4: Verify FAISS index
    print(
        "Total stored vectors:",
        vector_store.index.ntotal
    )

    print(
        "Vector dimensions:",
        vector_store.index.d
    )

    # Step 5: Accept user question
    query = input("\nEnter your question: ")

    # Step 6: Similarity search with distance scores
    results = vector_store.similarity_search_with_score(
        query,
        k=4
    )

    print("\nTop matching documents:")

    for rank, (doc, score) in enumerate(
        results,
        start=1
    ):

        print("\n" + "=" * 50)

        print("Rank:", rank)

        print("Chunk ID:", doc.metadata["chunk_id"])

        print("Distance score:", round(float(score), 4))

        print("Content:", doc.page_content)

        print("Start time:", doc.metadata["start"])

        print("End time:", doc.metadata["end"])

        print("Source URL:", doc.metadata["url"])

    # Step 7: Create retriever
    retriever = get_retriever(
        vector_store,
        k=4
    )

    # Step 8: Retrieve relevant documents
    retrieved_docs = retriever.invoke(query)

    print("\n" + "=" * 50)

    print("Retriever test")

    print(
        "Retrieved documents:",
        len(retrieved_docs)
    )

    print(
        "Retrieved chunk IDs:",
        [
            doc.metadata["chunk_id"]
            for doc in retrieved_docs
        ]
    )


if __name__ == "__main__":
    main()