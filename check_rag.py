from time import perf_counter

from src.youtube_loader import fetch_transcript
from src.text_splitter import split_documents

from src.vector_store import (
    create_vector_store,
    get_retriever
)

from src.rag_chain import create_rag_chain


def main():

    print("=" * 55)
    print("LearnMind AI - RAG Chatbot Test")
    print("=" * 55)

    url = input("\nEnter YouTube video URL: ").strip()

    # Step 1: Fetch transcript
    print("\nFetching transcript...")

    documents = fetch_transcript(url)

    print("Original documents:", len(documents))

    # Step 2: Split documents
    chunks = split_documents(documents)

    print("Total chunks:", len(chunks))

    # Step 3: Create vector store
    print("\nCreating FAISS vector store...")

    vector_store = create_vector_store(chunks)

    print("Stored vectors:", vector_store.index.ntotal)

    # Step 4: Create retriever
    retriever = get_retriever(
        vector_store,
        k=4
    )

    # Step 5: Create RAG chain
    rag_chain = create_rag_chain(retriever)

    print("\nRAG chatbot is ready!")
    print("Type 'exit' to stop the chatbot.")

    # Step 6: Start conversation loop
    while True:

        question = input("\nYou: ").strip()

        if question.lower() in ["exit", "quit"]:

            print("\nThank you for using LearnMind AI!")
            break

        if not question:

            print("Please enter a valid question.")
            continue

        # Step 7: Execute RAG chain
        start_time = perf_counter()

        try:

            result = rag_chain.invoke(question)

            elapsed_time = perf_counter() - start_time

            # Step 8: Display answer
            print("\nLearnMind AI:")
            print(result["answer"])

            # Step 9: Display retrieved sources
            print("\nRetrieved Sources:")

            for index, doc in enumerate(
                result["documents"],
                start=1
            ):

                metadata = doc.metadata

                print(
                    f"\n[{index}] Chunk "
                    f"{metadata.get('chunk_id', 'Unknown')}"
                )

                print(
                    "Start time:",
                    metadata.get("start")
                )

                print(
                    "End time:",
                    metadata.get("end")
                )

                print(
                    "URL:",
                    metadata.get("url")
                )

            print(
                "\nResponse time:",
                round(elapsed_time, 2),
                "seconds"
            )

        except Exception as error:

            print("\nError:", error)


if __name__ == "__main__":
    main()