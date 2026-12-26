from src.youtube_loader import fetch_transcript
from src.text_splitter import split_documents


def main():

    url = input("Enter YouTube video URL: ")

    # Step 1: Fetch transcript
    documents = fetch_transcript(url)

    print("\nOriginal documents:", len(documents))

    # Step 2: Generate chunks
    chunks = split_documents(documents)

    print("Total chunks:", len(chunks))

    # Step 3: Display first 3 chunks
    for chunk in chunks[:3]:

        print("\n" + "=" * 50)

        print("Chunk ID:", chunk.metadata["chunk_id"])

        print("Content:", chunk.page_content)

        print("Length:", len(chunk.page_content))

        print("Metadata:", chunk.metadata)


if __name__ == "__main__":
    main()