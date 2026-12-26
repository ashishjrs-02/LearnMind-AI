
from time import perf_counter
import pickle

from langchain_community.vectorstores import FAISS

from src.youtube_loader import (
    extract_video_id,
    fetch_transcript
)

from src.text_splitter import split_documents

from src.vector_store import (
    create_vector_store,
    save_vector_store,
    load_vector_store
)

from src.cache_manager import (
    get_cache_path,
    cache_exists,
    create_cache_directory
)


def get_or_create_video_index(
    url: str
) -> tuple[FAISS, bool]:

    start_time = perf_counter()

    # Extract video ID
    video_id = extract_video_id(url)

    cache_path = get_cache_path(video_id)

    print("\nVideo ID:", video_id)

    # ==================================
    # 1. Attempt to load existing cache
    # ==================================

    if cache_exists(video_id):

        print("\n[CACHE HIT]")
        print("Loading saved FAISS vector store...")

        try:

            vector_store = load_vector_store(
                cache_path
            )

            elapsed_time = (
                perf_counter() - start_time
            )

            print(
                "Stored vectors:",
                vector_store.index.ntotal
            )

            print(
                f"Cache loading time: "
                f"{elapsed_time:.2f} seconds"
            )

            return vector_store, True

        except (
            OSError,
            RuntimeError,
            EOFError,
            pickle.UnpicklingError
        ) as error:

            print("\n[CACHE ERROR]")

            print("Unable to load saved index.")

            print("Reason:", error)

            print("Attempting to rebuild the index...")

    else:

        print("\n[CACHE MISS]")

    # ==================================
    # 2. Create or rebuild vector store
    # ==================================

    print("\nCreating video index...")

    print("\n[1/4] Fetching YouTube transcript...")

    documents = fetch_transcript(url)

    print("Transcript documents:", len(documents))

    print("\n[2/4] Splitting documents...")

    chunks = split_documents(documents)

    print("Total chunks:", len(chunks))

    print("\n[3/4] Generating embeddings and FAISS index...")

    vector_store = create_vector_store(chunks)

    print(
        "Stored vectors:",
        vector_store.index.ntotal
    )

    print("\n[4/4] Saving vector store to disk...")

    cache_path = create_cache_directory(video_id)

    save_vector_store(
        vector_store,
        cache_path
    )

    elapsed_time = perf_counter() - start_time

    print("\nVector store saved successfully!")

    print("Cache location:", cache_path)

    print(
        f"Index creation time: "
        f"{elapsed_time:.2f} seconds"
    )

    return vector_store, False
