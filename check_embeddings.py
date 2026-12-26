import numpy as np
from time import perf_counter

from src.embeddings import get_embeddings


def main():

    print("=" * 50)
    print("LearnMind AI - Embedding Model Test")
    print("=" * 50)

    # Step 1: Load embedding model
    start_time = perf_counter()

    embeddings = get_embeddings()

    print("\nEmbedding model loaded successfully!")

    print(
        "Model loading time:",
        round(perf_counter() - start_time, 2),
        "seconds"
    )

    # Step 2: Sample documents
    texts = [
        "Python is a programming language.",
        "Python is used for software development.",
        "Cricket is a popular outdoor sport."
    ]

    # Step 3: Generate document embeddings
    vectors = embeddings.embed_documents(texts)

    print("\nTotal documents:", len(texts))

    print("Total vectors:", len(vectors))

    print("Embedding dimensions:", len(vectors[0]))

    print("Vector shape:", np.array(vectors).shape)

    print("\nFirst 5 values:")

    print(vectors[0][:5])

    # Step 4: Generate query embedding
    query = "What is Python programming?"

    query_vector = embeddings.embed_query(query)

    print("\nUser query:", query)

    print("Query dimensions:", len(query_vector))

    # Step 5: Calculate similarity
    print("\nSemantic similarity results:")

    scores = []

    for text, vector in zip(texts, vectors):

        similarity = float(np.dot(query_vector, vector))

        scores.append(similarity)

        print(
            f"{similarity:.4f} -> {text}"
        )

    # Step 6: Find most relevant document
    best_index = int(np.argmax(scores))

    print("\nMost relevant document:")

    print(texts[best_index])

    # Step 7: Verify normalization
    print(
        "\nQuery vector magnitude:",
        round(float(np.linalg.norm(query_vector)), 4)
    )

    # Step 8: Verify model caching
    second_model = get_embeddings()

    print(
        "Model caching working:",
        embeddings is second_model
    )


if __name__ == "__main__":
    main()