from functools import lru_cache
from langchain_huggingface import HuggingFaceEmbeddings


# Default embedding model
MODEL_NAME = "sentence-transformers/all-MiniLM-L6-v2"


@lru_cache(maxsize=1)
def get_embeddings() -> HuggingFaceEmbeddings:
    """
    Initialize and return a CPU-based embedding model.

    Cache the model to avoid loading it repeatedly.
    """

    embeddings = HuggingFaceEmbeddings(

        model_name=MODEL_NAME,

        model_kwargs={
            "device": "cpu"
        },

        encode_kwargs={
            "normalize_embeddings": True,
            "batch_size": 16
        }

    )

    return embeddings