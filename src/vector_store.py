from langchain_core.documents import Document
from langchain_community.vectorstores import FAISS
from langchain_core.vectorstores import VectorStoreRetriever

from src.embeddings import get_embeddings


def create_vector_store(
    documents: list[Document]
) -> FAISS:
    """
    Generate document embeddings and create a FAISS
    vector store.
    """

    # Validate input documents
    if not documents:
        raise ValueError(
            "Cannot create vector store from empty documents."
        )

    # Load cached embedding model
    embeddings = get_embeddings()

    # Generate embeddings and create FAISS index
    vector_store = FAISS.from_documents(
        documents=documents,
        embedding=embeddings
    )

    return vector_store


def get_retriever(
    vector_store: FAISS,
    k: int = 4
) -> VectorStoreRetriever:
    """
    Create a similarity-based retriever.
    """

    if k <= 0:
        raise ValueError("k must be greater than zero.")

    retriever = vector_store.as_retriever(
        search_type="similarity",
        search_kwargs={
            "k": k
        }
    )

    return retriever