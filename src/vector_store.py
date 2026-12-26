
from pathlib import Path

from langchain_core.documents import Document
from langchain_community.vectorstores import FAISS
from langchain_core.vectorstores import VectorStoreRetriever

from src.embeddings import get_embeddings


# 1. Create FAISS vector store
def create_vector_store(
    documents: list[Document]
) -> FAISS:

    if not documents:
        raise ValueError(
            "Cannot create vector store from empty documents."
        )

    embeddings = get_embeddings()

    vector_store = FAISS.from_documents(
        documents=documents,
        embedding=embeddings
    )

    return vector_store


# 2. Create retriever
def get_retriever(
    vector_store: FAISS,
    k: int = 4
) -> VectorStoreRetriever:

    if k <= 0:
        raise ValueError(
            "k must be greater than zero."
        )

    return vector_store.as_retriever(
        search_type="similarity",
        search_kwargs={"k": k}
    )


# 3. Save FAISS vector store
def save_vector_store(
    vector_store: FAISS,
    folder_path: Path
) -> None:

    folder_path = Path(folder_path)

    folder_path.mkdir(
        parents=True,
        exist_ok=True
    )

    vector_store.save_local(
        folder_path=str(folder_path)
    )


# 4. Load saved FAISS vector store
def load_vector_store(
    folder_path: Path
) -> FAISS:

    folder_path = Path(folder_path)

    faiss_file = folder_path / "index.faiss"
    pickle_file = folder_path / "index.pkl"

    if not faiss_file.is_file():
        raise FileNotFoundError(
            "FAISS index file not found."
        )

    if not pickle_file.is_file():
        raise FileNotFoundError(
            "FAISS metadata file not found."
        )

    embeddings = get_embeddings()

    # SECURITY:
    # Only load trusted, locally generated cache files.
    vector_store = FAISS.load_local(
        folder_path=str(folder_path),
        embeddings=embeddings,
        allow_dangerous_deserialization=True
    )

    return vector_store
