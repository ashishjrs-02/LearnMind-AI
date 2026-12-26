from pathlib import Path
import re


# Project root directory
PROJECT_ROOT = Path(__file__).resolve().parent.parent


# Main cache directory
CACHE_DIR = PROJECT_ROOT / "vector_store"


# Change version when indexing configuration changes
CACHE_VERSION = "v1"


def get_cache_path(video_id: str) -> Path:
    """
    Return the cache directory for a YouTube video.
    """

    # Validate video ID
    if not re.fullmatch(r"[A-Za-z0-9_-]{11}", video_id):
        raise ValueError("Invalid YouTube video ID.")

    return CACHE_DIR / CACHE_VERSION / video_id


def cache_exists(video_id: str) -> bool:
    """
    Check whether both FAISS cache files exist.
    """

    cache_path = get_cache_path(video_id)

    faiss_file = cache_path / "index.faiss"

    pickle_file = cache_path / "index.pkl"

    return (
        faiss_file.is_file()
        and pickle_file.is_file()
    )


def create_cache_directory(video_id: str) -> Path:
    """
    Create a directory for storing the FAISS index.
    """

    cache_path = get_cache_path(video_id)

    cache_path.mkdir(
        parents=True,
        exist_ok=True
    )

    return cache_path