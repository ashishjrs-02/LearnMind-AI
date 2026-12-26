
import pytest

from src import cache_manager


VIDEO_ID = "kqtD5dpn9C8"


# 1. Test cache path generation
def test_get_cache_path(tmp_path, monkeypatch):

    monkeypatch.setattr(
        cache_manager,
        "CACHE_DIR",
        tmp_path
    )

    expected_path = (
        tmp_path
        / cache_manager.CACHE_VERSION
        / VIDEO_ID
    )

    assert (
        cache_manager.get_cache_path(VIDEO_ID)
        == expected_path
    )


# 2. Test invalid video IDs
@pytest.mark.parametrize(
    "video_id",
    [
        "",
        "abc",
        "../invalid",
        "invalid video",
        "123456789012"
    ]
)
def test_invalid_video_id(video_id):

    with pytest.raises(ValueError):

        cache_manager.get_cache_path(video_id)


# 3. Test missing cache
def test_missing_cache(tmp_path, monkeypatch):

    monkeypatch.setattr(
        cache_manager,
        "CACHE_DIR",
        tmp_path
    )

    assert cache_manager.cache_exists(VIDEO_ID) is False


# 4. Test directory creation
def test_create_cache_directory(
    tmp_path,
    monkeypatch
):

    monkeypatch.setattr(
        cache_manager,
        "CACHE_DIR",
        tmp_path
    )

    cache_path = (
        cache_manager.create_cache_directory(
            VIDEO_ID
        )
    )

    assert cache_path.is_dir()


# 5. Test incomplete cache
def test_incomplete_cache(tmp_path, monkeypatch):

    monkeypatch.setattr(
        cache_manager,
        "CACHE_DIR",
        tmp_path
    )

    cache_path = (
        cache_manager.create_cache_directory(
            VIDEO_ID
        )
    )

    # Create only one required file
    (cache_path / "index.faiss").touch()

    assert cache_manager.cache_exists(VIDEO_ID) is False


# 6. Test both cache files exist
def test_complete_cache(tmp_path, monkeypatch):

    monkeypatch.setattr(
        cache_manager,
        "CACHE_DIR",
        tmp_path
    )

    cache_path = (
        cache_manager.create_cache_directory(
            VIDEO_ID
        )
    )

    # Create placeholder files
    (cache_path / "index.faiss").touch()

    (cache_path / "index.pkl").touch()

    assert cache_manager.cache_exists(VIDEO_ID) is True


# 7. Test repeated directory creation
def test_repeated_directory_creation(
    tmp_path,
    monkeypatch
):

    monkeypatch.setattr(
        cache_manager,
        "CACHE_DIR",
        tmp_path
    )

    first_path = (
        cache_manager.create_cache_directory(
            VIDEO_ID
        )
    )

    second_path = (
        cache_manager.create_cache_directory(
            VIDEO_ID
        )
    )

    assert first_path == second_path

    assert second_path.is_dir()
