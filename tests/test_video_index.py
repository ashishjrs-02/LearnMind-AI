
from unittest.mock import Mock

from src import video_index


URL = "https://youtu.be/kqtD5dpn9C8"


def setup_dependencies(monkeypatch, tmp_path):

    store = Mock()

    store.index.ntotal = 80

    fetch = Mock(return_value=["transcript"])

    split = Mock(return_value=["chunk"])

    create = Mock(return_value=store)

    save = Mock()

    monkeypatch.setattr(
        video_index,
        "get_cache_path",
        lambda video_id: tmp_path
    )

    monkeypatch.setattr(
        video_index,
        "create_cache_directory",
        lambda video_id: tmp_path
    )

    monkeypatch.setattr(
        video_index,
        "fetch_transcript",
        fetch
    )

    monkeypatch.setattr(
        video_index,
        "split_documents",
        split
    )

    monkeypatch.setattr(
        video_index,
        "create_vector_store",
        create
    )

    monkeypatch.setattr(
        video_index,
        "save_vector_store",
        save
    )

    return store, fetch, split, create, save


# 1. Test cache hit
def test_cache_hit(monkeypatch, tmp_path):

    store, fetch, split, create, save = (
        setup_dependencies(monkeypatch, tmp_path)
    )

    monkeypatch.setattr(
        video_index,
        "cache_exists",
        lambda video_id: True
    )

    load = Mock(return_value=store)

    monkeypatch.setattr(
        video_index,
        "load_vector_store",
        load
    )

    result, cache_hit = (
        video_index.get_or_create_video_index(URL)
    )

    assert result is store
    assert cache_hit is True

    load.assert_called_once_with(tmp_path)

    fetch.assert_not_called()
    split.assert_not_called()
    create.assert_not_called()
    save.assert_not_called()


# 2. Test cache miss
def test_cache_miss(monkeypatch, tmp_path):

    store, fetch, split, create, save = (
        setup_dependencies(monkeypatch, tmp_path)
    )

    monkeypatch.setattr(
        video_index,
        "cache_exists",
        lambda video_id: False
    )

    load = Mock()

    monkeypatch.setattr(
        video_index,
        "load_vector_store",
        load
    )

    result, cache_hit = (
        video_index.get_or_create_video_index(URL)
    )

    assert result is store
    assert cache_hit is False

    load.assert_not_called()
    fetch.assert_called_once_with(URL)
    split.assert_called_once_with(["transcript"])
    create.assert_called_once_with(["chunk"])
    save.assert_called_once_with(store, tmp_path)


# 3. Test corrupted cache recovery
def test_corrupted_cache_recovery(
    monkeypatch,
    tmp_path
):

    store, fetch, split, create, save = (
        setup_dependencies(monkeypatch, tmp_path)
    )

    monkeypatch.setattr(
        video_index,
        "cache_exists",
        lambda video_id: True
    )

    load = Mock(
        side_effect=RuntimeError("Corrupted index")
    )

    monkeypatch.setattr(
        video_index,
        "load_vector_store",
        load
    )

    result, cache_hit = (
        video_index.get_or_create_video_index(URL)
    )

    assert result is store
    assert cache_hit is False

    load.assert_called_once_with(tmp_path)
    fetch.assert_called_once_with(URL)
    split.assert_called_once_with(["transcript"])
    create.assert_called_once_with(["chunk"])
    save.assert_called_once_with(store, tmp_path)
