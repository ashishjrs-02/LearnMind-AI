import pytest

from src.youtube_loader import extract_video_id


# Test different valid YouTube URL formats
@pytest.mark.parametrize(
    "url, expected",
    [
        (
            "https://www.youtube.com/watch?v=kqtD5dpn9C8",
            "kqtD5dpn9C8"
        ),
        (
            "https://youtu.be/kqtD5dpn9C8",
            "kqtD5dpn9C8"
        ),
        (
            "https://www.youtube.com/shorts/kqtD5dpn9C8",
            "kqtD5dpn9C8"
        ),
        (
            "https://www.youtube.com/embed/kqtD5dpn9C8",
            "kqtD5dpn9C8"
        ),
        (
            "https://www.youtube.com/live/kqtD5dpn9C8",
            "kqtD5dpn9C8"
        ),
        (
            "https://www.youtube.com/watch?v=kqtD5dpn9C8&t=30",
            "kqtD5dpn9C8"
        )
    ]
)
def test_valid_youtube_urls(url, expected):

    actual = extract_video_id(url)

    assert actual == expected


# Test invalid YouTube URLs
@pytest.mark.parametrize(
    "url",
    [
        "https://example.com/watch?v=kqtD5dpn9C8",
        "https://youtu.be/abc",
        "https://www.youtube.com/watch",
        "not-a-url",
        "",
        "https://youtube.com.fake.com/watch?v=kqtD5dpn9C8"
    ]
)
def test_invalid_youtube_urls(url):

    with pytest.raises(ValueError):

        extract_video_id(url)