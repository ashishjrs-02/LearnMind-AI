import re
from urllib.parse import urlparse, parse_qs

from youtube_transcript_api import YouTubeTranscriptApi
from langchain_core.documents import Document


def extract_video_id(url: str) -> str:
    """Extract and validate a YouTube video ID."""

    # Remove unnecessary spaces
    url = url.strip()

    # Break the URL into different components
    parsed_url = urlparse(url)

    # Extract the domain name
    host = parsed_url.hostname

    # Validate URL protocol
    if parsed_url.scheme not in ("http", "https"):
        raise ValueError("Please enter a valid YouTube URL.")

    video_id = None

    # Handle short YouTube URLs
    if host == "youtu.be":
        video_id = parsed_url.path.strip("/")

    # Handle normal YouTube URLs
    elif host in (
        "youtube.com",
        "www.youtube.com",
        "m.youtube.com"
    ):

        if parsed_url.path == "/watch":

            query_params = parse_qs(parsed_url.query)

            video_id = query_params.get("v", [None])[0]

        # Handle Shorts, embedded and live videos
        elif parsed_url.path.startswith(
            ("/shorts/", "/embed/", "/live/")
        ):

            video_id = parsed_url.path.split("/")[2]

    # Validate the extracted video ID
    if not video_id or not re.fullmatch(
        r"[A-Za-z0-9_-]{11}", video_id
    ):
        raise ValueError("Invalid YouTube URL or video ID.")

    return video_id


def fetch_transcript(
    url: str,
    languages: tuple[str, ...] = ("en", "hi")
) -> list[Document]:
    """Fetch YouTube captions as LangChain Documents."""

    # Extract video ID
    video_id = extract_video_id(url)

    # Initialize YouTube Transcript API
    api = YouTubeTranscriptApi()

    # Fetch available transcript
    transcript = api.fetch(
        video_id,
        languages=list(languages)
    )

    # Store LangChain Documents
    documents = []

    # Process each transcript segment
    for snippet in transcript:

        text = snippet.text.strip()

        # Skip empty transcript segments
        if not text:
            continue

        document = Document(
            page_content=text,

            metadata={
                "source": "youtube",
                "video_id": video_id,
                "language": transcript.language_code,
                "start": snippet.start,
                "duration": snippet.duration,
                "end": snippet.start + snippet.duration,
                "url": (
                    f"https://www.youtube.com/watch?"
                    f"v={video_id}&t={int(snippet.start)}s"
                )
            }
        )

        documents.append(document)

    return documents