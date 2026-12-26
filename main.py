from src.youtube_loader import fetch_transcript

from youtube_transcript_api import (
    TranscriptsDisabled,
    NoTranscriptFound,
    VideoUnavailable,
    RequestBlocked,
    IpBlocked,
    YouTubeTranscriptApiException
)


def main():

    print("=" * 50)
    print("Welcome to LearnMind AI")
    print("YouTube Transcript Extraction")
    print("=" * 50)

    # Get YouTube URL from user
    url = input("\nEnter YouTube video URL: ")

    try:

        # Fetch transcript as LangChain Documents
        documents = fetch_transcript(url)

        print("\nTranscript fetched successfully!")

        print(f"Total documents: {len(documents)}")

        print("\nFirst 3 transcript segments:\n")

        # Display first 3 Documents
        for index, doc in enumerate(documents[:3], start=1):

            print(f"Document {index}")

            print("Content:", doc.page_content)

            print("Metadata:", doc.metadata)

            print("-" * 50)

    except ValueError as error:

        print("Invalid input:", error)

    except TranscriptsDisabled:

        print("Transcripts are disabled for this video.")

    except NoTranscriptFound:

        print("English or Hindi transcript is not available.")

    except VideoUnavailable:

        print("This YouTube video is unavailable.")

    except (RequestBlocked, IpBlocked):

        print("YouTube has blocked the transcript request.")

    except YouTubeTranscriptApiException as error:

        print("Transcript extraction failed:", error)


if __name__ == "__main__":
    main()