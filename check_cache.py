from src.youtube_loader import extract_video_id

from src.cache_manager import (
    get_cache_path,
    cache_exists,
    create_cache_directory
)


def main():

    print("=" * 55)
    print("LearnMind AI - Cache Manager Test")
    print("=" * 55)

    url = input("\nEnter YouTube video URL: ").strip()

    # Extract unique video ID
    video_id = extract_video_id(url)

    print("\nVideo ID:", video_id)

    # Generate cache path
    cache_path = get_cache_path(video_id)

    print("\nCache path:")
    print(cache_path)

    # Check cache availability
    print("\nCache exists:", cache_exists(video_id))

    # Create directory
    created_path = create_cache_directory(video_id)

    print("\nCache directory created successfully!")

    print("Directory exists:", created_path.is_dir())

    # Check again
    print("FAISS cache exists:", cache_exists(video_id))


if __name__ == "__main__":
    main()