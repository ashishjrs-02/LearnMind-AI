from langchain_groq import ChatGroq
from dotenv import load_dotenv


def main():

    # Load API key from .env file
    load_dotenv()

    # Initialize Groq chat model
    model = ChatGroq(
        model="openai/gpt-oss-20b",
        temperature=0,
        max_retries=2,
        timeout=30
    )

    # Send a test prompt to the AI model
    response = model.invoke(
        "Reply with exactly: LearnMind AI is ready!"
    )

    # Display the AI response
    print(response.content)


# Entry point of the program
if __name__ == "__main__":
    main()