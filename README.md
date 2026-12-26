# LearnMind AI

A multi-source RAG-based intelligent learning assistant
designed to help students learn from educational content.

## Project Overview

LearnMind AI aims to transform YouTube videos, PDF
documents, and text into interactive learning experiences
using Large Language Models and Retrieval-Augmented
Generation (RAG).

This project is currently under active development.

## Implemented Features

- Groq LLM integration using LangChain
- YouTube transcript extraction
- Multiple YouTube URL format support
- English and Hindi transcript support
- LangChain Document creation
- Timestamp-based source metadata
- Invalid URL validation
- Exception handling
- Automated unit testing
- Secure API key configuration

## Planned Features

- Retrieval-Augmented Generation (RAG)
- Hugging Face embeddings
- FAISS vector database
- YouTube video question answering
- PDF-based question answering
- Automatic notes generation
- Quiz generation
- Source citations
- Conversational memory
- Streamlit user interface
- Cloud deployment

## Technology Stack

| Technology | Purpose | Status |
|---|---|---|
| Python 3.12 | Programming language | Implemented |
| LangChain | LLM orchestration | Implemented |
| Groq | LLM inference | Implemented |
| YouTube Transcript API | Caption extraction | Implemented |
| Pytest | Automated testing | Implemented |
| Python Dotenv | Environment configuration | Implemented |
| Hugging Face | Embeddings | Planned |
| FAISS | Vector storage | Planned |
| Streamlit | User interface | Planned |

## Project Structure

```text
LearnMind-AI/
├── src/
│   ├── __init__.py
│   └── youtube_loader.py
├── tests/
│   └── test_youtube_loader.py
├── .env.example
├── .gitignore
├── check_groq.py
├── main.py
├── requirements.txt
└── README.md
```

## Installation

Clone the repository:

```bash
git clone https://github.com/ashishjrs-02/LearnMind-AI.git
cd LearnMind-AI
```

Create a virtual environment:

```powershell
py -3.12 -m venv .venv
```

Activate the virtual environment on Windows:

```powershell
.\.venv\Scripts\Activate.ps1
```

Install dependencies:

```bash
python -m pip install -r requirements.txt
```

## Environment Configuration

Create a `.env` file using `.env.example` as a reference.

```env
GROQ_API_KEY=your_groq_api_key
```

Never commit your actual API key to GitHub.

## Usage

Verify Groq API connectivity:

```bash
python check_groq.py
```

Run YouTube transcript extraction:

```bash
python main.py
```

Enter a valid YouTube video URL when prompted.

## Testing

Run automated unit tests:

```bash
python -m pytest -v
```

Current test results:

- Total tests: 12
- Passed: 12
- Failed: 0

The current tests validate YouTube video ID extraction
and invalid URL handling.

## Limitations

- YouTube transcripts must be available.
- Transcript extraction may be affected by network restrictions.
- Groq API usage is subject to provider rate limits.
- RAG-based question answering is under development.

## Development Roadmap

- [x] Project environment setup
- [x] Git and GitHub configuration
- [x] Groq API integration
- [x] YouTube transcript extraction
- [x] Automated URL validation tests
- [ ] Text splitting
- [ ] Embedding generation
- [ ] FAISS vector database
- [ ] RAG question answering
- [ ] PDF integration
- [ ] Streamlit frontend
- [ ] Cloud deployment

## Author

Ashish

GitHub: https://github.com/ashishjrs-02

## Project Status

Phase 1: Foundation and YouTube transcript extraction.