
# LearnMind AI

### Multi-Source RAG-Based Intelligent Learning Assistant

LearnMind AI is an AI-powered learning assistant
designed to help users understand educational
content through natural language conversations.

The current implementation supports YouTube-based
Retrieval-Augmented Generation (RAG), persistent
vector caching, source citations, and timestamp-based
references.

## Current Features

- YouTube transcript extraction
- Multiple YouTube URL format support
- Recursive text splitting with overlap
- Local Hugging Face sentence embeddings
- FAISS vector similarity search
- Groq-powered LLM answer generation
- Context-grounded RAG responses
- Source citation validation
- YouTube timestamp references
- Persistent FAISS vector caching
- Automatic cache hit and miss detection
- Recovery from selected cache loading errors
- Command-line chatbot interface
- Input validation and exception handling
- 40 passing automated tests

## Technology Stack

| Technology | Purpose |
|---|---|
| Python 3.12 | Programming language |
| LangChain | RAG orchestration |
| Groq | LLM inference |
| GPT-OSS-20B | Language model |
| Hugging Face | Embedding model distribution |
| Sentence Transformers | Local text embeddings |
| FAISS | Vector similarity search |
| PyTorch | Embedding model inference |
| YouTube Transcript API | Transcript extraction |
| Pytest | Automated testing |
| Git and GitHub | Version control |

## System Architecture

```mermaid
flowchart TD
    A[YouTube URL] --> B[Extract Video ID]
    B --> C{Cache Available?}
    C -->|Yes| D[Load Saved FAISS Index]
    C -->|No| E[Fetch Transcript]
    D --> F{Loading Successful?}
    F -->|No| E
    E --> G[Split Documents]
    G --> H[Generate Embeddings]
    H --> I[Create FAISS Index]
    I --> J[Save Vector Store]
    F -->|Yes| K[Initialize Retriever]
    J --> K
    L[User Question] --> K
    K --> M[Retrieve Relevant Chunks]
    M --> N[RAG Prompt]
    N --> O[Groq LLM]
    O --> P[Answer with Citations]
```

## Project Structure

```text
LearnMind-AI/
├── src/
│   ├── __init__.py
│   ├── youtube_loader.py
│   ├── text_splitter.py
│   ├── embeddings.py
│   ├── vector_store.py
│   ├── rag_chain.py
│   ├── citations.py
│   ├── cache_manager.py
│   └── video_index.py
├── tests/
│   ├── test_youtube_loader.py
│   ├── test_citations.py
│   ├── test_cache_manager.py
│   └── test_video_index.py
├── check_groq.py
├── check_embeddings.py
├── check_splitter.py
├── check_vector_store.py
├── check_rag.py
├── check_cache.py
├── check_video_index.py
├── main.py
├── requirements.txt
├── README.md
├── .env.example
└── .gitignore
```

## Installation

### 1. Clone the repository

```bash
git clone https://github.com/ashishjrs-02/LearnMind-AI.git
cd LearnMind-AI
```

### 2. Create a virtual environment

```powershell
py -3.12 -m venv .venv
```

### 3. Activate the virtual environment

Windows PowerShell:

```powershell
.\.venv\Scripts\Activate.ps1
```

### 4. Install dependencies

```powershell
python -m pip install -r requirements.txt
```

### 5. Configure environment variables

```powershell
Copy-Item .env.example .env
```

Add your Groq API key to the `.env` file:

```env
GROQ_API_KEY=your_groq_api_key_here
```

Never commit real API keys to GitHub.

## Run the Application

```powershell
python main.py
```

Enter a YouTube video URL and ask questions
related to its content.

Type `exit` or `quit` to close the chatbot.

## Persistent Caching

LearnMind AI saves generated FAISS indexes
locally using a versioned video-ID-based cache.

```text
vector_store/
└── v1/
    └── video_id/
        ├── index.faiss
        └── index.pkl
```

For an existing valid cache, the application
reuses stored document embeddings instead of
repeating transcript extraction, text splitting,
and document embedding generation.

New user questions still require query embeddings.

Only trusted, locally generated FAISS cache files
should be loaded because pickle deserialization
can execute malicious code.

## Initial Performance Results

Test video: Python beginner tutorial

| Metric | Observed Result |
|---|---:|
| Transcript documents | 1,642 |
| Text chunks | 80 |
| Stored vectors | 80 |
| Embedding dimensions | 384 |
| Initial index creation | 30.19 seconds |
| Sample retrieval time | 0.05 seconds |
| FAISS index size | 122,925 bytes |
| Metadata file size | 80,687 bytes |

These results are from a single local test run.
Performance varies with hardware, network
conditions, model initialization, and video size.

Cache loading benchmarks are pending.

## Automated Testing

Run all tests:

```powershell
python -m pytest -v
```

Latest verified result:

```text
40 passed, 1 warning in 1.95s
```

| Test Category | Passing Tests |
|---|---:|
| YouTube URL validation | 12 |
| Citation validation | 14 |
| Cache management | 11 |
| Video indexing and recovery | 3 |
| Total | 40 |

## Current Limitations

- YouTube transcripts must be accessible.
- Cloud-hosted transcript requests may be blocked.
- Retrieval quality may vary across questions.
- Hindi and Hinglish retrieval requires improvement.
- Citation IDs are validated, but semantic citation
  correctness is not fully verified.
- Cache invalidation is manually versioned.
- Concurrent cache writes are not yet supported.
- Cache recovery tests currently use mocked failures.
- The installed langchain-community package reports
  a deprecation warning; migration review is planned.
- Conversational memory is not yet implemented.

## Development Roadmap

- [x] Project setup and GitHub integration
- [x] YouTube transcript extraction
- [x] Text splitting and local embeddings
- [x] FAISS vector store and retrieval
- [x] RAG-based answer generation
- [x] Source citations and timestamps
- [x] Persistent vector caching
- [x] Basic cache error recovery
- [x] Automated unit testing
- [ ] Conversational memory
- [ ] Context-aware query rewriting
- [ ] Hybrid search and reranking
- [ ] Retrieval evaluation
- [ ] PDF document support
- [ ] Multi-source RAG
- [ ] AI-generated notes and summaries
- [ ] Quiz and MCQ generation
- [ ] SQLite chat history
- [ ] Streamlit web interface
- [ ] Cloud deployment

## Author

Ashish

GitHub: https://github.com/ashishjrs-02

## Project Status

Actively under development as a placement-oriented
Generative AI and software engineering project.
