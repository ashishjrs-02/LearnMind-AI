
## Conversational and Multilingual RAG

LearnMind AI supports context-aware conversations
with YouTube educational videos.

The system resolves follow-up questions using
conversation history and normalizes Hindi and
Hinglish questions into English retrieval queries.

### Implemented Features

- Context-aware conversational RAG
- Independent in-memory chat sessions
- Recent conversation window of five turns
- Context-aware query rewriting
- English, Hindi and Hinglish query normalization
- Original question preservation
- Language-aware answer generation
- Query normalization failure fallback
- Timestamp-based source citations
- Missing and invalid citation warnings
- Session command routing
- Retrieval debugging
- Response time monitoring
- Automated unit and regression testing

## Conversational RAG Architecture

```mermaid
flowchart TD
    A[User Question] --> B[Input Validation]
    B --> C{Application Command?}

    C -->|Yes| D[Local Command Handler]
    C -->|No| E[Recent Chat History]

    E --> F[Query Rewriting and Normalization]
    F --> G[Standalone English Retrieval Query]

    G --> H[Hugging Face Query Embedding]
    H --> I[FAISS Vector Search]
    I --> J[Retrieved Documents]

    J --> K[Context and Original Question]
    K --> L[Groq LLM]
    L --> M[Generated Answer]

    M --> N[Citation Validation]
    N --> O[Display Answer and Sources]

    M --> P[Update Conversation Memory]
```

## Session Commands

| Command | Description |
|---|---|
| `/help` | Display available commands |
| `/history` | Display conversation history |
| `/clear` | Clear conversation memory |
| `/stats` | Display session statistics |
| `/debug` | Toggle retrieval debugging |
| `exit` | Exit the application |
| `quit` | Exit the application |

Application commands are processed locally without
invoking the RAG pipeline or external LLM APIs.

## Multilingual Query Example

Original question:

    Python ke kya kya uses hain?

Normalized retrieval query:

    What are the uses of Python?

Context-dependent follow-up:

    What are its uses?

Standalone retrieval query:

    What are the uses of Python?

The original question is preserved for answer
generation and conversation history.

## Automated Testing

Run all tests:

```bash
python -m pytest -v
```

Latest verified test results:

| Test Module | Passed |
|---|---:|
| YouTube Loader | 12 |
| Citation Validation | 14 |
| Cache Manager | 11 |
| Video Index | 3 |
| Chat Memory | 18 |
| Query Rewriter | 5 |
| Conversational RAG | 7 |
| Session Commands | 2 |
| Total | 72 |

Verified result:

    72 passed, 1 warning in 1.43s

Mocking is used to test application logic and
simulate API failures without consuming LLM quotas.

## Observed Performance

Test video ID: kqtD5dpn9C8

| Metric | Observed Result |
|---|---:|
| Transcript Documents | 1642 |
| Text Chunks | 80 |
| Embedding Dimensions | 384 |
| Initial Index Creation | 30.19 seconds |
| Latest Cache Loading | 12.30 seconds |
| Average Conversational Response | 2.59 seconds |
| Automated Test Cases | 72 |

The observed cache loading time was approximately
59.26% lower than the original index creation time.

These measurements are individual local observations,
not controlled performance benchmarks.

## Retrieval Improvement Example

Question:

    Python ke kya kya uses hain? Explain in Hindi.

Retrieved chunk IDs before query normalization:

    [7, 32, 26, 15]

Retrieved chunk IDs after query normalization:

    [32, 2, 7, 26]

Relevant chunk ID: 2

Query normalization improved retrieval in this example
by bringing the relevant chunk into the top four results.

## Current Limitations

- Conversation history is stored in memory and is
  lost when the application closes.
- Citation presence and numeric validity do not
  guarantee semantic correctness.
- The LLM may occasionally omit citations.
- Query normalization may misinterpret ambiguous input.
- Semantic similarity retrieval may rank irrelevant
  chunks above relevant chunks.
- English query normalization is primarily designed
  for English-language source material.
- YouTube transcript availability depends on the
  video and network environment.
- FAISS pickle files must only be loaded from
  trusted, locally generated caches.
- The current FAISS integration produces a
  langchain-community deprecation warning.
- Cloud deployment and persistent database storage
  are not yet implemented.

## Development Roadmap

- [x] Day 1: Project Setup and YouTube Loader
- [x] Day 2: RAG Pipeline and Source Citations
- [x] Day 3: Persistent FAISS Caching
- [x] Day 4: Conversational and Multilingual RAG
- [ ] Day 5: Advanced Retrieval and Evaluation
- [ ] Day 6: PDF and Multi-Source RAG
- [ ] Day 7: AI Notes and Quiz Generation
- [ ] Day 8: Streamlit User Interface
- [ ] Day 9: Database and Persistent History
- [ ] Day 10: Cloud Deployment and Final Testing
