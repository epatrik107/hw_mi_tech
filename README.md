# BME TVSZ Local RAG Assistant

A locally runnable Retrieval-Augmented Generation (RAG) application for answering questions about the **Budapest University of Technology and Economics (BME) Study and Examination Regulations** (*Tanulmányi és Vizsgaszabályzat*, TVSZ).

The project was developed as an independent laboratory project in the Data Science and Artificial Intelligence specialization at BME. Its goal is to make a long and complex university regulation document easier to navigate while keeping answers grounded in verifiable source passages.

## Highlights

* Fully local document-processing and question-answering workflow
* Structured PDF parsing with chapter, section, paragraph, point, and subpoint recognition
* Token-aware chunking with configurable strategies
* Semantic retrieval with multilingual embeddings and a persistent ChromaDB vector store
* Local LLM inference through Ollama
* Grounded Hungarian-language answers with safe fallback behavior
* Streamlit chat interface with streaming responses, source display, and performance metrics
* Docker and Docker Compose support
* Incremental preprocessing: expensive steps are skipped when generated outputs are already up to date

## Architecture

The solution separates offline ingestion from online question answering.

```text
Offline ingestion
PDF regulation document
        │
        ▼
Text extraction and cleanup
(header/footer filtering, line-wrap correction)
        │
        ▼
Hierarchical parsing
(chapters, sections, paragraphs, points, subpoints)
        │
        ▼
Token-aware chunking
(section / paragraph / sliding-window strategies)
        │
        ▼
Sentence-transformer embeddings
        │
        ▼
Persistent ChromaDB vector store
(cosine similarity)

Online question answering
User question
        │
        ▼
Semantic retrieval
        │
        ▼
Context assembly with source metadata
        │
        ▼
Local Ollama model
        │
        ▼
Grounded answer with source references
```

## Evaluation results

The prototype was evaluated on a 20-question test set containing:

* 16 questions answerable from the regulation document
* 4 deliberately unanswerable questions

| Metric                       | Result |
| ---------------------------- | -----: |
| Recall@6                     | 0.7188 |
| Hit@6                        | 0.8125 |
| Mean Reciprocal Rank         | 0.6059 |
| Recall@10                    | 0.8438 |
| Potential hallucination rate |     0% |
| Failed-answer rate           |     0% |
| Out-of-context citation rate |     5% |
| Correct source-citation rate |    40% |
| Average response time        | 11.2 s |

The retrieval component usually surfaced the relevant regulation passages. The system also avoided unsupported definitive answers on the evaluation set. The main limitation of the current prototype is source-citation consistency, which remains an important area for improvement.

## Technology stack

| Area                    | Tools                           |
| ----------------------- | ------------------------------- |
| Language                | Python                          |
| PDF processing          | PyMuPDF                         |
| Token-aware chunking    | tiktoken                        |
| Embeddings              | sentence-transformers           |
| Default embedding model | `intfloat/multilingual-e5-base` |
| Vector database         | ChromaDB                        |
| Local LLM runtime       | Ollama                          |
| Default LLM             | `qwen2.5:7b`                    |
| Web interface           | Streamlit                       |
| Packaging               | Docker, Docker Compose          |

## Core features

### Structured PDF processing

The parser reads the TVSZ PDF, removes repeating headers, footers, and page numbers using bounding-box filtering, fixes line-wrap issues, and converts the document into a hierarchical JSON representation.

The extracted structure preserves:

* chapters
* regulation sections
* paragraphs
* points
* subpoints

This makes it possible to retrieve meaningful passages and show human-readable references in generated answers.

### Configurable chunking strategies

The chunking module supports three strategies:

| Strategy    | Description                                                      |
| ----------- | ---------------------------------------------------------------- |
| `section`   | One full regulation section per chunk                            |
| `paragraph` | Structure-preserving paragraph-based chunks; recommended default |
| `sliding`   | Token-based overlapping sliding windows                          |

The default setup enforces a 512-token upper bound and applies overlap where needed to avoid losing relevant context around chunk boundaries.

### Local semantic retrieval

Document chunks are embedded with a multilingual sentence-transformer model and stored in a persistent ChromaDB collection. Queries are embedded using the same model, and relevant passages are retrieved using cosine similarity.

### Grounded answer generation

The local Ollama model receives only the retrieved context and the user question. The system prompt instructs the model to:

* answer in Hungarian
* use only the supplied context
* cite the relevant regulation section where possible
* avoid unsupported claims
* return a safe fallback message when the answer is not supported by the retrieved context

### Streamlit interface

The web interface provides:

* a chat-style interaction
* token-by-token streaming responses
* configurable retrieval depth (`top_k`)
* expandable source references
* cosine-distance information
* response-time and token-generation metrics
* chat-history reset

## Repository structure

```text
.
├── app.py                  # Streamlit chat interface
├── local_rag.py            # Vector-store initialization, retrieval, context assembly, and generation
├── prepare_data.py         # Incremental end-to-end preprocessing workflow
├── run_parser.py           # PDF cleanup and hierarchical parsing
├── chunk_sections.py       # Token-aware chunk generation
├── requirements.txt        # Python dependencies
├── Dockerfile              # Container image for the Streamlit application
├── docker-compose.yml      # Containerized application configuration
└── data/
    ├── bme_tvsz.pdf        # Source PDF
    ├── bme_tvsz.json       # Parsed hierarchical document
    ├── bme_tvsz_chunks.json# Generated chunks
    └── chroma_db/          # Persistent local vector store
```

Generated files under `data/` are created or refreshed automatically when needed.

## Getting started

### Prerequisites

* Python 3.11 or a compatible version
* Ollama installed locally
* A copy of the TVSZ PDF document

### 1. Clone the repository

```bash
git clone https://github.com/epatrik107/bme_independent_lab1.git
cd bme_independent_lab1
```

### 2. Create a virtual environment

```bash
python -m venv .venv
```

Activate it on Linux or macOS:

```bash
source .venv/bin/activate
```

Activate it on Windows:

```powershell
.venv\Scripts\activate
```

### 3. Install the dependencies

```bash
python -m pip install --upgrade pip
pip install -r requirements.txt
```

### 4. Prepare the input PDF

Place the regulation document at:

```text
data/bme_tvsz.pdf
```

### 5. Make the local LLM available

```bash
ollama pull qwen2.5:7b
```

Start the Ollama service if it is not already running:

```bash
ollama serve
```

The application also checks whether the configured model is available and attempts to pull it automatically when needed.

### 6. Build or refresh the local knowledge base

```bash
python prepare_data.py
```

This command:

1. parses the PDF when the structured JSON is missing or outdated
2. regenerates chunks when needed
3. initializes or refreshes the ChromaDB vector store

### 7. Start the web interface

```bash
streamlit run app.py
```

Then open the local Streamlit URL shown in the terminal.

## Docker Compose

The application can also be started with Docker Compose:

```bash
docker compose up --build
```

The default Compose configuration exposes the Streamlit application on port `8501` and expects an accessible Ollama service through:

```text
http://host.docker.internal:11434
```

The `data/` directory is mounted into the container so the parsed files and vector store remain persistent.

## Configuration

The main settings can be overridden through environment variables.

| Variable            | Default                         | Purpose                                  |
| ------------------- | ------------------------------- | ---------------------------------------- |
| `TVSZ_PDF_PATH`     | `data/bme_tvsz.pdf`             | Source PDF path                          |
| `TVSZ_JSON_PATH`    | `data/bme_tvsz.json`            | Parsed JSON path                         |
| `TVSZ_CHUNKS_PATH`  | `data/bme_tvsz_chunks.json`     | Chunk JSON path                          |
| `CHROMA_DB_PATH`    | `data/chroma_db`                | Persistent vector-store directory        |
| `EMBEDDING_MODEL`   | `intfloat/multilingual-e5-base` | Sentence-transformer model               |
| `CHROMA_COLLECTION` | `bme_tvsz`                      | ChromaDB collection name                 |
| `OLLAMA_MODEL`      | `qwen2.5:7b`                    | Local language model                     |
| `OLLAMA_HOST`       | local Ollama default            | Ollama server address                    |
| `TOP_K`             | `6`                             | Number of retrieved chunks               |
| `BATCH_SIZE`        | `100`                           | ChromaDB indexing batch size             |
| `RAG_OFFLINE_MODE`  | `0`                             | Enable offline Hugging Face loading mode |

Example:

```bash
OLLAMA_MODEL=qwen2.5:7b TOP_K=10 streamlit run app.py
```

## Reliability and privacy

The project was designed around grounded and privacy-preserving document QA:

* user questions remain local
* the regulation document is processed locally
* no cloud-hosted LLM API is required
* answers are generated from retrieved passages
* source metadata is displayed for verification
* missing context results in a safe fallback rather than a fabricated answer
* missing inputs, unavailable vector stores, and Ollama connectivity problems produce explicit error messages

## Limitations

This repository contains a working demonstration prototype rather than a production-ready service.

Known limitations include:

* source-citation consistency requires further improvement
* evaluation currently uses a relatively small 20-question test set
* answer speed depends on local hardware and model size
* the parser is tailored to the structure of the BME TVSZ document
* the quality of the system depends on the selected embedding model, local LLM, and retrieval depth

## Future work

Potential next steps:

* structured answer output with separate answer and citation fields
* larger and versioned evaluation datasets
* automated regression tests for retrieval quality
* comparison of multiple local language models
* improved citation validation
* support for additional document layouts
* optional reranking after semantic retrieval
* CI checks and a cleaner deployment workflow

## Author

**Patrik Engelbrecht**
Computer Engineering MSc student at BME
Specialization: Data Science and Artificial Intelligence

