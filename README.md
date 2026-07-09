# Knowledge API

A clean, production-ready backend for a Retrieval-Augmented Generation (RAG) pipeline. Built with FastAPI, this API allows you to ingest content from websites, direct text, and Markdown files, chunk them semantically, and perform vector searches with optional cross-encoder reranking and LLM answer generation.

## Features

- **Multi-Source Ingestion**: Crawl websites (via Crawl4AI), upload Markdown files, or send direct text payloads.
- **Semantic Chunking**: Intelligently splits documents by headings, paragraphs, and sentences, preserving context.
- **Local Embeddings**: Generates embeddings locally using `BAAI/bge-small-en-v1.5` (via `sentence-transformers`).
- **Vector Storage**: Integrates with Weaviate Cloud for fast near-vector searches.
- **Optional Reranking**: Re-scores search results using a local `BAAI/bge-reranker-base` cross-encoder for superior precision.
- **Optional LLM Answers**: Connects to a local Ollama instance to generate grounded answers with source citations.

## Architecture

1. **Ingest**: Content is normalized into a `Document` model.
2. **Chunk**: Documents are split into overlapping `Chunk` objects.
3. **Embed**: Chunks are vectorized locally.
4. **Store**: Vectors and metadata are stored in Weaviate.
5. **Retrieve**: Queries are embedded, searched in Weaviate, optionally reranked, and optionally sent to an LLM.

## Setup

### 1. Prerequisites
- Python 3.10+
- A [Weaviate Cloud](https://weaviate.io/) cluster and API Key.
- (Optional) [Ollama](https://ollama.com/) installed locally for LLM answer generation.

### 2. Installation
Clone the repository and set up a virtual environment:

```bash
git clone https://github.com/yourusername/knowledge-api.git
cd knowledge-api
python -m venv venv

# Activate venv (Windows)
.\venv\Scripts\activate
# Activate venv (Mac/Linux)
source venv/bin/activate

pip install -r requirements.txt
```

### 3. Configuration
Copy the environment template and fill in your Weaviate credentials:
```bash
cp .env.example .env
```
Ensure `WEAVIATE_URL` and `WEAVIATE_API_KEY` are set in your `.env` file.

### 4. Running the Server
Start the FastAPI application:
```bash
uvicorn main:app --reload --port 8000
```
Visit `http://localhost:8000/docs` in your browser to interact with the API via the Swagger UI.

## Endpoints

- `POST /ingest/website` - Crawl and ingest a website.
- `POST /ingest/document` - Ingest direct structured text.
- `POST /ingest/markdown` - Upload and ingest a `.md` file.
- `POST /query` - Search the knowledge base (optional `rerank` and `generate_answer` flags).
- `GET /documents` - List all ingested documents.
- `DELETE /documents/{id}` - Delete a document and its chunks.

## License

This project is licensed under the **GNU Affero General Public License v3.0 (AGPLv3)**. See the `LICENSE` file for details.
