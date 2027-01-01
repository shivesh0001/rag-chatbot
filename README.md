# RAG Chatbot

Simple Flask app that lets a user upload PDFs and ask questions about them using Gemini with their own API key.

## Features

- Upload PDF documents
- Extract text with PyMuPDF
- Split text into overlapping chunks
- Generate Gemini embeddings
- Store vectors in Postgres with pgvector
- Retrieve relevant chunks using cosine similarity
- Generate grounded answers with source pages
- Basic chat history stored in the database
- User enters their own Gemini API key, which is encrypted in Postgres and can be changed later

## Setup

### 1. Create a Postgres database

Create a Postgres database that supports the `pgvector` extension. Neon works well, but any Postgres setup with `pgvector` available should work. The app creates its required tables and indexes on startup.

### 2. Create `.env`

```text
DATABASE_URL=your_postgres_connection_string
API_KEY_ENCRYPTION_SECRET=choose_a_long_random_string
```

### 3. Install dependencies

```bash
python -m venv venv
venv\Scripts\activate
pip install -r requirements.txt
```

### 4. Run the app

```bash
python app.py
```

Open:

```text
http://127.0.0.1:5000
```

Enter and save a Gemini API key in the app, upload one or more PDFs, then ask questions. PDFs are processed sequentially, and the upload status reports which files succeeded or failed.

## Main decisions

- Used Gemini because the assignment supports BYOK and Gemini has a free tier.
- Used Postgres plus pgvector for vector storage and retrieval.
- Used 768-dimensional embeddings so pgvector indexing stays simple.
- Used 300-word chunks with 50-word overlap to keep enough context without making chunks too large.
- Used HNSW index with cosine distance for simple approximate vector search.

## What does not work yet

- No user accounts; documents and chats share the same database.
- Only PDFs are supported.
- Pdfs with images are not supported yet as there is no OCR support yet.
- very basic frontend as its a mvp.
- Basic 2 step rag , Not an agentic/hybrid rag architechture.
- No reranker,retrieval uses embedding similarity only.
- Large PDFs or large upload batches may take time because files are processed sequentially and embeddings are generated during upload.

## AI tools used

I used GitHub Copilot for code review, debugging, and implementation help. I reviewed and tested the changes myself.

## Template / starter

No external template or starter repository was used.
