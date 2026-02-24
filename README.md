# 📘 Differential Equations Lecture-Grounded RAG Tutor

A Retrieval-Augmented Generation (RAG) tutoring system for Differential Equations built using:

- LangChain
- ChromaDB
- Google Gemini (chat + embeddings)
- LibreTexts Differential Equations textbook

This project:

1. Crawls and indexes the LibreTexts Differential Equations course.
2. Builds a persistent Chroma vector store.
3. Uses a query refinement + retrieval pipeline.
4. Runs an interactive CLI tutor grounded in retrieved textbook excerpts.

---

# 🏗 Architecture Overview

## 1️⃣ Indexing Pipeline (Crawler + Vector Builder)

The indexing script:

- Crawls LibreTexts Differential Equations pages.
- Filters valid textbook URLs.
- Splits content into chunks.
- Embeds chunks using `gemini-embedding-001`.
- Stores vectors in a persistent Chroma collection.

Persistent storage location:

```
./chroma_diffeq/
collection = diffeq_libretexts
```

---

## 2️⃣ Retrieval Tools (`tools.py`)

### 🔎 refine_query

- Converts student input into multiple optimized retrieval queries.
- Expands ODE terminology.
- Adds method-specific keywords (separable, Laplace, IVP, etc.).
- Improves recall for textbook search.

### 📚 retrieve_diffeq

- Accepts one or multiple queries.
- Performs similarity search via Chroma.
- Deduplicates results.
- Returns:
  - Serialized excerpts (for the LLM to read)
  - Raw document artifacts (for citation tracking)

---

## 3️⃣ Agent (`agent.py`)

- Uses Gemini as the chat model.
- Implements tool-calling agent behavior.
- Workflow:
  1. Optionally calls `refine_query`
  2. Calls `retrieve_diffeq`
  3. Generates step-by-step tutoring responses
  4. Cites SOURCE URLs actually used

Retrieval is conditional (not always enforced), but strongly encouraged for content-based questions.

---

## 4️⃣ CLI Interface (`ask.py`)

Interactive command-line tutor:

```
Diffeq tutor ready. Type 'quit' to exit.

You: Solve y' = y
Tutor: ...
```

The CLI includes:

- Rich content rendering
- Source deduplication
- Clean output formatting
TODO:
- Math Formatting

---

# ⚙️ Setup Instructions

## 1️⃣ Install Dependencies

```
pip install -r requirements.txt
```

---

## 2️⃣ Create a `.env` File

Create a `.env` file in the root directory:

```
GOOGLE_API_KEY=your_api_key_here
model=gemini-1.5-pro
embedding_model=gemini-embedding-001
```

---

## 3️⃣ Build the Vector Index

Run the indexing script:

```
python src/loader.py
```

This will:

- Crawl LibreTexts
- Chunk content
- Generate embeddings
- Persist the Chroma index locally

---

## 4️⃣ Run the Tutor

```
python src/ask.py
```

---

# 🧠 How Retrieval Works

1. Student question → Agent
2. Agent may call `refine_query`
3. Refined queries → `retrieve_diffeq`
4. Top-k chunks returned
5. Agent generates grounded explanation
6. SOURCE URLs cited in output

Default retrieval size:

```
k = 8
```

This returns up to 8 unique chunks after deduplication.

---

# 📂 Project Structure

```
.
├── src/
│   ├── agent.py
│   ├── ask.py
│   ├── tools.py
│   ├── settings.py
│   └── loader.py
├── chroma_diffeq/
├── requirements.txt
└── README.md
```

---

# 🔧 Configuration

### Change embedding model

Edit in the indexing script:

```
EMBED_MODEL = "gemini-embedding-001"
```

### Change retrieval size

In `tools.py`:

```
class RetrieveInput(BaseModel):
    query: Union[str, List[str]]
    k: int = 8
```

---

# 🚀 Features

- Multi-query refinement
- Deduplicated retrieval
- Persistent Chroma index
- CLI-based tutoring
- Source citation enforcement

---

# Notes

- Retrieval is LLM-driven (not strictly enforced).
- Large `k` values may introduce noise.
- Chunk size is currently 1000 characters with 150 overlap.
- Requires a valid Google Gemini API key.

---

