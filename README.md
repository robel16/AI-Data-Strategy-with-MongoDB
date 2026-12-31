# AI Data Strategy with MongoDB

A MongoDB-backed AI agent built with **LangChain**, **LangGraph**, **OpenAI (`gpt-4o`)**, and **Voyage AI (`voyage-3-lite`)**. The agent combines semantic vector search over chunked documentation with full-page document lookup for summarization.

## Architecture

```mermaid
flowchart LR
    User["User Query"] --> LLM["ChatOpenAI (gpt-4o)<br/>with bound tools"]
    LLM -->|"Question answering"| QA["get_information_for_question_answering"]
    LLM -->|"Summarization"| SUM["get_page_content_for_summarization"]
    QA --> Embed["Voyage AI (voyage-3-lite)<br/>Query Embedding"]
    Embed --> VS[("MongoDB: ai_agents.chunked_docs<br/>$vectorSearch (vector_index)")]
    SUM --> Full[("MongoDB: ai_agents.full_docs<br/>find_one by title")]
```

## Features

- **Vector Search Retrieval (`get_information_for_question_answering`)**: Embeds user queries with Voyage AI (`voyage-3-lite`, `input_type="query"`) and runs a `$vectorSearch` aggregation pipeline against `ai_agents.chunked_docs` using `vector_index`.
- **Full Document Lookup (`get_page_content_for_summarization`)**: Fetches complete documentation pages by `title` from `ai_agents.full_docs`.
- **Tool-Calling LLM (`ChatOpenAI`)**: Binds both tools to `gpt-4o` with a structured `ChatPromptTemplate` and `MessagesPlaceholder`.
- **LangGraph State Ready**: Defines `GraphState` (`messages: Annotated[list, add_messages]`) for multi-turn agent workflows.

## Prerequisites

- Python `>= 3.12`
- An OpenAI API key
- A Voyage AI API key
- A MongoDB Atlas cluster with:
  - Database: `ai_agents`
  - Collections: `chunked_docs` (with vector search index `vector_index` on field `embedding`) and `full_docs`

## Setup

1. **Clone the repository**
   ```bash
   git clone https://github.com/robel16/AI-Data-Strategy-with-MongoDB.git
   cd AI-Data-Strategy-with-MongoDB
   ```

2. **Create and activate a virtual environment**
   ```bash
   python3.12 -m venv .venv
   source .venv/bin/activate
   ```

3. **Install dependencies**
   ```bash
   pip install langchain==0.3.24 langchain-openai==0.3.14 langgraph==0.3.31 \
     langgraph-checkpoint-mongodb==0.1.3 pymongo==4.11.3 voyageai==0.3.2
   ```

4. **Configure environment variables**
   ```bash
   cp .env.example .env
   ```
   Fill in `OPENAI_API_KEY`, `MONGO_URI`, and `VOYAGE_API_KEY` in `.env`, then export them into your shell (or configure your IDE to load `.env`):
   ```bash
   set -a && source .env && set +a
   ```

5. **Run**
   ```bash
   python main.py
   ```

## Project Structure

```text
.
├── main.py          # MongoDB setup, Voyage AI embeddings, LangChain tools, and agent entrypoint
├── pyproject.toml   # Project metadata and pinned dependencies
├── .env.example     # Template for required environment variables
├── .gitignore       # Excludes .env, .venv, and Python cache artifacts
└── README.md        # Project documentation
```
