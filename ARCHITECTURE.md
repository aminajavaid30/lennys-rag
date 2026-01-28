# Lenny's RAG Pipeline - Architecture & Usage Guide

## System Overview

This is a complete end-to-end Retrieval-Augmented Generation (RAG) pipeline built from scratch in Python. It processes interview transcripts, generates embeddings, stores them in Supabase, and answers queries by retrieving relevant context and synthesizing responses with GPT-4.

### Architecture Diagram

```
┌─────────────────────────────────────────────────────────────────┐
│                     RAG Pipeline Components                     │
├─────────────────────────────────────────────────────────────────┤
│                                                                 │
│  ┌──────────────┐      ┌──────────────┐    ┌──────────────┐   │
│  │  Ingestion   │──▶   │  Embeddings  │───▶│  Supabase    │   │
│  │  - Chunking  │      │  - OpenAI    │    │  - Vector DB │   │
│  │  - Parsing   │      │  - Caching   │    │  - Storage   │   │
│  └──────────────┘      └──────────────┘    └──────────────┘   │
│                                                      ▲           │
│                                                      │           │
│                    ┌──────────────────────────────┐ │           │
│                    │   Multi-turn Conversations    │ │           │
│                    │   - History Management        │ │           │
│                    │   - Session Persistence       │ │           │
│                    └──────────────────────────────┘ │           │
│                                                      │           │
│       ┌─────────────────┐      ┌──────────────────┐│           │
│       │   Retrieval     │      │  Synthesis       ││           │
│       │   - Query Embed │◀─────│  - Context Build ◀┘           │
│       │   - Similarity  │      │  - LLM Response  │            │
│       │   - Reranking   │      │  - Streaming     │            │
│       └─────────────────┘      └──────────────────┘            │
│                                                                 │
└─────────────────────────────────────────────────────────────────┘
```

## Module Structure

### Core Modules

1. **config.py** - Central configuration management
   - API keys and credentials
   - Model parameters (embedding, LLM)
   - Chunking and retrieval settings
   - Paths and data directories

2. **ingestion.py** - Transcript processing
   - Smart chunking by speaker segments
   - Token counting and overlap
   - Batch processing
   - Speaker context preservation

3. **embeddings.py** - Embedding generation
   - OpenAI embeddings API integration
   - Batch processing support
   - Local caching (MD5 hash-based)
   - Error handling and retries

4. **vector_db.py** - Supabase integration
   - pgvector similarity search
   - Metadata storage and retrieval
   - Conversation persistence
   - Session management

5. **retrieval.py** - Query retrieval
   - Similarity search
   - Result reranking
   - Context-aware retrieval
   - Multi-document synthesis

6. **synthesis.py** - LLM response generation
   - GPT-4 integration
   - System prompt engineering
   - Streaming support
   - Confidence scoring

7. **conversation.py** - Multi-turn management
   - Session management
   - History persistence
   - Context building
   - Summary generation

8. **pipeline.py** - Orchestration
   - Unified RAG workflow
   - End-to-end query processing
   - Session lifecycle
   - Batch ingestion

9. **utils.py** - Utilities
   - Logging and metrics
   - Response formatting
   - Context building
   - Interview indexing

10. **main.py** - CLI interface
    - Interactive sessions
    - Batch ingestion
    - Single query processing
    - Interview listing

## Key Features

### 1. Smart Chunking Strategy

The ingestion module uses speaker-segment based chunking:

```
Input: Interview transcript with speaker segments
Output: Semantically coherent chunks preserving speaker context

Example:
- Chunk preserves: Speaker name, timestamp, content boundaries
- Token count: ~512 tokens (configurable)
- Overlap: ~100 tokens for context continuity
- Minimum size: 50 tokens to skip tiny segments
```

### 2. Multi-Turn Conversation Management

Conversations maintain:
- Full history persistence in Supabase
- Context windows for LLM (last 10 turns)
- Automatic summarization when conversations grow long
- Session isolation for concurrent users

### 3. Intelligent Retrieval

Retrieval includes:
- Query embedding generation
- Pgvector similarity search (cosine distance)
- Multi-document reranking
- Speaker uniqueness weighting
- Context-aware query enhancement

### 4. Response Synthesis

Synthesis generates responses with:
- System prompt engineering for interview expertise
- Context integration with citations
- Streaming support for real-time UX
- Confidence scoring
- Source tracking

### 5. Caching & Performance

- Embedding cache (MD5-based)
- Batch API calls for embeddings
- pgvector indexes for fast search
- Conversation history pagination
- Token counting optimizations

## Usage

### Setup

1. **Install dependencies**:
   ```bash
   pip install -r requirements.txt
   ```

2. **Configure environment** (see SUPABASE_SETUP.md):
   ```bash
   # Create .env file
   OPENAI_API_KEY=your-key
   SUPABASE_URL=your-url
   SUPABASE_KEY=your-key
   ```

3. **Setup Supabase** (follow SUPABASE_SETUP.md):
   - Create tables
   - Enable pgvector
   - Create RPC functions

### Ingestion

```bash
# Ingest sample data (5 files)
python src/backend/main.py ingest

# Ingest full dataset
python src/backend/main.py ingest --full
```

### Interactive Session

```bash
# Start interactive conversation
python src/backend/main.py interactive

# Example queries:
# "What are the key differences in building AI products?"
# "How should leaders approach AI in their organizations?"
# "Tell me about product strategy"
```

### Single Query

```bash
python src/backend/main.py query "What is product strategy?"
```

### List Interviews

```bash
python src/backend/main.py list
python src/backend/main.py list --full
```

### Programmatic Usage

```python
from src.backend.pipeline import RAGPipeline

# Initialize
rag = RAGPipeline()

# Start session
session_id = rag.start_session()

# Query
response = rag.query("Tell me about AI products")

# Get response
print(response.answer)
print(response.sources)
print(response.confidence)

# Stream response
for chunk in rag.query_streaming("Another question..."):
    print(chunk, end="", flush=True)

# End session
history = rag.end_session()
```

## Configuration Options

Edit `config.py` to adjust:

```python
# Embedding settings
EMBEDDING_MODEL = "text-embedding-3-small"  # or text-embedding-3-large
EMBEDDING_DIMENSION = 1536

# Chunking
CHUNK_SIZE = 512  # tokens
CHUNK_OVERLAP = 100  # tokens
MIN_CHUNK_SIZE = 50  # minimum tokens

# Retrieval
NUM_RETRIEVAL_RESULTS = 5  # chunks to retrieve
RETRIEVAL_THRESHOLD = 0.5  # similarity threshold

# LLM
LLM_MODEL = "gpt-4-turbo-preview"
LLM_TEMPERATURE = 0.7
LLM_MAX_TOKENS = 2048

# Conversation
MAX_CONVERSATION_HISTORY = 20
CONVERSATION_SUMMARY_THRESHOLD = 10
```

## Performance Metrics

Typical performance on sample data:

```
Ingestion:
- 5 files → ~500 chunks
- Embedding generation: ~2-3 minutes
- Database storage: ~3MB

Query Performance:
- Retrieval: 200-500ms (5 results)
- Synthesis: 2-5 seconds (GPT-4)
- Total latency: ~2.5-6 seconds

Memory:
- Base pipeline: ~200MB
- Per concurrent session: ~50MB
```

## Troubleshooting

### "No embeddings found in database"
- Run: `python src/backend/main.py ingest`
- Verify Supabase tables exist (see SUPABASE_SETUP.md)

### "OPENAI_API_KEY not set"
- Set environment variable or .env file
- Verify key is valid and has API access

### "Connection to Supabase failed"
- Check SUPABASE_URL and SUPABASE_KEY
- Verify project is active in Supabase dashboard
- Check internet connectivity

### Slow queries
- Check pgvector index on embeddings table
- Verify Supabase query performance in dashboard
- Consider reducing NUM_RETRIEVAL_RESULTS

### High token usage
- Reduce CHUNK_SIZE for smaller embeddings context
- Lower LLM_MAX_TOKENS for shorter responses
- Use streaming to stop generation early

## Advanced Usage

### Custom Chunking Strategy

Modify `ingestion.py`'s `_chunk_by_speaker_segments()` method to implement different chunking (semantic, sliding window, etc.)

### Custom LLM

Replace OpenAI in `synthesis.py` with:
- Claude (Anthropic)
- LLaMA (via Replicate)
- Local models (Ollama)

### Custom Retrieval Scoring

Modify `retrieval.py`'s `rerank_results()` to implement:
- MMR (Maximal Marginal Relevance)
- ColBERT reranking
- Domain-specific scoring

### Vector DB Migration

Switch to alternative vector DBs:
- Pinecone
- Weaviate
- Milvus
- LanceDB

## Security Considerations

1. **API Keys**: Keep .env file private, never commit to git
2. **Supabase RLS**: Configure Row-Level Security for production
3. **Rate Limiting**: Implement rate limiting for API endpoints
4. **Input Validation**: Validate all user queries
5. **Cost Controls**: Set OpenAI API limits in organization settings

## Next Steps

1. Optimize chunking for your domain
2. Add domain-specific system prompts
3. Implement user authentication
4. Add API endpoint for web integration
5. Deploy to cloud (Vercel, Heroku, etc.)
6. Monitor performance and costs