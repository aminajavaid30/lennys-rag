# Lenny's RAG: Interview-Powered Knowledge System

A complete end-to-end Retrieval-Augmented Generation (RAG) system built from scratch for Lenny Rachitsky's interview transcripts. This system enables natural conversations with AI about insights from tech leaders, entrepreneurs, and product experts.

## 🎯 Quick Start

### 1. Install & Configure

```bash
# Install dependencies
pip install -r requirements.txt

# Create .env file with your API keys
echo "OPENAI_API_KEY=your-key" > .env
echo "SUPABASE_URL=your-url" >> .env
echo "SUPABASE_KEY=your-key" >> .env
```

### 2. Setup Supabase

Follow [SUPABASE_SETUP.md](SUPABASE_SETUP.md) to:
- Create necessary tables
- Enable pgvector
- Get API credentials

### 3. Ingest Data

```bash
# Ingest sample data (5 files)
python src/backend/main.py ingest

# Or ingest full dataset
python src/backend/main.py ingest --full
```

### 4. Start Querying

```bash
# Interactive conversation
python src/backend/main.py interactive

# Single query
python src/backend/main.py query "What is product strategy?"

# List available interviews
python src/backend/main.py list
```

## 📚 What's Included

### Complete RAG Stack

| Component | Purpose | Technology |
|-----------|---------|-----------|
| **Ingestion** | Parse & chunk transcripts | Custom speaker-segment chunking |
| **Embeddings** | Convert text to vectors | OpenAI embeddings API |
| **Vector DB** | Semantic similarity search | Supabase + pgvector |
| **Retrieval** | Find relevant context | Cosine similarity + reranking |
| **Synthesis** | Generate responses | GPT-4 Turbo |
| **Conversations** | Multi-turn chat | Supabase + session management |

### Key Features

✅ **Smart Chunking** - Preserves speaker context and transcript structure  
✅ **Multi-Turn Conversations** - Full conversation history and context awareness  
✅ **Streaming Responses** - Real-time response generation  
✅ **Caching** - Local embedding cache for cost savings  
✅ **Reranking** - Multi-factor result ranking for quality  
✅ **Citation Tracking** - Sources and timestamps for every response  
✅ **Modular Design** - Clean separation of concerns  
✅ **No Frameworks** - Built from scratch with minimal dependencies  

✅ **Semantic Caching** - Direct answer caching to accelerate repeat queries and reduce costs
✅ **Confidence Scoring & Fixes** - Improved confidence estimation and related bug fixes
✅ **Timeout & Reliability Fixes** - Robust ingestion and timeout handling across the pipeline
✅ **Extensive Tests & Validation** - Unit and integration tests for ingestion, retrieval, and caching

## 🏗️ Architecture

### System Components

```
Interview Transcripts
        ↓
    Ingestion (speaker-aware chunking)
        ↓
   Embeddings (OpenAI API)
        ↓
   Vector DB (Supabase pgvector)
        ↓
    ┌─────────────────┐
    │  Query Pipeline │
    ├─────────────────┤
    │ 1. Retrieval    │ → Find relevant chunks
    │ 2. Reranking    │ → Score and rank results
    │ 3. Synthesis    │ → Generate response with context
    │ 4. Store Turns  │ → Persist in conversation DB
    └─────────────────┘
        ↓
   Multi-turn Conversations
        ↓
    User with Citations
```

See [ARCHITECTURE.md](ARCHITECTURE.md) for detailed architecture.

## 📖 Module Reference

### Core Modules

- **config.py** - Configuration management and environment variables
- **ingestion.py** - Transcript parsing and intelligent chunking
- **embeddings.py** - OpenAI embeddings with local caching
- **vector_db.py** - Supabase integration and pgvector operations
- **retrieval.py** - Query retrieval and result reranking
- **synthesis.py** - LLM integration and response generation
- **conversation.py** - Multi-turn conversation management
- **pipeline.py** - Main orchestrator combining all modules
- **utils.py** - Logging, formatting, and utility functions
- **main.py** - CLI interface and entry points

See [ARCHITECTURE.md](ARCHITECTURE.md) for full module documentation.

## 🎮 Usage Examples

### Interactive Session

```bash
python src/backend/main.py interactive
```

```
You: What are the key differences in building AI products?
🔍 Searching...

Answer: Building AI products differs from traditional software...
[Sources and confidence score displayed]

You: How should we organize teams?
...
```

### Single Query

```bash
python src/backend/main.py query "Tell me about product strategy"
```

### Programmatic Usage

```python
from src.backend.pipeline import RAGPipeline

# Initialize
rag = RAGPipeline()

# Start session
session_id = rag.start_session()

# Query
response = rag.query("What makes great product leaders?")
print(response.answer)
print(response.sources)  # Citations
print(response.confidence)  # Confidence score

# Multi-turn conversation (maintains context)
response2 = rag.query("Tell me more about that", session_id=session_id)

# End session and get history
history = rag.end_session(session_id)
```

### Stream Responses

```python
for chunk in rag.query_streaming("Your question here"):
    print(chunk, end="", flush=True)
```

## ⚙️ Configuration

Edit `src/backend/config.py` to customize:

```python
# Embedding model
EMBEDDING_MODEL = "text-embedding-3-small"  # or large
EMBEDDING_DIMENSION = 1536

# Chunking
CHUNK_SIZE = 512  # tokens
CHUNK_OVERLAP = 100  # tokens

# Retrieval
NUM_RETRIEVAL_RESULTS = 5
RETRIEVAL_THRESHOLD = 0.5

# LLM
LLM_MODEL = "gpt-4-turbo-preview"
LLM_TEMPERATURE = 0.7
LLM_MAX_TOKENS = 2048

# Conversation
MAX_CONVERSATION_HISTORY = 20
```

## 📊 Performance

Typical metrics on sample data:

- **Ingestion**: ~2-3 min for 5 files (500 chunks)
- **Query latency**: 2.5-6 seconds (retrieval + synthesis)
- **Retrieval**: 200-500ms (5 results with reranking)
- **Response generation**: 2-5 seconds (GPT-4)

## 🔧 Development

### Run Examples

```bash
# List available examples
python examples.py -h

# Show current configuration
python examples.py config

# Ingest transcripts
python examples.py ingest

# Full pipeline demo
python examples.py pipeline

# Multi-turn conversation demo
python examples.py multi

# Streaming response demo
python examples.py stream
```

### Project Structure

```
src/
├── backend/
│   ├── __init__.py
│   ├── config.py           # Configuration
│   ├── ingestion.py        # Transcript processing
│   ├── embeddings.py       # Embedding generation
│   ├── vector_db.py        # Supabase integration
│   ├── retrieval.py        # Query retrieval
│   ├── synthesis.py        # LLM response generation
│   ├── conversation.py     # Multi-turn management
│   ├── pipeline.py         # Pipeline orchestration
│   ├── utils.py            # Utilities
│   └── main.py             # CLI interface
└── frontend/               # (Placeholder)
```

## 🚀 Deployment

### Local Development

```bash
python src/backend/main.py interactive
```

### Production Considerations

1. **Environment Variables**: Use secure secret management
2. **API Rate Limiting**: Implement for cost control
3. **Database**: Ensure Supabase project is properly secured
4. **Caching**: Implement distributed cache for embeddings
5. **Monitoring**: Log all queries and responses
6. **Cost Control**: Set OpenAI organization limits

## 🐛 Troubleshooting

### "No embeddings found"
Run ingestion first: `python src/backend/main.py ingest`

### "OPENAI_API_KEY not set"
Create .env file with your keys

### "Supabase connection failed"
Check SUPABASE_SETUP.md and verify credentials

### Slow queries
- Check pgvector index in Supabase
- Reduce NUM_RETRIEVAL_RESULTS
- Verify network connectivity

## 📈 Extending the System

### Custom LLM
Replace OpenAI in `synthesis.py` with Claude, LLaMA, or local models

### Alternative Vector DB
Migrate to Pinecone, Weaviate, or Milvus by updating `vector_db.py`

### Custom Chunking
Modify `ingestion.py` for semantic, sliding window, or domain-specific chunking

### Enhanced Retrieval
Implement MMR, ColBERT reranking, or fusion retrieval in `retrieval.py`

## 📝 Data Format

### Interview Transcripts

Stored as plain text with speaker-timestamp format:

```
Speaker Name (HH:MM:SS): Transcript content here...

Another Speaker (HH:MM:SS): More content...
```

Example: `data-sample/Aishwarya Naresh Reganti + Kiriti Badam.txt`

## 📦 Dependencies

Core dependencies are minimal and specified in `requirements.txt`:

- **dotenv** - Environment variable management
- **requests** - HTTP client
- **pydantic** - Data validation
- **openai** - OpenAI API client
- **supabase** - Supabase Python client
- **numpy/pandas** - Data processing
- **tqdm** - Progress bars

## 📄 License

This project uses interview transcripts from Lenny Rachitsky's platform. Ensure compliance with content licensing terms.

## 🤝 Contributing

To improve the pipeline:

1. Test changes with sample data first
2. Maintain modular design
3. Document new features
4. Update configuration if adding new parameters

## 📞 Support

- Check [ARCHITECTURE.md](ARCHITECTURE.md) for detailed technical docs
- See [SUPABASE_SETUP.md](SUPABASE_SETUP.md) for database setup
- Run `python examples.py` for usage examples
- Check `.github/copilot-instructions.md` for AI assistant guidance

## 🎓 Learning Resources

- Retrieval-Augmented Generation: https://arxiv.org/abs/2005.11401
- Vector Embeddings: https://openai.com/blog/new-models-and-developer-products-announced-at-devday/
- pgvector: https://github.com/pgvector/pgvector
- Supabase: https://supabase.com/docs

---

## Credits

[Lenny's Podcast Transcripts Archive](https://www.dropbox.com/scl/fo/yxi4s2w998p1gvtpu4193/AMdNPR8AOw0lMklwtnC0TrQ?rlkey=j06x0nipoti519e0xgm23zsn9&e=2&st=si8tbe77&dl=0) [public]

**Built with Python • LLM: configurable (default: gpt-4o-mini) • Stored in Supabase**
