"""Example usage and testing of the RAG pipeline."""

import sys
from pathlib import Path

# Add backend to path for imports
sys.path.insert(0, str(Path(__file__).parent / "src" / "backend"))

from config import Config
from pipeline import RAGPipeline, RAGPipelineConfig
from ingestion import TranscriptIngester
from utils import ResponseFormatter, InterviewIndexer


def example_list_interviews():
    """Example: List available interviews."""
    print("\n" + "=" * 70)
    print("EXAMPLE 1: List Available Interviews")
    print("=" * 70)

    indexer = InterviewIndexer(Config.get_data_dir(use_sample=True))
    print(indexer.print_index_summary())


def example_ingestion():
    """Example: Ingest transcripts."""
    print("\n" + "=" * 70)
    print("EXAMPLE 2: Ingest Transcripts")
    print("=" * 70)

    ingester = TranscriptIngester()
    data_dir = Config.get_data_dir(use_sample=True)

    print(f"Ingesting from: {data_dir}")
    print("\nFirst 3 chunks:")

    count = 0
    for chunk in ingester.ingest_directory(data_dir, use_progress=False):
        if count < 3:
            print(f"\nChunk {chunk.chunk_index}:")
            print(f"  Speaker: {chunk.speaker}")
            print(f"  Timestamp: {chunk.timestamp}")
            print(f"  Tokens: {chunk.token_count}")
            print(f"  Preview: {chunk.content[:100]}...")
            count += 1
        else:
            break


def example_full_pipeline():
    """Example: Full RAG pipeline."""
    print("\n" + "=" * 70)
    print("EXAMPLE 3: Full RAG Pipeline")
    print("=" * 70)

    print("\n1. Initialize RAG pipeline...")
    config = RAGPipelineConfig(use_sample_data=True)
    rag = RAGPipeline(config=config)

    print("2. Check embeddings in database...")
    count = rag.get_embeddings_count()
    print(f"   Embeddings in DB: {count}")

    if count == 0:
        print("\n   ⚠️  No embeddings found!")
        print("   Run: python src/backend/main.py ingest")
        return

    print("\n3. Start conversation session...")
    session_id = rag.start_session()
    print(f"   Session ID: {session_id}")

    print("\n4. Process query...")
    query = "What is product strategy?"
    print(f"   Query: {query}")

    try:
        response = rag.query(query, session_id=session_id)

        print(f"\n5. Response generated!")
        print(f"   Confidence: {response.confidence:.2%}")
        print(f"   Sources retrieved: {len(response.retrieved_chunks)}")

        formatter = ResponseFormatter()
        print("\n" + formatter.format_for_display(response.to_dict()))

        print("\n6. View conversation history...")
        history = rag.get_session_history(session_id=session_id)
        print(f"   Total turns: {len(history)}")
        for i, turn in enumerate(history, 1):
            content_preview = turn["content"][:50] + "..."
            print(f"   {i}. {turn['role'].upper()}: {content_preview}")

    except Exception as e:
        print(f"❌ Error: {e}")
        print("\nMake sure:")
        print("1. Environment variables are set (.env file)")
        print("2. Supabase is configured (SUPABASE_SETUP.md)")
        print("3. Embeddings have been ingested")


def example_multi_turn():
    """Example: Multi-turn conversation."""
    print("\n" + "=" * 70)
    print("EXAMPLE 4: Multi-Turn Conversation")
    print("=" * 70)

    try:
        config = RAGPipelineConfig(use_sample_data=True)
        rag = RAGPipeline(config=config)

        if rag.get_embeddings_count() == 0:
            print("❌ No embeddings in database")
            return

        session_id = rag.start_session()
        print(f"Session: {session_id}\n")

        queries = [
            "What are the key challenges in building AI products?",
            "How should teams organize around AI?",
            "Tell me more about the organizational structure.",
        ]

        for i, query in enumerate(queries, 1):
            print(f"\n{i}. Query: {query}")
            print("-" * 50)

            try:
                response = rag.query(query, session_id=session_id)
                print(f"   Answer: {response.answer[:200]}...")
                print(f"   Confidence: {response.confidence:.2%}")
            except Exception as e:
                print(f"   Error: {e}")

        print(f"\n\nConversation Summary:")
        history = rag.get_session_history(session_id=session_id)
        print(f"Total turns: {len(history)}")
        print(f"Total exchanges: {len([t for t in history if t['role'] == 'user'])}")

    except Exception as e:
        print(f"❌ Error: {e}")


def example_streaming():
    """Example: Streaming response."""
    print("\n" + "=" * 70)
    print("EXAMPLE 5: Streaming Response")
    print("=" * 70)

    try:
        config = RAGPipelineConfig(use_sample_data=True)
        rag = RAGPipeline(config=config)

        if rag.get_embeddings_count() == 0:
            print("❌ No embeddings in database")
            return

        session_id = rag.start_session()
        query = "What makes a great product leader?"

        print(f"Query: {query}\n")
        print("Streaming response:\n")

        for chunk in rag.query_streaming(query, session_id=session_id):
            print(chunk, end="", flush=True)

        print("\n")

    except Exception as e:
        print(f"❌ Error: {e}")


def print_config():
    """Print current configuration."""
    print("\n" + "=" * 70)
    print("Current Configuration")
    print("=" * 70)

    print(f"\nAPI Configuration:")
    print(f"  OpenAI Model: {Config.LLM_MODEL}")
    print(f"  Embedding Model: {Config.EMBEDDING_MODEL}")

    print(f"\nChunking Configuration:")
    print(f"  Chunk Size: {Config.CHUNK_SIZE} tokens")
    print(f"  Chunk Overlap: {Config.CHUNK_OVERLAP} tokens")
    print(f"  Min Chunk Size: {Config.MIN_CHUNK_SIZE} tokens")

    print(f"\nRetrieval Configuration:")
    print(f"  Results to retrieve: {Config.NUM_RETRIEVAL_RESULTS}")
    print(f"  Similarity threshold: {Config.RETRIEVAL_THRESHOLD}")

    print(f"\nLLM Configuration:")
    print(f"  Temperature: {Config.LLM_TEMPERATURE}")
    print(f"  Max tokens: {Config.LLM_MAX_TOKENS}")

    print(f"\nData Paths:")
    print(f"  Sample data: {Config.DATA_SAMPLE_DIR}")
    print(f"  Full data: {Config.DATA_DIR}")
    print(f"  Cache dir: {Config.EMBEDDINGS_CACHE_DIR}")


if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser(description="RAG Pipeline Examples")
    parser.add_argument(
        "example",
        nargs="?",
        choices=["list", "ingest", "pipeline", "multi", "stream", "config", "all"],
        default="config",
        help="Example to run",
    )

    args = parser.parse_args()

    if args.example in ["list", "all"]:
        example_list_interviews()
    if args.example in ["ingest", "all"]:
        example_ingestion()
    if args.example in ["pipeline", "all"]:
        example_full_pipeline()
    if args.example in ["multi", "all"]:
        example_multi_turn()
    if args.example in ["stream", "all"]:
        example_streaming()
    if args.example in ["config", "all"]:
        print_config()

    print("\n" + "=" * 70)
    print("Examples complete!")
    print("=" * 70)
