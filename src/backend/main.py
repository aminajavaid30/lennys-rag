"""Main entry point for Lenny's RAG pipeline."""

import sys
import time
from pathlib import Path
from typing import Optional

from config import Config
from pipeline import RAGPipeline, RAGPipelineConfig
from utils import RAGLogger, ResponseFormatter, MetricsTracker, InterviewIndexer
from validation import InputValidator


def setup_pipeline(use_sample: bool = True, clear_db: bool = False) -> RAGPipeline:
    """Initialize and setup the RAG pipeline."""
    config = RAGPipelineConfig(
        use_sample_data=use_sample,
        clear_db_on_start=clear_db,
    )
    return RAGPipeline(config=config)


def run_interactive_session():
    """Run interactive RAG session."""
    print("🚀 Lenny's RAG Pipeline - Interactive Session")
    print("=" * 70)

    # Initialize
    try:
        Config.validate()
    except ValueError as e:
        print(f"❌ Configuration error: {e}")
        print("\nPlease set the following environment variables:")
        print("  - OPENAI_API_KEY")
        print("  - SUPABASE_URL")
        print("  - SUPABASE_KEY")
        return

    # Setup pipeline
    print("\n📚 Initializing RAG pipeline...")
    rag = setup_pipeline(use_sample=True, clear_db=False)

    # Check if DB has embeddings
    embedding_count = rag.get_embeddings_count()
    if embedding_count == 0:
        print("\n⚠️  No embeddings found in database.")
        print("Run 'ingest' command to ingest transcripts first.")
        print("\nExample usage:")
        print("  python -c \"from main import *; ingest_transcripts()\"")
        return
    else:
        print(f"✅ Found {embedding_count} embeddings in database")

    # Show available interviews
    indexer = InterviewIndexer(Config.get_data_dir(use_sample=True))
    print(f"\n📖 {indexer.print_index_summary()}")

    # Start session
    logger = MetricsTracker()
    session_id = rag.start_session()
    print(f"\n📝 Started session: {session_id}")
    print("\nReady for queries! Type 'exit' to quit.\n")

    try:
        while True:
            query = input("You: ").strip()

            if query.lower() in ["exit", "quit", "bye"]:
                print("👋 Goodbye!")
                break

            if not query:
                continue

            # Validate query
            validation = InputValidator.validate_query(query)
            if not validation.is_valid:
                print(f"⚠️  Invalid query: {validation.error_message}")
                continue

            # Process query
            print("\n🔍 Searching...", end="", flush=True)
            start_time = time.time()

            try:
                response = rag.query(validation.sanitized_value, session_id=session_id)
                elapsed = time.time() - start_time

                print(f" (took {elapsed:.2f}s)\n")

                # Display response
                formatter = ResponseFormatter()
                print(formatter.format_for_display(response.to_dict()))

                logger.record_query(
                    retrieval_time=elapsed * 0.3,
                    synthesis_time=elapsed * 0.7,
                    chunks_count=len(response.retrieved_chunks),
                )

            except Exception as e:
                print(f"\n❌ Error processing query: {e}")

    except KeyboardInterrupt:
        print("\n\n👋 Session interrupted")


def ingest_transcripts(use_sample: bool = True):
    """Ingest transcripts into the vector database."""
    print("🚀 Starting Transcript Ingestion")
    print("=" * 70)

    try:
        Config.validate()
    except ValueError as e:
        print(f"❌ Configuration error: {e}")
        return

    rag = setup_pipeline(use_sample=use_sample, clear_db=True)

    print(f"\n📚 Using {'sample' if use_sample else 'full'} data directory")
    data_dir = Config.get_data_dir(use_sample=use_sample)
    print(f"📂 Data directory: {data_dir}")

    try:
        result = rag.ingest_transcripts(use_sample=use_sample)
        print(f"\n✅ Ingestion complete!")
        print(f"   Total chunks: {result['total_chunks']}")
        print(f"   Total embeddings: {result['total_embeddings']}")
    except Exception as e:
        print(f"❌ Ingestion failed: {e}")
        raise


def query_once(query: str, use_sample: bool = True):
    """Process a single query."""
    print(f"Query: {query}")
    print("=" * 70)

    try:
        Config.validate()
    except ValueError as e:
        print(f"❌ Configuration error: {e}")
        return

    rag = setup_pipeline(use_sample=use_sample)

    # Check embeddings
    embedding_count = rag.get_embeddings_count()
    if embedding_count == 0:
        print("❌ No embeddings in database. Run ingestion first.")
        return

    print(f"📊 Found {embedding_count} embeddings\n")

    try:
        start_time = time.time()
        response = rag.query(query)
        elapsed = time.time() - start_time

        print(f"Response (took {elapsed:.2f}s):\n")
        formatter = ResponseFormatter()
        print(formatter.format_for_display(response.to_dict()))

    except Exception as e:
        print(f"❌ Error: {e}")
        raise


def list_interviews(use_sample: bool = True):
    """List available interviews."""
    print("📖 Available Interviews")
    print("=" * 70)

    data_dir = Config.get_data_dir(use_sample=use_sample)
    indexer = InterviewIndexer(data_dir)

    print(indexer.print_index_summary())

    print("\nAll speakers:")
    for i, speaker in enumerate(indexer.get_available_speakers(), 1):
        print(f"{i:3d}. {speaker}")


def debug_interviews():
    """Debug interviews status - show available vs ingested."""
    print("🔍 INTERVIEWS DEBUG")
    print("=" * 70)

    try:
        Config.validate()
    except ValueError as e:
        print(f"❌ Configuration error: {e}")
        return

    rag = setup_pipeline(use_sample=False, clear_db=False)
    
    print("\n📊 Checking interview status...\n")
    
    status = rag.get_interviews_status()
    
    print(f"📁 Available interviews: {status['total_available']}")
    for name in status['available']:
        print(f"   - {name}")
    
    print(f"\n🗄️  Ingested interviews: {status['total_ingested']}")
    for name in status['ingested']:
        print(f"   ✅ {name}")
    
    if status['not_ingested']:
        print(f"\n⏳ Not ingested: {len(status['not_ingested'])}")
        for name in status['not_ingested']:
            print(f"   - {name}")
    else:
        print("\n✅ All interviews are ingested!")
    
    print("\n" + "=" * 70)



if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser(
        description="Lenny's RAG Pipeline",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
Examples:
  python main.py ingest                          # Ingest sample transcripts
  python main.py ingest --full                   # Ingest full dataset
  python main.py query "What is product strategy?" # Single query
  python main.py interactive                     # Interactive session
  python main.py list                            # List available interviews
        """,
    )

    subparsers = parser.add_subparsers(dest="command", help="Command to run")

    # Ingest command
    ingest_parser = subparsers.add_parser("ingest", help="Ingest transcripts")
    ingest_parser.add_argument(
        "--full",
        action="store_true",
        help="Use full dataset (default: use sample)",
    )

    # Query command
    query_parser = subparsers.add_parser("query", help="Run a single query")
    query_parser.add_argument("query", help="Query text")
    query_parser.add_argument(
        "--sample",
        action="store_true",
        default=True,
        help="Use sample data (default: True)",
    )

    # Interactive command
    interactive_parser = subparsers.add_parser("interactive", help="Run interactive session")

    # List command
    list_parser = subparsers.add_parser("list", help="List available interviews")
    list_parser.add_argument(
        "--full",
        action="store_true",
        help="Use full dataset (default: use sample)",
    )

    # Debug command
    debug_parser = subparsers.add_parser("debug", help="Debug interviews status")

    args = parser.parse_args()

    if args.command == "ingest":
        ingest_transcripts(use_sample=not args.full)
    elif args.command == "query":
        query_once(args.query, use_sample=args.sample)
    elif args.command == "interactive":
        run_interactive_session()
    elif args.command == "list":
        list_interviews(use_sample=not args.full)
    elif args.command == "debug":
        debug_interviews()
    else:
        run_interactive_session()  # Default to interactive
