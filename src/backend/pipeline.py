"""Main RAG pipeline orchestrator."""

from dataclasses import dataclass
from typing import Optional
from tqdm import tqdm

from config import Config
from ingestion import TranscriptIngester, TranscriptChunk
from embeddings import EmbeddingsGenerator
from vector_db import SupabaseVectorDB
from retrieval import RetrieverEngine, RetrievalResult
from synthesis import SynthesisEngine, SynthesisResponse
from conversation import ConversationManager, ConversationTurn
from query_expansion import QueryExpander


@dataclass
class RAGPipelineConfig:
    """Configuration for RAG pipeline."""

    use_sample_data: bool = True
    batch_size: int = 100
    skip_ingestion: bool = False
    clear_db_on_start: bool = False


@dataclass
class RAGResponse:
    """Complete RAG pipeline response."""

    query: str
    answer: str
    sources: list[str]
    retrieved_chunks: list[RetrievalResult]
    confidence: float
    session_id: str

    def to_dict(self) -> dict:
        """Convert to dictionary."""
        return {
            "query": self.query,
            "answer": self.answer,
            "sources": self.sources,
            "retrieved_chunks": [chunk.to_dict() for chunk in self.retrieved_chunks],
            "confidence": self.confidence,
            "session_id": self.session_id,
        }


class RAGPipeline:
    """End-to-end RAG pipeline."""

    def __init__(
        self,
        config: Optional[RAGPipelineConfig] = None,
    ):
        """Initialize RAG pipeline."""
        self.config = config or RAGPipelineConfig()

        # Initialize components
        self.embeddings_gen = EmbeddingsGenerator()
        self.vector_db = SupabaseVectorDB()
        self.retriever = RetrieverEngine(
            embeddings_gen=self.embeddings_gen,
            vector_db=self.vector_db,
        )
        self.synthesis_engine = SynthesisEngine()
        self.ingester = TranscriptIngester()

        # Conversation manager (will be created per session)
        self.current_session: Optional[ConversationManager] = None

    def _validate_config(self) -> None:
        """Validate configuration."""
        Config.validate()

    def ingest_transcripts(self, use_sample: bool = True) -> dict:
        """Ingest transcripts into vector database with resilient error handling."""
        print("Starting transcript ingestion...")

        if self.config.clear_db_on_start:
            print("Clearing existing embeddings...")
            self.vector_db.clear_all_embeddings()

        data_dir = Config.get_data_dir(use_sample=use_sample)
        if not data_dir.exists():
            raise ValueError(f"Data directory not found: {data_dir}")

        print(f"\n📁 Using data directory: {data_dir}")
        total_chunks = 0
        total_embeddings_generated = 0
        batch_num = 0
        files_processed = set()
        failed_batches = []

        try:
            for batch in self.ingester.ingest_batch(data_dir, batch_size=self.config.batch_size):
                batch_num += 1
                try:
                    # Generate embeddings for batch with retry logic
                    chunk_contents = [chunk.content for chunk in batch]
                    
                    max_embedding_retries = 3
                    embeddings = None
                    for embed_attempt in range(max_embedding_retries):
                        try:
                            embeddings = self.embeddings_gen.generate_embeddings_batch_api(chunk_contents)
                            break
                        except Exception as embed_error:
                            if embed_attempt < max_embedding_retries - 1:
                                import time
                                wait_time = 5 * (2 ** embed_attempt)
                                print(f"⚠️  Embedding error on attempt {embed_attempt + 1}: {type(embed_error).__name__}")
                                print(f"   Waiting {wait_time}s before retry...")
                                time.sleep(wait_time)
                            else:
                                print(f"❌ Failed to generate embeddings after {max_embedding_retries} attempts")
                                raise
                    
                    if embeddings is None:
                        raise RuntimeError("Embeddings generation returned None")

                    # Prepare data for insertion
                    embeddings_data = []
                    source_files_in_batch = set()
                    for chunk, embedding in zip(batch, embeddings):
                        embeddings_data.append(
                            {
                                "content": chunk.content,
                                "embedding": embedding,
                                "chunk_index": chunk.chunk_index,
                                "metadata": chunk.to_dict()["metadata"],
                            }
                        )
                        source_files_in_batch.add(chunk.source_file)
                        files_processed.add(chunk.source_file)

                    # Insert into database
                    result = self.vector_db.insert_embeddings(embeddings_data)
                    total_chunks += len(batch)
                    total_embeddings_generated += len(embeddings)

                    print(
                        f"[Batch {batch_num}] ✅ Inserted {len(batch)} chunks from {len(source_files_in_batch)} files. Total: {total_chunks} chunks, {total_embeddings_generated} embeddings"
                    )
                    
                except Exception as batch_error:
                    print(f"[Batch {batch_num}] ❌ Error: {type(batch_error).__name__}: {str(batch_error)[:100]}")
                    failed_batches.append({
                        "batch_num": batch_num,
                        "error": str(batch_error),
                        "files": list(source_files_in_batch) if 'source_files_in_batch' in locals() else []
                    })
                    # Continue with next batch instead of stopping completely
                    print(f"   Continuing with next batch...")

        except Exception as e:
            print(f"❌ Error during ingestion: {e}")
            import traceback
            traceback.print_exc()

        print(f"\n✅ Ingestion summary:")
        print(f"   Total chunks processed: {total_chunks}")
        print(f"   Total embeddings generated: {total_embeddings_generated}")
        print(f"   Files processed: {sorted(files_processed)}")
        print(f"   Failed batches: {len(failed_batches)}")
        
        if failed_batches:
            print(f"\n⚠️  Failed batches:")
            for failed in failed_batches:
                print(f"   - Batch {failed['batch_num']}: {failed['error'][:80]}")
        
        return {
            "total_chunks": total_chunks,
            "total_embeddings": total_embeddings_generated,
            "files_processed": sorted(list(files_processed)),
            "failed_batches": len(failed_batches),
            "status": "partial_success" if failed_batches else "success",
        }

    def start_session(self, session_id: Optional[str] = None) -> str:
        """Start a new conversation session."""
        self.current_session = ConversationManager(
            session_id=session_id,
            vector_db=self.vector_db,
        )
        return self.current_session.session_id

    def query(
        self,
        query: str,
        session_id: Optional[str] = None,
        num_results: int = Config.NUM_RETRIEVAL_RESULTS,
        use_streaming: bool = False,
    ) -> RAGResponse:
        """Process a query through the full RAG pipeline."""
        # Ensure we have a session
        if session_id and (not self.current_session or self.current_session.session_id != session_id):
            self.current_session = ConversationManager(session_id=session_id, vector_db=self.vector_db)
        elif not self.current_session:
            self.start_session()

        # Store user query in conversation
        self.current_session.add_turn("user", query)

        # Retrieve relevant chunks
        conversation_context = self.current_session.get_context_for_retrieval()
        retrieved_chunks = self.retriever.retrieve_for_conversation(
            query=query,
            conversation_context=conversation_context,
            k=num_results,
        )

        # Rerank results for better quality
        retrieved_chunks = self.retriever.rerank_results(retrieved_chunks, query)

        # Format context for synthesis
        context = self.retriever.format_results_for_context(retrieved_chunks)

        # Check if we have sufficient context
        # Note: format_results_for_context returns "No relevant context found." when results are empty
        # So check for both empty list AND that specific message
        has_no_context = (
            not retrieved_chunks or 
            not context or 
            context.strip() == "" or
            "No relevant context found" in context
        )
        
        if has_no_context:
            # No context found - return a helpful message
            print(f"DEBUG: No context found. retrieved_chunks: {len(retrieved_chunks) if retrieved_chunks else 0}, context length: {len(context) if context else 0}, has_no_context: True")
            synthesis_response = SynthesisResponse(
                answer="I don't have relevant information in the interviews to answer this question. Try asking about topics covered in the interviews, such as product management, growth strategy, hiring, leadership, or startup insights.",
                sources=[],
                confidence=0.0,
                tokens_used=None,
            )
            # IMPORTANT: Clear retrieved_chunks to ensure no sources are shown
            retrieved_chunks = []
        else:
            # Generate response with available context
            history = self.current_session.get_history(last_n=10)
            synthesis_response = self.synthesis_engine.synthesize(
                query=query,
                context=context,
                conversation_history=history,
                retrieved_chunks=retrieved_chunks,  # Pass chunks for confidence calculation
            )

        # If synthesis determined it lacks sufficient information, ensure no sources/chunks are returned
        try:
            answer_lower = (synthesis_response.answer or "").lower()
        except Exception:
            answer_lower = ""

        if synthesis_response.confidence == 0.0 or (
            "i don't have" in answer_lower
            or "i do not have" in answer_lower
            or "i don't have sufficient" in answer_lower
            or "no relevant context" in answer_lower
            or "no relevant information" in answer_lower
            or "i don't have this information" in answer_lower
        ):
            synthesis_response.sources = []
            retrieved_chunks = []

        # Store assistant response in conversation
        self.current_session.add_turn(
            "assistant",
            synthesis_response.answer,
            metadata={
                "confidence": synthesis_response.confidence,
                "sources": synthesis_response.sources,
            },
        )

        # Check if we should summarize
        if self.current_session.should_summarize():
            print("Conversation growing long, considering summarization...")

        return RAGResponse(
            query=query,
            answer=synthesis_response.answer,
            sources=synthesis_response.sources,
            retrieved_chunks=retrieved_chunks,
            confidence=synthesis_response.confidence,
            session_id=self.current_session.session_id,
        )

    def query_streaming(
        self,
        query: str,
        session_id: Optional[str] = None,
        num_results: int = Config.NUM_RETRIEVAL_RESULTS,
    ) -> tuple[list[RetrievalResult], str]:
        """Process a query with streaming response."""
        # Ensure we have a session
        if session_id and (not self.current_session or self.current_session.session_id != session_id):
            self.current_session = ConversationManager(session_id=session_id, vector_db=self.vector_db)
        elif not self.current_session:
            self.start_session()

        # Store user query
        self.current_session.add_turn("user", query)

        # Retrieve relevant chunks
        conversation_context = self.current_session.get_context_for_retrieval()
        retrieved_chunks = self.retriever.retrieve_for_conversation(
            query=query,
            conversation_context=conversation_context,
            k=num_results,
        )

        # Format context
        context = self.retriever.format_results_for_context(retrieved_chunks)

        # Get history
        history = self.current_session.get_history(last_n=10)

        # Stream synthesis
        full_response = ""
        for chunk in self.synthesis_engine.synthesize_streaming(
            query=query,
            context=context,
            conversation_history=history,
        ):
            full_response += chunk
            yield chunk

        # Store full response in conversation
        self.current_session.add_turn("assistant", full_response)

        return retrieved_chunks

    def get_session_history(self, session_id: Optional[str] = None) -> list[dict]:
        """Get conversation history for a session."""
        if session_id and (not self.current_session or self.current_session.session_id != session_id):
            session = ConversationManager(session_id=session_id, vector_db=self.vector_db)
            return session.get_history()

        if not self.current_session:
            return []

        return self.current_session.get_history()

    def end_session(self, session_id: Optional[str] = None) -> dict:
        """End the current session."""
        if session_id and (not self.current_session or self.current_session.session_id != session_id):
            session = ConversationManager(session_id=session_id, vector_db=self.vector_db)
            export_data = session.export_for_analysis()
        elif self.current_session:
            export_data = self.current_session.export_for_analysis()
        else:
            export_data = {}

        self.current_session = None
        return export_data

    def get_embeddings_count(self) -> int:
        """Get total number of embeddings in database."""
        return self.vector_db.get_embedding_count()

    def get_ingested_interviews(self) -> list[str]:
        """Get list of interviews that have been ingested."""
        return self.vector_db.get_ingested_speakers()

    def get_available_interviews(self) -> list[str]:
        """Get list of all available interview files in data directory."""
        data_dir = Config.get_data_dir(use_sample=False)
        if not data_dir.exists():
            print(f"WARNING: Data directory not found: {data_dir}")
            return []
        files = sorted(data_dir.glob("*.txt"))
        result = [f.stem for f in files]
        print(f"DEBUG: Found {len(result)} available interview files from filesystem")
        return result

    def get_interviews_status(self) -> dict:
        """Get status of all interviews: available and ingested."""
        available = self.get_available_interviews()
        ingested = self.get_ingested_interviews()
        
        not_ingested = list(set(available) - set(ingested))
        
        print(f"DEBUG: Available: {available}")
        print(f"DEBUG: Ingested: {ingested}")
        print(f"DEBUG: Not ingested: {not_ingested}")
        
        return {
            "available": available,
            "ingested": ingested,
            "total_available": len(available),
            "total_ingested": len(ingested),
            "not_ingested": not_ingested,
        }
