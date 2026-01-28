"""Supabase vector database module."""

from typing import Optional
import json
import time
from supabase import create_client, Client

from config import Config
from validation import InputValidator


class SupabaseVectorDB:
    """Vector database interface using Supabase."""

    # Configuration for batch operations
    MAX_BATCH_SIZE = 50  # Smaller batches for reliability
    INITIAL_TIMEOUT = 120  # Increased timeout in seconds
    MAX_RETRIES = 3
    RETRY_DELAY = 2  # Seconds to wait before retry

    def __init__(
        self,
        url: Optional[str] = None,
        key: Optional[str] = None,
        embeddings_table: str = Config.EMBEDDINGS_TABLE_NAME,
        conversations_table: str = Config.CONVERSATIONS_TABLE_NAME,
    ):
        """Initialize Supabase connection."""
        self.url = url or Config.SUPABASE_URL
        self.key = key or Config.SUPABASE_KEY
        self.embeddings_table = embeddings_table
        self.conversations_table = conversations_table

        # Import httpx and set timeout
        import httpx
        client_options = {
            "headers": {"X-Client-Info": ""},
            "timeout": self.INITIAL_TIMEOUT,
        }
        
        self.client: Client = create_client(self.url, self.key)

    def _ensure_tables_exist(self) -> None:
        """Ensure required tables exist (manual setup required)."""
        # Tables should be created manually in Supabase with the following structure:
        # interview_embeddings: id, content, embedding, metadata, source_file, speaker, content_timestamp, created_at
        # conversations: id, session_id, role, content, metadata, created_at
        pass

    def _execute_with_retry(self, operation_func, operation_name: str = "database operation"):
        """Execute a database operation with retry logic."""
        for attempt in range(self.MAX_RETRIES):
            try:
                return operation_func()
            except Exception as e:
                error_str = str(e).lower()
                # Check if it's a timeout or connection error
                is_timeout = any(x in error_str for x in ["timeout", "readtimeout", "connection"])
                
                if is_timeout and attempt < self.MAX_RETRIES - 1:
                    wait_time = self.RETRY_DELAY * (2 ** attempt)  # Exponential backoff
                    print(f"⚠️  {operation_name} timed out (attempt {attempt + 1}/{self.MAX_RETRIES}). Retrying in {wait_time}s...")
                    time.sleep(wait_time)
                    continue
                else:
                    # Not a retry-able error or last attempt
                    raise

    def insert_embeddings(
        self,
        embeddings_data: list[dict],
    ) -> dict:
        """Insert embeddings into Supabase with batch handling and retries."""
        total_inserted = 0
        failed_records = []

        # Process in smaller batches
        for batch_start in range(0, len(embeddings_data), self.MAX_BATCH_SIZE):
            batch_end = min(batch_start + self.MAX_BATCH_SIZE, len(embeddings_data))
            batch = embeddings_data[batch_start:batch_end]
            
            records = []
            for data in batch:
                try:
                    # Validate content
                    content_validation = InputValidator.validate_content(data["content"])
                    if not content_validation.is_valid:
                        raise ValueError(f"Invalid content: {content_validation.error_message}")

                    # Validate speaker name
                    speaker = data["metadata"].get("speaker", "Unknown")
                    speaker_validation = InputValidator.validate_speaker_name(speaker)
                    if not speaker_validation.is_valid:
                        raise ValueError(f"Invalid speaker: {speaker_validation.error_message}")

                    # Validate metadata
                    metadata_validation = InputValidator.validate_metadata(data["metadata"])
                    if not metadata_validation.is_valid:
                        raise ValueError(f"Invalid metadata: {metadata_validation.error_message}")

                    record = {
                        "content": content_validation.sanitized_value or data["content"],
                        "embedding": data["embedding"],
                        "chunk_index": data["chunk_index"],
                        "metadata": data["metadata"],
                        "source_file": data["metadata"].get("source_file"),
                        "speaker": speaker_validation.sanitized_value or speaker,
                        "content_timestamp": data["metadata"].get("content_timestamp"),
                    }
                    records.append(record)
                except ValueError as e:
                    print(f"⚠️  Skipping invalid record: {e}")
                    failed_records.append({"error": str(e), "data": data})
                    continue

            # Insert batch with retry logic
            if records:
                def insert_batch():
                    response = self.client.table(self.embeddings_table).insert(records).execute()
                    return response

                try:
                    response = self._execute_with_retry(insert_batch, f"Insert batch [{batch_start}-{batch_end}]")
                    inserted_count = len(records) if response.data else 0
                    total_inserted += inserted_count
                    print(f"✅ Inserted {inserted_count} records (batch {batch_start // self.MAX_BATCH_SIZE + 1})")
                except Exception as e:
                    print(f"❌ Failed to insert batch [{batch_start}-{batch_end}]: {e}")
                    failed_records.extend([{"error": str(e), "data": r} for r in records])

        result = {
            "inserted": total_inserted,
            "failed": len(failed_records),
        }
        
        if failed_records and len(failed_records) <= 5:
            result["failed_records"] = failed_records

        return result

    def similarity_search(
        self,
        query_embedding: list[float],
        k: int = Config.NUM_RETRIEVAL_RESULTS,
        threshold: float = Config.RETRIEVAL_THRESHOLD,
    ) -> list[dict]:
        """Search for similar embeddings using pgvector."""
        # Call Supabase RPC function for similarity search
        # Requires a function: match_interview_embeddings(query_embedding, match_count, match_threshold)
        def search():
            response = self.client.rpc(
                "match_interview_embeddings",
                {
                    "query_embedding": query_embedding,
                    "match_count": k,
                    "match_threshold": threshold,
                },
            ).execute()
            return response.data if response.data else []
        
        try:
            return self._execute_with_retry(search, "Similarity search")
        except Exception as e:
            print(f"Error in similarity search: {e}")
            return []

    def get_embeddings_by_source(self, source_file: str) -> list[dict]:
        """Get all embeddings for a specific source file."""
        def fetch_by_source():
            response = (
                self.client.table(self.embeddings_table)
                .select("*")
                .eq("source_file", source_file)
                .execute()
            )
            return response.data if response.data else []
        
        try:
            return self._execute_with_retry(fetch_by_source, f"Get embeddings for {source_file}")
        except Exception as e:
            print(f"Error getting embeddings for {source_file}: {e}")
            return []

    def store_conversation(
        self, session_id: str, role: str, content: str, metadata: Optional[dict] = None
    ) -> dict:
        """Store conversation turn in database."""
        # Validate inputs
        session_validation = InputValidator.validate_session_id(session_id)
        if not session_validation.is_valid:
            raise ValueError(f"Invalid session ID: {session_validation.error_message}")

        role_validation = InputValidator.validate_role(role)
        if not role_validation.is_valid:
            raise ValueError(f"Invalid role: {role_validation.error_message}")

        content_validation = InputValidator.validate_content(content)
        if not content_validation.is_valid:
            raise ValueError(f"Invalid content: {content_validation.error_message}")

        if metadata:
            metadata_validation = InputValidator.validate_metadata(metadata)
            if not metadata_validation.is_valid:
                raise ValueError(f"Invalid metadata: {metadata_validation.error_message}")

        record = {
            "session_id": session_id,
            "role": role,
            "content": content_validation.sanitized_value or content,
            "metadata": metadata or {},
        }
        
        def insert_conversation():
            response = self.client.table(self.conversations_table).insert([record]).execute()
            return response.data[0] if response.data else {}
        
        try:
            return self._execute_with_retry(insert_conversation, f"Store conversation for {session_id}")
        except Exception as e:
            print(f"⚠️  Failed to store conversation: {e}")
            return {}

    def get_conversation_history(
        self, session_id: str, limit: int = Config.MAX_CONVERSATION_HISTORY
    ) -> list[dict]:
        """Retrieve conversation history for a session."""
        def fetch_history():
            response = (
                self.client.table(self.conversations_table)
                .select("*")
                .eq("session_id", session_id)
                .order("created_at", desc=False)
                .limit(limit)
                .execute()
            )
            return response.data if response.data else []
        
        try:
            return self._execute_with_retry(fetch_history, f"Get conversation history for {session_id}")
        except Exception as e:
            print(f"⚠️  Failed to get conversation history: {e}")
            return []

    def delete_conversation(self, session_id: str) -> dict:
        """Delete all conversations in a session."""
        def delete_by_session():
            response = (
                self.client.table(self.conversations_table)
                .delete()
                .eq("session_id", session_id)
                .execute()
            )
            return len(response.data) if response.data else 0
        
        try:
            deleted_count = self._execute_with_retry(delete_by_session, f"Delete conversation {session_id}")
            return {"deleted": deleted_count}
        except Exception as e:
            print(f"⚠️  Failed to delete conversation: {e}")
            return {"deleted": 0, "error": str(e)}

    def get_embedding_count(self) -> int:
        """Get total count of embeddings."""
        def count_embeddings():
            response = self.client.table(self.embeddings_table).select("id", count="exact").execute()
            return response.count if hasattr(response, "count") else 0
        
        try:
            return self._execute_with_retry(count_embeddings, "Get embedding count")
        except Exception as e:
            print(f"⚠️  Failed to get embedding count: {e}")
            return 0

    def get_ingested_speakers(self) -> list[str]:
        """Get list of unique speaker names from ingested embeddings.
        
        Note: Supabase client-side SDK has a default limit of 1000 rows per query.
        For larger datasets, you may need to paginate or use a server-side RPC function.
        """
        def fetch_speakers():
            # Fetch all source_file values and deduplicate
            try:
                print("DEBUG: Querying all source_files from database...")
                
                # Try to get all records - Supabase default limit is usually 1000
                # Using offset/limit pagination for large datasets
                all_source_files = set()
                page_size = 1000
                offset = 0
                page_count = 0
                
                while True:
                    page_count += 1
                    print(f"DEBUG: Fetching page {page_count} (offset={offset})...")
                    
                    response = self.client.table(self.embeddings_table).select(
                        "source_file"
                    ).range(offset, offset + page_size - 1).execute()
                    
                    if not response.data or len(response.data) == 0:
                        print(f"DEBUG: No more data at offset {offset}")
                        break
                    
                    print(f"DEBUG: Got {len(response.data)} rows in page {page_count}")
                    
                    # Debug: print first few rows on first page
                    if page_count == 1:
                        for i, row in enumerate(response.data[:3]):
                            print(f"DEBUG: Sample row {i}: {row}")
                    
                    for row in response.data:
                        source_file = row.get("source_file")
                        if source_file:
                            # Ensure it's a string and clean up
                            source_file = str(source_file).strip()
                            # Remove .txt extension if present
                            if source_file.endswith(".txt"):
                                speaker = source_file[:-4]  # Remove .txt
                            else:
                                speaker = source_file
                            
                            if speaker:  # Only add non-empty names
                                all_source_files.add(speaker)
                    
                    # If this page has fewer rows than page_size, we've reached the end
                    if len(response.data) < page_size:
                        print(f"DEBUG: Last page has fewer rows ({len(response.data)}) than page_size ({page_size}), stopping pagination")
                        break
                    
                    offset += page_size
                
                result = sorted(list(all_source_files))
                print(f"DEBUG: Pagination complete. Extracted {len(result)} unique speakers: {result}")
                return result
                
            except Exception as e:
                print(f"Error in fetch_speakers: {type(e).__name__}: {e}")
                import traceback
                traceback.print_exc()
                return []
        
        try:
            result = self._execute_with_retry(fetch_speakers, "Get ingested speakers")
            return result
        except Exception as e:
            print(f"⚠️  Failed to get ingested speakers (outer): {type(e).__name__}: {e}")
            import traceback
            traceback.print_exc()
            return []
    
    def get_database_diagnostics(self) -> dict:
        """Get diagnostic info about database state for troubleshooting."""
        try:
            # Check count
            count_response = self.client.table(self.embeddings_table).select("*", count="exact").execute()
            total_count = count_response.count if hasattr(count_response, "count") else 0
            
            # Get sample rows
            sample_response = self.client.table(self.embeddings_table).select("id, source_file, content, speaker").limit(5).execute()
            sample_rows = sample_response.data if sample_response.data else []
            
            # Get distinct source files
            all_rows_response = self.client.table(self.embeddings_table).select("source_file").execute()
            source_files_set = set()
            if all_rows_response.data:
                for row in all_rows_response.data:
                    sf = row.get("source_file", "")
                    if sf:
                        source_files_set.add(sf)
            
            return {
                "total_embeddings": total_count,
                "unique_source_files": sorted(list(source_files_set)),
                "sample_rows": sample_rows,
                "status": "ok" if total_count > 0 else "empty"
            }
        except Exception as e:
            return {
                "error": str(e),
                "status": "error"
            }

    def clear_all_embeddings(self) -> dict:
        """Clear all embeddings from database with retry logic."""
        def delete_all():
            response = self.client.table(self.embeddings_table).delete().neq("id", 0).execute()
            return len(response.data) if response.data else 0
        
        try:
            cleared_count = self._execute_with_retry(delete_all, "Clear all embeddings")
            print(f"✅ Cleared {cleared_count} existing embeddings")
            return {"cleared": cleared_count}
        except Exception as e:
            print(f"❌ Failed to clear embeddings: {e}")
            print("⚠️  Attempting to continue with new ingestion anyway...")
            return {"cleared": 0, "error": str(e)}
