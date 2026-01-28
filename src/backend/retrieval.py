"""Retrieval module for querying the vector database."""

from dataclasses import dataclass
from typing import Optional
from enum import Enum

from config import Config
from embeddings import EmbeddingsGenerator
from vector_db import SupabaseVectorDB


class QueryType(Enum):
    """Classification of query types for adaptive retrieval."""
    CONCEPTUAL = "conceptual"  # "What makes...", "How do...", "Why..."
    COMPARATIVE = "comparative"  # "vs", "difference", "compare"
    FACTUAL = "factual"  # "When", "Who", "Where"
    ADVICE = "advice"  # "Should...", "How to...", "Best way"
    UNKNOWN = "unknown"


@dataclass
class RetrievalResult:
    """Result from retrieval query."""

    content: str
    source_file: str
    speaker: str
    content_timestamp: str
    similarity_score: Optional[float] = None
    chunk_index: Optional[int] = None

    def to_dict(self) -> dict:
        """Convert to dictionary."""
        return {
            "content": self.content,
            "source_file": self.source_file,
            "speaker": self.speaker,
            "content_timestamp": self.content_timestamp,
            "similarity_score": self.similarity_score,
            "chunk_index": self.chunk_index,
        }

    def format_for_context(self) -> str:
        """Format result for inclusion in LLM context."""
        return f"""
Source: {self.source_file}
Speaker: {self.speaker}
Content: {self.content}
"""

class RetrieverEngine:
    """Handles retrieval of relevant chunks from vector database."""

    def __init__(
        self,
        embeddings_gen: Optional[EmbeddingsGenerator] = None,
        vector_db: Optional[SupabaseVectorDB] = None,
    ):
        """Initialize retriever."""
        self.embeddings_gen = embeddings_gen or EmbeddingsGenerator()
        self.vector_db = vector_db or SupabaseVectorDB()

    @staticmethod
    def _classify_query_type(query: str) -> QueryType:
        """Classify query type to enable adaptive retrieval parameters."""
        query_lower = query.lower()
        
        # Comparative questions
        if any(word in query_lower for word in ["vs", "versus", "compare", "difference", "between", "different"]):
            return QueryType.COMPARATIVE
        
        # Advice/how-to questions
        if any(word in query_lower for word in ["how to", "should i", "best way", "right way", "should you"]):
            return QueryType.ADVICE
        
        # Conceptual questions
        if any(word in query_lower for word in ["what is", "what makes", "how do", "why", "explain", "describe"]):
            return QueryType.CONCEPTUAL
        
        # Factual questions
        if query_lower.startswith(("when ", "who ", "where ", "what year", "which ", "how many")):
            return QueryType.FACTUAL
        
        return QueryType.UNKNOWN

    @staticmethod
    def _get_adaptive_params(query_type: QueryType) -> dict:
        """Get retrieval parameters adapted to query type."""
        base_config = {
            "k": Config.NUM_RETRIEVAL_RESULTS,
            "threshold": Config.RETRIEVAL_THRESHOLD,
        }
        
        if query_type == QueryType.CONCEPTUAL:
            # Conceptual questions benefit from more diverse perspectives
            return {
                "k": max(12, Config.NUM_RETRIEVAL_RESULTS + 2),
                "threshold": Config.RETRIEVAL_THRESHOLD - 0.05,
                "ensure_diversity": True
            }
        elif query_type == QueryType.COMPARATIVE:
            # Comparison needs multiple angles
            return {
                "k": max(12, Config.NUM_RETRIEVAL_RESULTS + 2),
                "threshold": Config.RETRIEVAL_THRESHOLD - 0.03,
                "ensure_diversity": True
            }
        elif query_type == QueryType.ADVICE:
            # Advice questions benefit from multiple perspectives and lower threshold
            return {
                "k": max(10, Config.NUM_RETRIEVAL_RESULTS),
                "threshold": Config.RETRIEVAL_THRESHOLD - 0.02,
                "ensure_diversity": True
            }
        elif query_type == QueryType.FACTUAL:
            # Factual questions just need relevant chunks, can be stricter
            return {
                "k": min(5, Config.NUM_RETRIEVAL_RESULTS),
                "threshold": Config.RETRIEVAL_THRESHOLD + 0.05,
                "ensure_diversity": False
            }
        else:
            # Unknown - use defaults
            return base_config

    def retrieve(
        self,
        query: str,
        k: Optional[int] = None,
        threshold: Optional[float] = None,
        use_adaptive: bool = True,
    ) -> list[RetrievalResult]:
        """Retrieve relevant chunks for a query.
        
        Args:
            query: User query
            k: Number of results (if None and use_adaptive=True, determined by query type)
            threshold: Similarity threshold (if None and use_adaptive=True, determined by query type)
            use_adaptive: Whether to use query-type-adaptive parameters
        """
        # Determine parameters based on query type if adaptive mode enabled
        if use_adaptive:
            query_type = self._classify_query_type(query)
            adaptive_params = self._get_adaptive_params(query_type)
            if k is None:
                k = adaptive_params.get("k", Config.NUM_RETRIEVAL_RESULTS)
            if threshold is None:
                threshold = adaptive_params.get("threshold", Config.RETRIEVAL_THRESHOLD)
        else:
            k = k or Config.NUM_RETRIEVAL_RESULTS
            threshold = threshold or Config.RETRIEVAL_THRESHOLD
        
        # Generate query embedding
        query_embedding = self.embeddings_gen.generate_embedding(query)

        # Search vector database
        raw_results = self.vector_db.similarity_search(
            query_embedding=query_embedding,
            k=k,
            threshold=threshold,
        )

        # Convert to RetrievalResult objects
        results = []
        for result in raw_results:
            retrieval_result = RetrievalResult(
                content=result.get("content", ""),
                source_file=result.get("source_file", ""),
                speaker=result.get("speaker", "Unknown"),
                content_timestamp=result.get("content_timestamp", "00:00:00"),
                similarity_score=result.get("similarity", None),
                chunk_index=result.get("chunk_index", None),
            )
            results.append(retrieval_result)

        return results

    def retrieve_for_conversation(
        self,
        query: str,
        conversation_context: Optional[list[dict]] = None,
        k: int = Config.NUM_RETRIEVAL_RESULTS,
        enhance_query: bool = False,
    ) -> list[RetrievalResult]:
        """Retrieve results with conversation context consideration.
        
        By default, keeps query pure for specificity. Enhanced mode only combines
        queries if current query appears to reference previous conversation context
        (uses pronouns like 'it', 'that', etc.).
        
        Args:
            query: Current user query
            conversation_context: Previous conversation turns
            k: Number of results to retrieve
            enhance_query: If True, attempt to clarify ambiguous references from history
        
        Returns:
            List of RetrievalResult objects ranked by relevance
        """
        # Default: use pure query for best specificity
        # This fixes the issue where concatenating unrelated queries dilutes retrieval
        if not enhance_query or not conversation_context:
            return self.retrieve(query=query, k=k)

        # Optional enhancement mode: only enhance if current query appears to reference context
        # Check if query contains pronouns/references that suggest context dependency
        pronouns_and_refs = {"it", "that", "this", "those", "these", "it's", "that's"}
        query_lower = query.lower()

        contains_reference = any(pronoun in query_lower for pronoun in pronouns_and_refs)

        if not contains_reference:
            # Query is self-contained, don't enhance
            return self.retrieve(query=query, k=k)

        # If we get here: query has references AND we have conversation context
        # Extract dominant topic from recent conversation (not all previous queries)
        recent_topic = self._extract_dominant_topic(conversation_context)

        if recent_topic and recent_topic not in query:
            # Prepend topic for context, but keep current query mostly intact
            clarified_query = f"{recent_topic} {query}"
            return self.retrieve(query=clarified_query, k=k)

        # No useful enhancement found, use original query
        return self.retrieve(query=query, k=k)

    def _extract_dominant_topic(self, conversation_context: list[dict]) -> Optional[str]:
        """Extract the main topic from recent conversation turns."""
        if not conversation_context:
            return None

        # Get the last user query (most recent topic)
        for turn in reversed(conversation_context[-4:]):
            if turn.get("role") == "user":
                content = turn.get("content", "")
                # Take first few words as topic (simple approach)
                words = content.split()
                if len(words) >= 3:
                    # Return first 3-4 words as topic summary
                    return " ".join(words[:4])
                return content[:50] if content else None

        return None

    def rerank_results(
        self,
        results: list[RetrievalResult],
        query: str,
        weights: Optional[dict] = None,
        ensure_diversity: bool = True,
    ) -> list[RetrievalResult]:
        """Rerank retrieval results based on quality metrics.
        
        Scoring prioritizes:
        1. Similarity (60%) - how relevant is this to the query
        2. Perspective Diversity (25%) - different speakers/viewpoints
        3. Quality (15%) - chunk completeness and usefulness
        
        This reranking removes problematic recency scoring and adds perspective diversity.
        """
        if not results:
            return results

        if not weights:
            weights = {
                "similarity": 0.60,
                "diversity": 0.25,
                "quality": 0.15,
            }

        # Ensure diversity by speaker if requested (for conceptual/comparative questions)
        if ensure_diversity and len(results) > 5:
            # Group by speaker and take top from each
            speaker_groups: dict = {}
            for result in results:
                if result.speaker not in speaker_groups:
                    speaker_groups[result.speaker] = []
                speaker_groups[result.speaker].append(result)
            
            # Sort each group by similarity
            for speaker in speaker_groups:
                speaker_groups[speaker].sort(
                    key=lambda x: x.similarity_score or 0, reverse=True
                )
            
            # Take top-1 or top-2 from each speaker to ensure perspective diversity
            diverse_results = []
            for speaker in sorted(speaker_groups.keys()):
                chunks_from_speaker = speaker_groups[speaker]
                # Take top chunk from this speaker
                diverse_results.append(chunks_from_speaker[0])
                # If we have few speakers, take second-best from larger groups
                if len(speaker_groups) < 3 and len(chunks_from_speaker) > 1:
                    diverse_results.append(chunks_from_speaker[1])
            
            # If we now have fewer results, add remaining high-similarity chunks
            if len(diverse_results) < len(results) // 2:
                remaining = [r for r in results if r not in diverse_results]
                remaining.sort(key=lambda x: x.similarity_score or 0, reverse=True)
                diverse_results.extend(remaining[:3])
            
            results = diverse_results[:len(results)]
        
        # First pass: deduplicate near-identical chunks from same section
        deduplicated = self._deduplicate_results(results)

        # Calculate diversity scores
        chunk_groups = self._group_by_source_section(deduplicated)
        diversity_scores = self._calculate_diversity_scores(chunk_groups, len(deduplicated))

        # Score each result
        scored_results = []
        for i, result in enumerate(deduplicated):
            # 1. Similarity: use raw similarity from embedding
            similarity_score = result.similarity_score or 0.3

            # 2. Diversity: penalize similar chunks from same section
            diversity_score = diversity_scores.get(i, 1.0)

            # 3. Quality: chunk completeness and context value
            quality_score = self._calculate_chunk_quality(result, query)

            # Combine scores with weights
            final_score = (
                similarity_score * weights["similarity"] +
                diversity_score * weights["diversity"] +
                quality_score * weights["quality"]
            )

            result_copy = RetrievalResult(
                content=result.content,
                source_file=result.source_file,
                speaker=result.speaker,
                content_timestamp=result.content_timestamp,
                similarity_score=final_score,  # Store combined score
                chunk_index=result.chunk_index,
            )
            scored_results.append(result_copy)

        # Sort by final score
        scored_results.sort(key=lambda x: x.similarity_score or 0, reverse=True)
        return scored_results

    def _deduplicate_results(self, results: list[RetrievalResult], window: int = 120) -> list[RetrievalResult]:
        """Remove near-duplicate chunks from results.
        
        Considers chunks duplicates if they:
        - Are from the same source file
        - Are from the same speaker
        - Have timestamps within 'window' seconds of each other
        """
        if len(results) <= 1:
            return results

        unique_results = [results[0]]

        for current in results[1:]:
            is_duplicate = False

            for existing in unique_results:
                # Check if chunks are from same section
                same_source = current.source_file == existing.source_file
                same_speaker = current.speaker == existing.speaker

                if same_source and same_speaker:
                    # Check if timestamps are close
                    current_time = self._timestamp_to_seconds(current.content_timestamp)
                    existing_time = self._timestamp_to_seconds(existing.content_timestamp)
                    close_timestamp = abs(current_time - existing_time) < window

                    if close_timestamp:
                        is_duplicate = True
                        break

            if not is_duplicate:
                unique_results.append(current)

        return unique_results

    def _group_by_source_section(self, results: list[RetrievalResult]) -> dict:
        """Group results by source file and approximate section.
        
        Groups nearby chunks from same speaker to measure diversity.
        """
        groups = {}
        for i, result in enumerate(results):
            # Use source file + speaker + minute marker as section key
            minute = self._timestamp_to_seconds(result.content_timestamp) // 60
            section_key = f"{result.source_file}_{result.speaker}_{minute}min"

            if section_key not in groups:
                groups[section_key] = []
            groups[section_key].append(i)

        return groups

    def _calculate_diversity_scores(self, chunk_groups: dict, total_chunks: int) -> dict:
        """Calculate diversity penalty for chunks from same section.
        
        First chunk in a section gets full score, subsequent chunks
        get reduced scores to encourage result diversity.
        """
        diversity_scores = {}

        # Initialize all chunks to neutral
        for i in range(total_chunks):
            diversity_scores[i] = 1.0

        # Apply penalties for duplicate-like chunks
        for section_key, indices in chunk_groups.items():
            for position, idx in enumerate(indices):
                if position == 0:
                    # First chunk in section: full score
                    diversity_scores[idx] = 1.0
                else:
                    # Later chunks: reduced score (0.7, 0.4, 0.15)
                    diversity_scores[idx] = max(0.5, 1.0 - (position * 0.3))

        return diversity_scores

    def _calculate_chunk_quality(self, result: RetrievalResult, query: str) -> float:
        """Assess chunk quality based on completeness and context."""
        base_quality = 0.7

        # Penalize very short chunks (likely incomplete or fragment)
        if len(result.content) < 100:
            base_quality -= 0.2
        elif len(result.content) < 200:
            base_quality -= 0.1

        # Reward chunks with speaker metadata (better context)
        if result.speaker and result.speaker != "Unknown":
            base_quality += 0.1

        # Reward chunks with valid timestamp (proper source)
        if result.content_timestamp and result.content_timestamp != "00:00:00":
            base_quality += 0.05

        return min(1.0, max(0.3, base_quality))

    def _timestamp_to_seconds(self, timestamp: str) -> int:
        """Convert HH:MM:SS timestamp to total seconds."""
        if not timestamp or timestamp == "00:00:00":
            return 0

        try:
            parts = timestamp.split(":")
            hours = int(parts[0]) if len(parts) > 0 else 0
            minutes = int(parts[1]) if len(parts) > 1 else 0
            seconds = int(parts[2]) if len(parts) > 2 else 0
            return hours * 3600 + minutes * 60 + seconds
        except (ValueError, IndexError):
            return 0

    def format_results_for_context(
        self, results: list[RetrievalResult], include_speaker: bool = True
    ) -> str:
        """Format retrieval results for LLM context with perspective tracking.
        
        Groups by speaker to help LLM synthesize multiple viewpoints.
        """
        if not results:
            return "No relevant context found."

        # Group results by speaker for perspective-aware formatting
        speaker_groups: dict[str, list[RetrievalResult]] = {}
        for result in results:
            if result.speaker not in speaker_groups:
                speaker_groups[result.speaker] = []
            speaker_groups[result.speaker].append(result)

        # Format with speaker headers for clarity
        formatted = "Relevant perspectives from interviews:\n\n"
        
        for i, (speaker, chunks) in enumerate(speaker_groups.items(), 1):
            # Show speaker header without timestamps to avoid exposing timestamps in final context
            formatted += f"**{i}. {speaker}**\n"
            
            for j, chunk in enumerate(chunks, 1):
                formatted += f"   • {chunk.content[:200]}...\n"
                if chunk.similarity_score:
                    formatted += f"     (relevance: {chunk.similarity_score:.0%})\n"
            
            formatted += "\n"

        return formatted.strip()
