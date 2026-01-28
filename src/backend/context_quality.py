"""Context quality scoring module for validation before synthesis."""

from typing import Optional, List
import numpy as np
from retrieval import RetrievalResult


class ContextQualityScorer:
    """Scores context quality to determine if LLM should attempt answering."""

    @staticmethod
    def calculate_context_quality(
        retrieved_chunks: List[RetrievalResult],
        query: str,
    ) -> float:
        """Calculate overall context quality score (0.0 to 1.0).
        
        Factors considered:
        1. Similarity scores (0.4 weight)
        2. Perspective diversity (0.2 weight)
        3. Topic coherence (0.25 weight)
        4. Content length/completeness (0.15 weight)
        
        Returns:
            Quality score from 0.0 (poor) to 1.0 (excellent)
        """
        if not retrieved_chunks:
            return 0.0
        
        # Factor 1: Average similarity score
        similarity_scores = [c.similarity_score or 0.2 for c in retrieved_chunks]
        avg_similarity = float(np.mean(similarity_scores))
        similarity_factor = min(1.0, avg_similarity / 0.7)  # Normalize to 0-1
        
        # Factor 2: Perspective diversity (number of unique speakers)
        unique_speakers = len(set(c.speaker for c in retrieved_chunks))
        diversity_factor = min(1.0, unique_speakers / 4.0)  # Ideal: 3-4 speakers
        
        # Factor 3: Topic coherence (measure consistency of topics)
        coherence_factor = ContextQualityScorer._calculate_topic_coherence(retrieved_chunks)
        
        # Factor 4: Content completeness (total tokens retrieved)
        total_tokens = sum(c.content.split().__len__() for c in retrieved_chunks)
        completeness_factor = min(1.0, total_tokens / 300.0)  # Ideal: 300+ words
        
        # Weighted combination
        quality_score = (
            similarity_factor * 0.40 +
            diversity_factor * 0.20 +
            coherence_factor * 0.25 +
            completeness_factor * 0.15
        )
        
        return min(1.0, max(0.0, quality_score))

    @staticmethod
    def _calculate_topic_coherence(chunks: List[RetrievalResult]) -> float:
        """Calculate how coherent topics are across chunks (0 to 1).
        
        Higher coherence = more chunks discuss related topics
        Lower coherence = chunks are about different things
        """
        if len(chunks) <= 1:
            return 1.0
        
        # Simple heuristic: chunks from same source file likely coherent
        source_files = set(c.source_file for c in chunks)
        same_interview_chunks = sum(
            1 for c in chunks if any(
                c.source_file == source for source in source_files
            )
        )
        
        # Also check if chunks have shared speakers (indicates related discussion)
        speakers = set(c.speaker for c in chunks)
        speaker_overlap = len(speakers) / len(chunks)  # How concentrated speakers are
        
        # Combine: prefer some diversity but not too much
        # Best case: 2-3 interviews + 3-4 different speakers
        coherence = (same_interview_chunks / len(chunks)) * 0.7 + speaker_overlap * 0.3
        
        return min(1.0, coherence)

    @staticmethod
    def should_answer_with_context(
        context_quality: float,
        min_quality_threshold: float = 0.50,
    ) -> bool:
        """Determine if context quality is sufficient for answering.
        
        Args:
            context_quality: Quality score (0-1)
            min_quality_threshold: Minimum acceptable quality (default 0.50)
        
        Returns:
            True if context is good enough to attempt answer
        """
        return context_quality >= min_quality_threshold

    @staticmethod
    def get_quality_feedback(context_quality: float) -> str:
        """Generate human-readable feedback about context quality."""
        if context_quality >= 0.75:
            return "Excellent context - high confidence answer"
        elif context_quality >= 0.60:
            return "Good context - confident answer"
        elif context_quality >= 0.45:
            return "Moderate context - answer with caution"
        elif context_quality >= 0.30:
            return "Poor context - limited information"
        else:
            return "Insufficient context - should not answer"


def validate_and_score_context(
    retrieved_chunks: List[RetrievalResult],
    query: str,
) -> dict:
    """Validate retrieved context and return quality metrics.
    
    Returns:
        {
            "quality_score": float (0-1),
            "should_answer": bool,
            "feedback": str,
            "metrics": {
                "avg_similarity": float,
                "unique_speakers": int,
                "total_tokens": int,
                "coherence": float,
            }
        }
    """
    scorer = ContextQualityScorer()
    quality = scorer.calculate_context_quality(retrieved_chunks, query)
    
    # Calculate individual metrics for debugging
    similarities = [c.similarity_score or 0.2 for c in retrieved_chunks]
    unique_speakers = len(set(c.speaker for c in retrieved_chunks))
    total_tokens = sum(len(c.content.split()) for c in retrieved_chunks)
    coherence = scorer._calculate_topic_coherence(retrieved_chunks)
    
    return {
        "quality_score": quality,
        "should_answer": scorer.should_answer_with_context(quality),
        "feedback": scorer.get_quality_feedback(quality),
        "metrics": {
            "avg_similarity": float(np.mean(similarities)) if similarities else 0.0,
            "unique_speakers": unique_speakers,
            "total_tokens": total_tokens,
            "coherence": coherence,
        },
    }
