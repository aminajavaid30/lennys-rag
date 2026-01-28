"""Synthesis module for generating responses using LLM."""

from dataclasses import dataclass
from typing import Optional, Generator
import requests
import json
import hashlib
import pickle
from pathlib import Path
import numpy as np
from sklearn.metrics.pairwise import cosine_similarity
import re

from config import Config
from embeddings import EmbeddingsGenerator


@dataclass
class SynthesisResponse:
    """Response from synthesis engine."""

    answer: str
    sources: list[str]
    confidence: float
    tokens_used: Optional[dict] = None

    def to_dict(self) -> dict:
        """Convert to dictionary."""
        return {
            "answer": self.answer,
            "sources": self.sources,
            "confidence": self.confidence,
            "tokens_used": self.tokens_used,
        }


class SynthesisEngine:
    """Generates responses using OpenAI LLM with retrieved context."""

    def __init__(self, api_key: Optional[str] = None):
        """Initialize synthesis engine."""
        self.api_key = api_key or Config.OPENAI_API_KEY
        self.model = Config.LLM_MODEL
        self.temperature = Config.LLM_TEMPERATURE
        self.base_url = "https://api.openai.com/v1"
        self.embeddings_generator = EmbeddingsGenerator(api_key)
        self._setup_cache()

    def _setup_cache(self):
        """Setup response cache directory."""
        if Config.ENABLE_RESPONSE_CACHE:
            Config.RESPONSE_CACHE_DIR.mkdir(parents=True, exist_ok=True)
            self._cleanup_old_cache_entries()
    
    def _cleanup_old_cache_entries(self, max_cache_size_mb: int = 500, keep_percent: float = 0.8):
        """Clean up cache if it exceeds max size, keeping newest entries."""
        try:
            cache_dir = Config.RESPONSE_CACHE_DIR
            if not cache_dir.exists():
                return
            
            cache_files = list(cache_dir.glob("*.cache"))
            if not cache_files:
                return
            
            total_size = sum(f.stat().st_size for f in cache_files)
            max_size_bytes = max_cache_size_mb * 1024 * 1024
            
            if total_size > max_size_bytes:
                sorted_files = sorted(cache_files, key=lambda f: f.stat().st_mtime, reverse=True)
                keep_count = max(1, int(len(sorted_files) * keep_percent))
                
                for file in sorted_files[keep_count:]:
                    file.unlink()
                    
                print(f"🧹 Cache cleanup: removed {len(sorted_files) - keep_count} old entries")
        except Exception as e:
            print(f"⚠️  Cache cleanup error: {e}")

    def _get_cache_key(self, query: str, context: str) -> str:
        """Generate cache key from query and context hash."""
        combined = f"{query}:{context}"
        return hashlib.md5(combined.encode()).hexdigest()

    def _check_response_cache(self, query: str, context: str) -> Optional[SynthesisResponse]:
        """Check cache using hash-based (exact) then semantic (similarity) matching."""
        if not Config.ENABLE_RESPONSE_CACHE:
            return None
        
        # Phase 1: Try hash-based cache (exact match)
        cache_key = self._get_cache_key(query, context)
        cache_file = Config.RESPONSE_CACHE_DIR / f"{cache_key}.cache"
        
        if cache_file.exists():
            try:
                with open(cache_file, "rb") as f:
                    cache_data = pickle.load(f)
                
                if isinstance(cache_data, dict) and "response" in cache_data:
                    cached_response = cache_data["response"]
                else:
                    cached_response = cache_data
                
                print(f"✅ Cache hit (exact match) for query")
                return cached_response
            except Exception as e:
                print(f"⚠️  Cache read error: {e}")
                return None
        
        # Phase 2: Try semantic cache (similarity matching)
        try:
            query_embedding = self.embeddings_generator.generate_embedding(query)
            best_match = None
            best_similarity = 0.0
            
            cache_dir = Config.RESPONSE_CACHE_DIR
            if cache_dir.exists():
                for cache_file in cache_dir.glob("*.cache"):
                    try:
                        with open(cache_file, "rb") as f:
                            cache_data = pickle.load(f)
                        
                        if isinstance(cache_data, dict) and "query_embedding" in cache_data:
                            cached_embedding = cache_data.get("query_embedding")
                            cached_response = cache_data.get("response")
                            
                            if cached_embedding is not None:
                                similarity = float(cosine_similarity(
                                    [query_embedding],
                                    [cached_embedding]
                                )[0][0])
                                
                                if similarity > best_similarity:
                                    best_similarity = similarity
                                    best_match = cached_response
                    except:
                        continue
            
            if best_similarity >= Config.CACHE_SIMILARITY_THRESHOLD:
                print(f"✅ Cache hit (semantic match, {best_similarity:.2%} similar) for query")
                return best_match
        
        except Exception as e:
            print(f"ℹ️  Semantic cache check skipped: {e}")
        
        return None

    def _store_response_cache(self, query: str, context: str, response: SynthesisResponse):
        """Store response in cache with semantic metadata."""
        if not Config.ENABLE_RESPONSE_CACHE:
            return
        
        try:
            cache_key = self._get_cache_key(query, context)
            cache_file = Config.RESPONSE_CACHE_DIR / f"{cache_key}.cache"
            
            try:
                query_embedding = self.embeddings_generator.generate_embedding(query)
            except:
                query_embedding = None
            
            cache_data = {
                "response": response,
                "query_embedding": query_embedding,
                "query": query
            }
            
            with open(cache_file, "wb") as f:
                pickle.dump(cache_data, f)
        except Exception as e:
            print(f"⚠️  Cache write error: {e}")

    def _build_system_prompt(self) -> str:
        """Build system prompt for the LLM."""
        return """You are an AI assistant specialized in discussing insights from Lenny Rachitsky's interviews with tech leaders and entrepreneurs.

CRITICAL RULES:
1. ONLY answer based on the provided interview context
2. Do NOT generate information from general knowledge
3. Do NOT make up or infer information not explicitly in the context
4. Always cite specific speakers (do NOT include timestamps)
5. Keep responses focused and concise (4-5 sentences max)
6. If context is insufficient (low confidence), say: "I don't have sufficient information in the interviews."

If you have good context:
- Answer directly with the key insight
 - Cite the speaker for each point (do NOT include timestamps)
- Synthesize from multiple perspectives when all are in the context

If you lack context:
- Say "I don't have this information in the interviews."
- Do NOT speculate or provide general knowledge answers
- Do NOT hallucinate or infer beyond what's stated"""

    def _build_user_message(
        self, query: str, context: str, conversation_history: Optional[list[dict]] = None
    ) -> str:
        """Build user message with context."""
        # Check if we have meaningful context
        has_context = context and "No relevant context found" not in context
        
        if has_context:
            message = f"""Based ONLY on this interview context, answer the question:

Context:
{context}

Question: {query}

Answer (2-3 sentences max, with citations):"""
        else:
            # No context available - return minimal message
            message = f"""No relevant interview context found for this question:

Question: {query}

Response: Say you don't have this information."""

        if conversation_history:
            message += "\n\nPrevious Q&A:\n"
            for turn in conversation_history[-2:]:  # Include last 2 turns only
                role = "Q" if turn.get("role") == "user" else "A"
                content = turn.get('content', '')[:100]  # Truncate for context
                message += f"{role}: {content}...\n"

        return message

    def synthesize(
        self,
        query: str,
        context: str,
        conversation_history: Optional[list[dict]] = None,
        max_tokens: int = Config.LLM_MAX_TOKENS,
        retrieved_chunks: Optional[list] = None,
    ) -> SynthesisResponse:
        """Generate response based on query and context with retry logic."""
        # Check response cache first
        cached_response = self._check_response_cache(query, context)
        if cached_response:
            return cached_response

        headers = {
            "Authorization": f"Bearer {self.api_key}",
            "Content-Type": "application/json",
        }

        messages = [
            {"role": "system", "content": self._build_system_prompt()},
            {
                "role": "user",
                "content": self._build_user_message(query, context, conversation_history),
            },
        ]

        data = {
            "model": self.model,
            "messages": messages,
            "temperature": self.temperature,
            "max_tokens": max_tokens,
        }

        # Retry logic for rate limiting and server errors
        max_retries = 3
        base_wait_time = 2
        
        for attempt in range(max_retries):
            try:
                response = requests.post(
                    f"{self.base_url}/chat/completions",
                    headers=headers,
                    json=data,
                    timeout=60,
                )
                response.raise_for_status()
                break  # Success
            except requests.exceptions.HTTPError as e:
                if e.response.status_code == 429:  # Rate limited
                    if attempt < max_retries - 1:
                        wait_time = base_wait_time * (2 ** attempt)
                        print(f"⏳ Rate limited (synthesis). Waiting {wait_time}s before retry {attempt + 1}/{max_retries}...")
                        import time
                        time.sleep(wait_time)
                        continue
                    else:
                        raise
                elif e.response.status_code == 404:
                    # 404 usually means invalid API key or model not available
                    raise ValueError(
                        f"OpenAI API 404 error. This usually means:\n"
                        f"  - Invalid or expired API key\n"
                        f"  - Model '{self.model}' not available for your account\n"
                        f"  - Try using 'gpt-3.5-turbo' or 'gpt-4' instead\n"
                        f"Original error: {e}"
                    )
                elif e.response.status_code >= 500:  # Server error
                    if attempt < max_retries - 1:
                        wait_time = base_wait_time * (2 ** attempt)
                        print(f"⏳ OpenAI server error ({e.response.status_code}). Waiting {wait_time}s before retry {attempt + 1}/{max_retries}...")
                        import time
                        time.sleep(wait_time)
                        continue
                    else:
                        raise
                else:
                    raise  # Re-raise other errors

        response_data = response.json()
        answer = response_data["choices"][0]["message"]["content"]
        tokens_used = response_data.get("usage")
        # Ensure the final returned answer contains no timestamps.
        # Remove patterns like (HH:MM:SS), 'Timestamp: HH:MM:SS', or standalone HH:MM:SS tokens.
        try:
            # Remove parenthesized timestamps e.g. (00:12:34)
            answer = re.sub(r"\(\d{1,2}:\d{2}:\d{2}\)", "", answer)
            # Remove 'Timestamp: 00:12:34' lines or occurrences
            answer = re.sub(r"Timestamp:\s*\d{1,2}:\d{2}:\d{2}", "", answer, flags=re.IGNORECASE)
            # Remove standalone timestamps like 00:12:34
            answer = re.sub(r"\b\d{1,2}:\d{2}:\d{2}\b", "", answer)
            # Collapse multiple spaces/newlines introduced by removals
            answer = re.sub(r"[ \t]{2,}", " ", answer)
            answer = re.sub(r"\n{3,}", "\n\n", answer)
            answer = answer.strip()
        except Exception:
            pass

        # Extract sources from context and answer
        sources = self._extract_sources(context, answer)

        # Extract similarity scores from retrieved chunks for confidence calculation
        similarity_scores = []
        if retrieved_chunks:
            for chunk in retrieved_chunks:
                if hasattr(chunk, "similarity_score") and chunk.similarity_score:
                    similarity_scores.append(chunk.similarity_score)

        # Calculate confidence based on actual quality metrics
        confidence = self._calculate_confidence(
            context=context,
            tokens_used=tokens_used,
            retrieved_chunks=retrieved_chunks,
            similarity_scores=similarity_scores,
        )
        # If the LLM explicitly states it lacks sufficient information,
        # treat this as no-context: clear sources and set confidence to 0.0
        try:
            answer_lower = (answer or "").lower()
        except Exception:
            answer_lower = ""

        insufficient_pattern = (
            "i don't have" in answer_lower
            or "i do not have" in answer_lower
            or "i don't have sufficient" in answer_lower
            or "i do not have sufficient" in answer_lower
            or "no relevant context" in answer_lower
            or "no relevant information" in answer_lower
            or "i don't have this information" in answer_lower
            or "i don't have relevant" in answer_lower
        )

        if insufficient_pattern:
            sources = []
            confidence = 0.0

        response_obj = SynthesisResponse(
            answer=answer,
            sources=sources,
            confidence=confidence,
            tokens_used=tokens_used,
        )
        
        # Store in cache for future similar queries
        self._store_response_cache(query, context, response_obj)
        
        return response_obj


    def synthesize_streaming(
        self,
        query: str,
        context: str,
        conversation_history: Optional[list[dict]] = None,
        max_tokens: int = Config.LLM_MAX_TOKENS,
    ) -> Generator[str, None, None]:
        """Generate response with streaming."""
        headers = {
            "Authorization": f"Bearer {self.api_key}",
            "Content-Type": "application/json",
        }

        messages = [
            {"role": "system", "content": self._build_system_prompt()},
            {
                "role": "user",
                "content": self._build_user_message(query, context, conversation_history),
            },
        ]

        data = {
            "model": self.model,
            "messages": messages,
            "temperature": self.temperature,
            "max_tokens": max_tokens,
            "stream": True,
        }

        response = requests.post(
            f"{self.base_url}/chat/completions",
            headers=headers,
            json=data,
            stream=True,
        )
        response.raise_for_status()

        for line in response.iter_lines():
            if line:
                line = line.decode("utf-8")
                if line.startswith("data: "):
                    line = line[6:]
                    if line == "[DONE]":
                        break
                    try:
                        chunk = json.loads(line)
                        delta = chunk.get("choices", [{}])[0].get("delta", {})
                        content = delta.get("content", "")
                        if content:
                            try:
                                # Remove timestamps from streaming chunks as well
                                content = re.sub(r"\(\d{1,2}:\d{2}:\d{2}\)", "", content)
                                content = re.sub(r"Timestamp:\s*\d{1,2}:\d{2}:\d{2}", "", content, flags=re.IGNORECASE)
                                content = re.sub(r"\b\d{1,2}:\d{2}:\d{2}\b", "", content)
                                content = re.sub(r"[ \t]{2,}", " ", content)
                                content = content.strip()
                            except Exception:
                                pass

                            if content:
                                yield content
                    except json.JSONDecodeError:
                        continue

    @staticmethod
    def _extract_sources(context: str, answer: str) -> list[str]:
        """Extract source references from context and answer."""
        sources = []
        # Look for file names in context
        import re

        pattern = r"Source: ([^\n]+)"
        matches = re.findall(pattern, context)
        return list(set(matches))

    @staticmethod
    def _calculate_confidence(
        context: str,
        tokens_used: Optional[dict],
        retrieved_chunks: Optional[list] = None,
        similarity_scores: Optional[list[float]] = None,
    ) -> float:
        """Calculate confidence based on actual quality metrics.
        
        Confidence reflects:
        - Relevance quality (similarity scores)
        - Coverage (number of good results)
        - Grounding (how much LLM extrapolated vs. quoted)
        - Hallucination risk (content length and token usage)
        
        Range: 0.15 (no context) to ~0.80 (excellent match)
        """
        # Base: No context = very low confidence
        if not context or len(context) < 50:
            return 0.15

        # 1. Similarity Score Quality (40% weight)
        similarity_confidence = 0.3  # Conservative base
        if similarity_scores and len(similarity_scores) > 0:
            avg_similarity = sum(similarity_scores) / len(similarity_scores)
            # Map similarity (0-1) to confidence contribution (0-0.4)
            similarity_confidence = min(0.4, avg_similarity * 0.4)

        # 2. Coverage (30% weight)
        coverage_confidence = 0.2
        if retrieved_chunks:
            # Count chunks with reasonable similarity (>0.3)
            good_chunks = sum(
                1
                for chunk in retrieved_chunks
                if hasattr(chunk, "similarity_score")
                and chunk.similarity_score
                and chunk.similarity_score > 0.3
            )
            # Requested amount is typically 5
            requested = 5
            coverage_ratio = min(1.0, good_chunks / requested) if requested > 0 else 0
            coverage_confidence = coverage_ratio * 0.3

        # 3. LLM Grounding (20% weight)
        # If LLM used many tokens, likely it was synthesizing/making up
        # If it used fewer tokens, likely it was quoting context directly
        grounding_confidence = 0.15
        if tokens_used:
            completion_tokens = tokens_used.get("completion_tokens", 0)
            # Estimate context tokens (rough: 4 chars per token)
            context_tokens = len(context) / 4
            
            if context_tokens > 0:
                # Token ratio: completion / context
                # Lower ratio = more grounded (copying context)
                # Higher ratio = more synthesis (making up)
                token_ratio = min(1.0, completion_tokens / max(context_tokens, 1))
                # If ratio < 0.5, high confidence (well grounded)
                # If ratio > 2.0, low confidence (lots of synthesis)
                grounding_confidence = max(0.0, 0.2 * (1 - min(1.0, token_ratio / 2)))

        # 4. No hallucination indicator (10% weight)
        # Longer context gives LLM more to reference, reducing hallucination risk
        hallucination_confidence = 0.1
        if context and len(context) > 200:
            hallucination_confidence = 0.1
        elif context and len(context) > 100:
            hallucination_confidence = 0.05

        total_confidence = (
            similarity_confidence + coverage_confidence + grounding_confidence + hallucination_confidence
        )

        return min(1.0, max(0.15, total_confidence))

    def generate_summary(
        self, conversation_turns: list[dict], max_tokens: int = 500
    ) -> str:
        """Generate summary of conversation."""
        headers = {
            "Authorization": f"Bearer {self.api_key}",
            "Content-Type": "application/json",
        }

        # Build conversation text
        conv_text = "\n".join(
            [f"{turn['role'].capitalize()}: {turn['content']}" for turn in conversation_turns]
        )

        messages = [
            {
                "role": "system",
                "content": "You are a summarization assistant. Provide a concise summary of the conversation.",
            },
            {
                "role": "user",
                "content": f"Please summarize this conversation:\n\n{conv_text}",
            },
        ]

        data = {
            "model": self.model,
            "messages": messages,
            "temperature": 0.5,
            "max_tokens": max_tokens,
        }

        response = requests.post(
            f"{self.base_url}/chat/completions",
            headers=headers,
            json=data,
        )
        response.raise_for_status()

        return response.json()["choices"][0]["message"]["content"]
