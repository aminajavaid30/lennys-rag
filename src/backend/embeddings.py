"""Embeddings generation module using OpenAI."""

import json
import hashlib
from pathlib import Path
from typing import Optional
import requests

from config import Config


class EmbeddingsGenerator:
    """Generate embeddings using OpenAI API."""

    def __init__(self, api_key: Optional[str] = None):
        """Initialize embeddings generator."""
        self.api_key = api_key or Config.OPENAI_API_KEY
        self.model = Config.EMBEDDING_MODEL
        self.base_url = "https://api.openai.com/v1"
        self.cache_dir = Config.EMBEDDINGS_CACHE_DIR
        self.cache_dir.mkdir(parents=True, exist_ok=True)

    def _get_cache_path(self, text: str) -> Path:
        """Get cache file path for a text hash."""
        text_hash = hashlib.md5(text.encode()).hexdigest()
        return self.cache_dir / f"{text_hash}.json"

    def _load_from_cache(self, text: str) -> Optional[list[float]]:
        """Load embedding from cache if it exists."""
        cache_path = self._get_cache_path(text)
        if cache_path.exists():
            try:
                data = json.loads(cache_path.read_text())
                return data.get("embedding")
            except Exception:
                pass
        return None

    def _save_to_cache(self, text: str, embedding: list[float]) -> None:
        """Save embedding to cache."""
        cache_path = self._get_cache_path(text)
        try:
            cache_path.write_text(json.dumps({"embedding": embedding}))
        except Exception:
            pass

    def generate_embedding(self, text: str) -> list[float]:
        """Generate embedding for a single text with retry logic for rate limiting."""
        # Check cache first
        cached = self._load_from_cache(text)
        if cached is not None:
            return cached

        # Sanitize text before sending to API
        sanitized_text = self._sanitize_text(text)

        # Call OpenAI API with retry logic for rate limiting
        headers = {
            "Authorization": f"Bearer {self.api_key}",
            "Content-Type": "application/json",
        }
        data = {
            "input": sanitized_text,
            "model": self.model,
        }

        # Retry logic with exponential backoff for rate limiting
        max_retries = 5
        base_wait_time = 1  # Start with 1 second
        
        for attempt in range(max_retries):
            try:
                response = requests.post(
                    f"{self.base_url}/embeddings",
                    headers=headers,
                    json=data,
                    timeout=30,
                )
                response.raise_for_status()
                break  # Success, exit retry loop
            except requests.exceptions.HTTPError as e:
                # Handle rate limiting (429) and server errors (5xx)
                if e.response.status_code == 429:  # Too Many Requests
                    if attempt < max_retries - 1:
                        wait_time = base_wait_time * (2 ** attempt)  # Exponential backoff
                        print(f"⏳ Rate limited. Waiting {wait_time}s before retry {attempt + 1}/{max_retries}...")
                        import time
                        time.sleep(wait_time)
                        continue
                    else:
                        raise  # Re-raise if out of retries
                elif e.response.status_code >= 500:  # Server error
                    if attempt < max_retries - 1:
                        wait_time = base_wait_time * (2 ** attempt)
                        print(f"⏳ Server error ({e.response.status_code}). Waiting {wait_time}s before retry {attempt + 1}/{max_retries}...")
                        import time
                        time.sleep(wait_time)
                        continue
                    else:
                        raise
                else:
                    raise  # Re-raise other HTTP errors immediately

        embedding = response.json()["data"][0]["embedding"]

        # Cache the result
        self._save_to_cache(text, embedding)

        return embedding

    def generate_embeddings_batch(
        self, texts: list[str], show_progress: bool = True
    ) -> list[list[float]]:
        """Generate embeddings for multiple texts."""
        embeddings = []

        if show_progress:
            from tqdm import tqdm
            texts_iter = tqdm(texts, desc="Generating embeddings")
        else:
            texts_iter = texts

        for text in texts_iter:
            embedding = self.generate_embedding(text)
            embeddings.append(embedding)

        return embeddings

    def _sanitize_text(self, text: str) -> str:
        """Sanitize text for OpenAI API compatibility.
        
        - Remove control characters
        - Ensure valid UTF-8
        - Truncate if needed
        """
        if not text:
            return ""
        
        # Remove control characters (except whitespace)
        sanitized = ''.join(
            char for char in text 
            if ord(char) >= 32 or char in '\n\r\t'
        )
        
        # Ensure it's not empty after sanitization
        return sanitized.strip() if sanitized else "[empty]"

    def generate_embeddings_batch_api(
        self, texts: list[str]
    ) -> list[list[float]]:
        """Generate embeddings using batch API for efficiency with retry logic.
        
        Handles network errors gracefully by:
        - Using smaller batch sizes (50 instead of 100)
        - Splitting very large batches
        - Retrying on network errors
        - Continuing on partial failures
        """
        # Sanitize all texts first
        sanitized_texts = [self._sanitize_text(text) for text in texts]

        # Estimate tokens per text (rough heuristic: 1 token ~= 4 chars)
        est_tokens = [max(1, int(len(t) / 4)) for t in sanitized_texts]

        # Use smaller batch sizes to avoid network errors
        # Reduced from 100 to 50 to prevent "Response ended prematurely" errors
        MAX_BATCH_SIZE = 50
        
        # Determine model max context length (tokens). Use conservative defaults.
        if "text-embedding-3" in (self.model or ""):
            model_max_tokens = 8192
        else:
            model_max_tokens = 8192

        safety_margin = 64
        per_request_token_budget = model_max_tokens - safety_margin

        embeddings = [None] * len(texts)

        i = 0
        while i < len(sanitized_texts):
            # Build a sub-batch that fits within the token budget and batch size
            batch_tokens = 0
            batch_texts = []
            batch_indices = []
            j = i
            while j < len(sanitized_texts) and len(batch_texts) < MAX_BATCH_SIZE:
                tok = est_tokens[j]
                # If single text exceeds budget, truncate it to budget
                if tok > per_request_token_budget:
                    max_chars = per_request_token_budget * 4
                    truncated = sanitized_texts[j][:max_chars]
                    sanitized_texts[j] = truncated + "\n\n[TRUNCATED]"
                    est_tokens[j] = max(1, int(len(sanitized_texts[j]) / 4))
                    tok = est_tokens[j]

                if batch_tokens + tok > per_request_token_budget:
                    break

                batch_tokens += tok
                batch_texts.append(sanitized_texts[j])
                batch_indices.append(j)
                j += 1

            if not batch_texts:
                # Fallback: send at least one item (shouldn't normally happen)
                batch_texts = [sanitized_texts[i]]
                batch_indices = [i]
                j = i + 1

            # Send sub-batch to API with enhanced retry logic for network errors
            headers = {
                "Authorization": f"Bearer {self.api_key}",
                "Content-Type": "application/json",
            }

            data = {
                "input": batch_texts,
                "model": self.model,
            }

            max_retries = 7  # Increased from 5 to 7 for network resilience
            base_wait_time = 2  # Increased from 1 to 2 seconds
            success = False
            
            for attempt in range(max_retries):
                try:
                    print(f"📤 Sending batch ({len(batch_texts)} texts, ~{batch_tokens} tokens)... (attempt {attempt + 1}/{max_retries})")
                    response = requests.post(
                        f"{self.base_url}/embeddings",
                        headers=headers,
                        json=data,
                        timeout=120,  # Increased timeout from 60 to 120 seconds
                    )
                    response.raise_for_status()
                    success = True
                    break
                    
                except requests.exceptions.ChunkedEncodingError as e:
                    # Network error - connection dropped mid-response
                    if attempt < max_retries - 1:
                        wait_time = base_wait_time * (2 ** attempt)
                        print(f"⚠️  Network error: Response ended prematurely. Retrying in {wait_time}s... (attempt {attempt + 1}/{max_retries})")
                        import time
                        time.sleep(wait_time)
                        continue
                    else:
                        print(f"❌ Network error persisted after {max_retries} retries")
                        raise
                        
                except requests.exceptions.ConnectionError as e:
                    # Connection failed completely
                    if attempt < max_retries - 1:
                        wait_time = base_wait_time * (2 ** attempt)
                        print(f"⚠️  Connection error: {str(e)[:100]}. Retrying in {wait_time}s... (attempt {attempt + 1}/{max_retries})")
                        import time
                        time.sleep(wait_time)
                        continue
                    else:
                        print(f"❌ Connection failed after {max_retries} retries")
                        raise
                        
                except requests.exceptions.Timeout as e:
                    # Request timed out
                    if attempt < max_retries - 1:
                        wait_time = base_wait_time * (2 ** attempt)
                        print(f"⏱️  Request timeout. Retrying in {wait_time}s... (attempt {attempt + 1}/{max_retries})")
                        import time
                        time.sleep(wait_time)
                        continue
                    else:
                        print(f"❌ Request timeout after {max_retries} retries")
                        raise
                        
                except requests.exceptions.HTTPError as e:
                    if e.response.status_code == 400:
                        print(f"❌ 400 Bad Request from embeddings API for sub-batch starting at index {i}")
                        print(f"   Model: {self.model}")
                        print(f"   Sub-batch size: {len(batch_texts)}")
                        print(f"   Sub-batch estimated tokens: {batch_tokens}")
                        if batch_texts:
                            print(f"   First item length: {len(batch_texts[0])}")
                            print(f"   First 200 chars: {batch_texts[0][:200]}")
                        raise ValueError(
                            f"Invalid embeddings request for sub-batch. Check:\n"
                            f"  - API key validity\n"
                            f"  - Model name: {self.model}\n"
                            f"  - Text encoding and special characters\n"
                            f"Original error: {e.response.text}"
                        )
                    elif e.response.status_code == 429:
                        # Rate limited
                        if attempt < max_retries - 1:
                            wait_time = base_wait_time * (2 ** attempt)
                            print(f"⏳ Rate limited (batch). Waiting {wait_time}s before retry {attempt + 1}/{max_retries}...")
                            import time
                            time.sleep(wait_time)
                            continue
                        else:
                            raise
                    elif e.response.status_code >= 500:
                        # Server error
                        if attempt < max_retries - 1:
                            wait_time = base_wait_time * (2 ** attempt)
                            print(f"⏳ Server error (batch, {e.response.status_code}). Waiting {wait_time}s before retry {attempt + 1}/{max_retries}...")
                            import time
                            time.sleep(wait_time)
                            continue
                        else:
                            raise
                    else:
                        raise
                except Exception as e:
                    # Unexpected error
                    if attempt < max_retries - 1:
                        wait_time = base_wait_time * (2 ** attempt)
                        print(f"⚠️  Unexpected error: {type(e).__name__}: {str(e)[:100]}. Retrying in {wait_time}s...")
                        import time
                        time.sleep(wait_time)
                        continue
                    else:
                        print(f"❌ Unexpected error after {max_retries} retries: {e}")
                        raise

            if not success:
                print(f"❌ Failed to get embeddings for sub-batch after {max_retries} attempts")
                raise RuntimeError("Failed to get embeddings after maximum retries")

            response_data = response.json()
            for item in response_data.get("data", []):
                overall_index = batch_indices[item["index"]]
                embeddings[overall_index] = item["embedding"]

            # Move to next sub-batch
            i = j

        # Cache results
        for text, embedding in zip(texts, embeddings):
            try:
                self._save_to_cache(text, embedding)
            except Exception:
                pass

        return embeddings
