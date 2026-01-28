"""Transcript ingestion and chunking module."""

import re
from dataclasses import dataclass
from pathlib import Path
from typing import Generator, Optional
from tqdm import tqdm

from config import Config


@dataclass
class TranscriptChunk:
    """Represents a chunk of transcript."""

    content: str
    source_file: str
    speaker: str
    content_timestamp: str
    token_count: int
    chunk_index: int
    topic_keywords: str = ""  # New: semantic topic tags

    def to_dict(self) -> dict:
        """Convert to dictionary for storage."""
        return {
            "content": self.content,
            "source_file": self.source_file,
            "speaker": self.speaker,
            "content_timestamp": self.content_timestamp,
            "token_count": self.token_count,
            "chunk_index": self.chunk_index,
            "topic_keywords": self.topic_keywords,
            "metadata": {
                "source_file": self.source_file,
                "speaker": self.speaker,
                "content_timestamp": self.content_timestamp,
                "chunk_index": self.chunk_index,
                "topic_keywords": self.topic_keywords,
            },
        }


class TranscriptIngester:
    """Handles ingestion and chunking of interview transcripts."""

    # Pattern 1: With timestamps (HH:MM:SS) - preferred format
    SPEAKER_PATTERN_WITH_TIMESTAMP = re.compile(r"^([A-Za-z\s\.\&\+\-]+?)\s*\((\d{2}:\d{2}:\d{2})\):\s*")
    
    # Pattern 2: Without timestamps - fallback for files that only have speaker names
    SPEAKER_PATTERN_NO_TIMESTAMP = re.compile(r"^([A-Za-z\s\.\&\+\-]+?):\s*")


    # Topic keywords for semantic detection (help identify topic boundaries)
    TOPIC_KEYWORDS = {
        "product_management": ["PM", "product manager", "product management", "roadmap", "features", "requirements", "product sense"],
        "growth": ["growth", "acquisition", "retention", "monetization", "viral", "scalability", "metrics"],
        "execution": ["execution", "shipping", "speed", "fast", "productivity", "workflow", "process"],
        "strategy": ["strategy", "vision", "mission", "planning", "goals", "OKR", "roadmap"],
        "hiring": ["hiring", "recruiting", "interview", "candidate", "team", "talent"],
        "leadership": ["leadership", "management", "delegation", "feedback", "culture", "organization"],
        "values": ["values", "career", "fulfillment", "alignment", "meaningful", "purpose", "happiness"],
        "decision_making": ["decision", "framework", "choices", "advice", "curiosity", "loop"],
        "fundraising": ["funding", "investor", "raise", "venture", "capital", "Series A", "Series B"],
        "ai": ["AI", "artificial intelligence", "machine learning", "LLM", "GPT", "models"],
    }

    def __init__(self, chunk_size: int = Config.CHUNK_SIZE, chunk_overlap: int = Config.CHUNK_OVERLAP):
        """Initialize ingester."""
        self.chunk_size = chunk_size
        self.chunk_overlap = chunk_overlap
        self.sentences_cache = {}

    @staticmethod
    def _count_tokens(text: str) -> int:
        """Estimate token count (rough approximation: ~1 token per 4 chars)."""
        return max(1, len(text) // 4)

    def _detect_topic_keywords(self, text: str) -> str:
        """Detect main topic keywords in text."""
        text_lower = text.lower()
        detected_topics = []
        
        for topic, keywords in self.TOPIC_KEYWORDS.items():
            for keyword in keywords:
                if keyword.lower() in text_lower:
                    detected_topics.append(topic)
                    break
        
        return ", ".join(set(detected_topics)) if detected_topics else "general"

    def _split_into_sentences(self, text: str) -> list[str]:
        """Split text into sentences while preserving structure."""
        # Split on common sentence endings but preserve the punctuation
        sentences = re.split(r"(?<=[.!?])\s+", text)
        return [s.strip() for s in sentences if s.strip()]

    def _parse_speaker_segment(
        self, line: str
    ) -> tuple[Optional[str], Optional[str], str]:
        """Parse speaker name and timestamp from a line.
        
        Supports two formats:
        1. With timestamp: Speaker Name (HH:MM:SS): content
        2. Without timestamp: Speaker Name: content (uses default timestamp 00:00:00)
        """
        # Try pattern with timestamp first
        match = self.SPEAKER_PATTERN_WITH_TIMESTAMP.match(line)
        if match:
            speaker = match.group(1).strip()
            content_timestamp = match.group(2)
            content = line[match.end():]
            return speaker, content_timestamp, content
        
        # Try pattern without timestamp (fallback for files like Adriel Frederick.txt)
        match = self.SPEAKER_PATTERN_NO_TIMESTAMP.match(line)
        if match:
            speaker = match.group(1).strip()
            # Use default timestamp for files without timestamps
            content_timestamp = "00:00:00"
            content = line[match.end():]
            return speaker, content_timestamp, content
        
        # No speaker pattern matched
        return None, None, line

    def _detect_topic_shift(self, prev_text: str, curr_text: str) -> bool:
        """Detect if there's a significant topic shift between two segments.
        
        Returns True if topics appear to be different (for potential chunk boundary).
        """
        prev_topics = set(self._detect_topic_keywords(prev_text).split(", "))
        curr_topics = set(self._detect_topic_keywords(curr_text).split(", "))
        
        # If they share no common topics, might be a shift
        # But only use as soft signal, not hard boundary
        return len(prev_topics & curr_topics) == 0

    def _chunk_by_speaker_segments(
        self, content: str, source_file: str
    ) -> Generator[TranscriptChunk, None, None]:
        """Chunk transcript by speaker segments with semantic awareness.
        
        Strategy:
        1. Primary: Split by speaker boundaries (conversation structure)
        2. Secondary: Detect topic shifts within speaker segments
        3. Merge: Combine segments until reaching chunk_size
        4. Semantic: Track topic keywords for better matching
        """
        lines = content.strip().split("\n")
        current_chunk_lines = []
        current_chunk_tokens = 0
        current_speaker = None
        current_timestamp = None
        chunk_index = 0
        chunk_topics = []

        for line in lines:
            if not line.strip():
                continue

            speaker, content_timestamp, text = self._parse_speaker_segment(line)

            if speaker:
                # We found a new speaker segment
                line_tokens = self._count_tokens(text)
                topic = self._detect_topic_keywords(text)

                # Check if adding this segment would exceed chunk size
                if (
                    current_chunk_tokens + line_tokens > self.chunk_size
                    and current_chunk_lines
                ):
                    # Yield current chunk with topic keywords
                    chunk_content = "\n".join(current_chunk_lines)
                    yield TranscriptChunk(
                        content=chunk_content,
                        source_file=source_file,
                        speaker=current_speaker or "Unknown",
                        content_timestamp=current_timestamp or "00:00:00",
                        token_count=current_chunk_tokens,
                        chunk_index=chunk_index,
                        topic_keywords=", ".join(set(chunk_topics)) if chunk_topics else "general",
                    )
                    chunk_index += 1

                    # Start new chunk (with overlap)
                    overlap_text = "\n".join(
                        current_chunk_lines[-1:] if current_chunk_lines else []
                    )
                    current_chunk_lines = [overlap_text, line] if overlap_text else [line]
                    current_chunk_tokens = (
                        self._count_tokens(overlap_text) + line_tokens
                    )
                    chunk_topics = [topic] if topic else []
                else:
                    current_chunk_lines.append(line)
                    current_chunk_tokens += line_tokens
                    if topic:
                        chunk_topics.append(topic)

                current_speaker = speaker
                current_timestamp = content_timestamp
            else:
                # Continuation of previous segment
                if current_chunk_lines:
                    current_chunk_lines[-1] += "\n" + line
                    current_chunk_tokens += self._count_tokens(line)

        # Yield remaining chunk
        if current_chunk_lines and current_chunk_tokens > Config.MIN_CHUNK_SIZE:
            chunk_content = "\n".join(current_chunk_lines)
            yield TranscriptChunk(
                content=chunk_content,
                source_file=source_file,
                speaker=current_speaker or "Unknown",
                content_timestamp=current_timestamp or "00:00:00",
                token_count=current_chunk_tokens,
                chunk_index=chunk_index,
                topic_keywords=", ".join(set(chunk_topics)) if chunk_topics else "general",
            )

    def ingest_file(self, file_path: Path) -> Generator[TranscriptChunk, None, None]:
        """Ingest a single transcript file."""
        try:
            content = file_path.read_text(encoding="utf-8")
            chunk_count = 0
            for chunk in self._chunk_by_speaker_segments(content, file_path.name):
                chunk_count += 1
                yield chunk
            print(f"  ✓ {file_path.name}: Generated {chunk_count} chunks")
        except Exception as e:
            print(f"❌ Error ingesting {file_path.name}: {e}")
            import traceback
            traceback.print_exc()

    def ingest_directory(
        self, directory: Path, use_progress: bool = True
    ) -> Generator[TranscriptChunk, None, None]:
        """Ingest all transcripts from a directory."""
        files = sorted(directory.glob("*.txt"))
        print(f"Found {len(files)} transcript files to ingest:")
        for f in files:
            print(f"  - {f.name}")
        
        iterator = tqdm(files, desc="Ingesting files") if use_progress else files

        for file_path in iterator:
            print(f"Processing: {file_path.name}")
            yield from self.ingest_file(file_path)

    def ingest_batch(
        self, directory: Path, batch_size: int = 100
    ) -> Generator[list[TranscriptChunk], None, None]:
        """Ingest files and yield batches of chunks."""
        batch = []
        for chunk in self.ingest_directory(directory):
            batch.append(chunk)
            if len(batch) >= batch_size:
                yield batch
                batch = []
        if batch:
            yield batch
