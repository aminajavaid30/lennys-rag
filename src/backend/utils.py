"""Utilities module for RAG pipeline."""

import json
from pathlib import Path
from datetime import datetime
from typing import Optional, Any


class RAGLogger:
    """Logging utility for RAG operations."""

    def __init__(self, log_dir: Path = Path("logs")):
        """Initialize logger."""
        self.log_dir = log_dir
        self.log_dir.mkdir(exist_ok=True)

    def log_query(self, session_id: str, query: str, response: dict) -> None:
        """Log a query and response."""
        log_file = self.log_dir / f"{session_id}_queries.jsonl"
        entry = {
            "content_timestamp": datetime.now().isoformat(),
            "query": query,
            "response": response,
        }
        with open(log_file, "a") as f:
            f.write(json.dumps(entry) + "\n")

    def log_session(self, session_data: dict) -> None:
        """Log session data."""
        log_file = self.log_dir / f"{session_data['session_id']}_session.json"
        with open(log_file, "w") as f:
            json.dump(session_data, f, indent=2)


class ContextBuilder:
    """Utility for building context from retrieval results."""

    @staticmethod
    def build_qa_context(
        retrieved_results: list[dict],
        include_metadata: bool = True,
        max_tokens: int = 2000,
    ) -> str:
        """Build Q&A context from retrieval results."""
        context_parts = []
        token_count = 0

        for i, result in enumerate(retrieved_results, 1):
            if token_count >= max_tokens:
                break

            part = f"\n[Source {i}] {result.get('source_file', 'Unknown')} - {result.get('speaker', 'Unknown')} ({result.get('content_timestamp', '00:00:00')})\n"
            part += result.get("content", "")

            if include_metadata and "metadata" in result:
                part += f"\n(Timestamp: {result['metadata'].get('content_timestamp', 'N/A')})"

            context_parts.append(part)
            # Rough token estimation
            token_count += len(part) // 4

        return "\n---\n".join(context_parts)

    @staticmethod
    def truncate_context(context: str, max_tokens: int = 3000) -> str:
        """Truncate context to fit token limit."""
        # Rough approximation: 1 token ≈ 4 characters
        max_chars = max_tokens * 4
        if len(context) > max_chars:
            context = context[:max_chars] + "\n... (truncated)"
        return context


class ResponseFormatter:
    """Utility for formatting RAG responses."""

    @staticmethod
    def format_for_display(response: dict) -> str:
        """Format response for console display."""
        output = "=" * 70 + "\n"
        output += f"Query: {response.get('query', 'N/A')}\n"
        output += "=" * 70 + "\n\n"

        output += f"Answer:\n{response.get('answer', 'No answer generated')}\n\n"

        output += f"Confidence: {response.get('confidence', 0):.2%}\n\n"

        # Show sources from retrieved chunks (if any)
        retrieved_chunks = response.get("retrieved_chunks", [])
        if retrieved_chunks:
            # Extract unique source files from retrieved chunks
            source_files = set()
            for chunk in retrieved_chunks:
                source_file = chunk.get("source_file", "")
                if source_file:
                    source_files.add(source_file)
            
            if source_files:
                output += f"Sources: {' '.join(sorted(source_files))}\n\n"

        return output

    @staticmethod
    def format_for_json(response: dict) -> str:
        """Format response as JSON."""
        return json.dumps(response, indent=2, default=str)

    @staticmethod
    def format_markdown(response: dict) -> str:
        """Format response as markdown."""
        md = f"# Response to Query\n\n"
        md += f"**Query:** {response.get('query', 'N/A')}\n\n"

        md += "## Answer\n\n"
        md += f"{response.get('answer', 'No answer generated')}\n\n"

        md += "## Metadata\n\n"
        md += f"- **Confidence:** {response.get('confidence', 0):.2%}\n"
        md += f"- **Session ID:** {response.get('session_id', 'N/A')}\n"

        if response.get("sources"):
            md += "\n## Sources\n\n"
            for source in response.get("sources", []):
                md += f"- {source}\n"

        return md


class MetricsTracker:
    """Track metrics for RAG pipeline."""

    def __init__(self):
        """Initialize metrics tracker."""
        self.queries_processed = 0
        self.total_retrieval_time = 0.0
        self.total_synthesis_time = 0.0
        self.average_chunks_retrieved = 0.0
        self.sessions_created = 0

    def record_query(self, retrieval_time: float, synthesis_time: float, chunks_count: int) -> None:
        """Record a query's metrics."""
        self.queries_processed += 1
        self.total_retrieval_time += retrieval_time
        self.total_synthesis_time += synthesis_time
        self.average_chunks_retrieved = (
            (self.average_chunks_retrieved * (self.queries_processed - 1) + chunks_count)
            / self.queries_processed
        )

    def get_metrics(self) -> dict:
        """Get current metrics."""
        return {
            "queries_processed": self.queries_processed,
            "avg_retrieval_time": (
                self.total_retrieval_time / self.queries_processed if self.queries_processed > 0 else 0
            ),
            "avg_synthesis_time": (
                self.total_synthesis_time / self.queries_processed if self.queries_processed > 0 else 0
            ),
            "avg_chunks_retrieved": self.average_chunks_retrieved,
            "sessions_created": self.sessions_created,
        }

    def reset(self) -> None:
        """Reset all metrics."""
        self.queries_processed = 0
        self.total_retrieval_time = 0.0
        self.total_synthesis_time = 0.0
        self.average_chunks_retrieved = 0.0
        self.sessions_created = 0


class InterviewIndexer:
    """Utility for indexing and searching available interviews."""

    def __init__(self, data_dir: Path):
        """Initialize indexer."""
        self.data_dir = data_dir
        self.index = self._build_index()

    def _build_index(self) -> dict:
        """Build index of available interviews."""
        index = {
            "total_files": 0,
            "speakers": set(),
            "file_list": [],
        }

        if self.data_dir.exists():
            for file in self.data_dir.glob("*.txt"):
                index["file_list"].append(file.name)
                index["total_files"] += 1

                # Extract speaker name from filename
                speaker = file.stem
                index["speakers"].add(speaker)

        index["speakers"] = sorted(list(index["speakers"]))
        return index

    def get_available_speakers(self) -> list[str]:
        """Get list of available speakers."""
        return self.index["speakers"]

    def get_total_files(self) -> int:
        """Get total number of interview files."""
        return self.index["total_files"]

    def search_by_speaker(self, speaker_name: str) -> list[str]:
        """Search for interviews by speaker name."""
        search_term = speaker_name.lower()
        return [f for f in self.index["file_list"] if search_term in f.lower()]

    def print_index_summary(self) -> str:
        """Print summary of available interviews."""
        summary = f"Interview Index Summary\n"
        summary += f"Total files: {self.get_total_files()}\n"
        summary += f"Total speakers: {len(self.get_available_speakers())}\n\n"
        summary += "Available speakers:\n"
        for speaker in self.get_available_speakers()[:10]:
            summary += f"  - {speaker}\n"
        if len(self.get_available_speakers()) > 10:
            summary += f"  ... and {len(self.get_available_speakers()) - 10} more\n"
        return summary
