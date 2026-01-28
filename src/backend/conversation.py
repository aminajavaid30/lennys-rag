"""Multi-turn conversation management module."""

import uuid
from dataclasses import dataclass, field
from datetime import datetime
from typing import Optional

from config import Config
from vector_db import SupabaseVectorDB
from synthesis import SynthesisEngine


@dataclass
class ConversationTurn:
    """A single turn in a conversation."""

    role: str  # "user" or "assistant"
    content: str
    timestamp: datetime = field(default_factory=datetime.now)
    metadata: dict = field(default_factory=dict)

    def to_dict(self) -> dict:
        """Convert to dictionary."""
        return {
            "role": self.role,
            "content": self.content,
            "timestamp": self.timestamp.isoformat(),
            "metadata": self.metadata,
        }


class ConversationManager:
    """Manages multi-turn conversations with context maintenance."""

    def __init__(
        self,
        session_id: Optional[str] = None,
        vector_db: Optional[SupabaseVectorDB] = None,
        max_history: int = Config.MAX_CONVERSATION_HISTORY,
    ):
        """Initialize conversation manager."""
        self.session_id = session_id or str(uuid.uuid4())
        self.vector_db = vector_db or SupabaseVectorDB()
        self.max_history = max_history
        self.turns: list[ConversationTurn] = []
        self._load_history()

    def _load_history(self) -> None:
        """Load conversation history from database."""
        if not self.vector_db:
            return

        try:
            history = self.vector_db.get_conversation_history(
                self.session_id, limit=self.max_history
            )
            for turn in history:
                conv_turn = ConversationTurn(
                    role=turn.get("role", "user"),
                    content=turn.get("content", ""),
                    metadata=turn.get("metadata", {}),
                )
                self.turns.append(conv_turn)
        except Exception as e:
            print(f"Error loading conversation history: {e}")

    def add_turn(
        self,
        role: str,
        content: str,
        metadata: Optional[dict] = None,
        persist: bool = True,
    ) -> ConversationTurn:
        """Add a turn to the conversation."""
        turn = ConversationTurn(
            role=role,
            content=content,
            metadata=metadata or {},
        )
        self.turns.append(turn)

        if persist and self.vector_db:
            try:
                self.vector_db.store_conversation(
                    self.session_id,
                    role,
                    content,
                    metadata,
                )
            except Exception as e:
                print(f"Error persisting conversation: {e}")

        return turn

    def get_history(self, last_n: Optional[int] = None) -> list[dict]:
        """Get conversation history."""
        turns = self.turns if last_n is None else self.turns[-last_n:]
        return [turn.to_dict() for turn in turns]

    def get_context_for_retrieval(self) -> Optional[list[dict]]:
        """Get conversation context for use in retrieval."""
        if len(self.turns) <= 1:
            return None

        return [
            {"role": turn.role, "content": turn.content}
            for turn in self.turns[-Config.CONVERSATION_SUMMARY_THRESHOLD :]
        ]

    def should_summarize(self) -> bool:
        """Check if conversation should be summarized."""
        return len(self.turns) > Config.CONVERSATION_SUMMARY_THRESHOLD

    def summarize(self, synthesis_engine: SynthesisEngine) -> str:
        """Generate summary of conversation."""
        if len(self.turns) < 2:
            return ""

        # Get only the user queries and assistant responses
        relevant_turns = [
            {"role": turn.role, "content": turn.content} for turn in self.turns
        ]

        return synthesis_engine.generate_summary(relevant_turns)

    def reset(self, persist: bool = True) -> None:
        """Reset conversation."""
        self.turns = []
        if persist and self.vector_db:
            try:
                self.vector_db.delete_conversation(self.session_id)
            except Exception as e:
                print(f"Error resetting conversation: {e}")

    def export_for_analysis(self) -> dict:
        """Export conversation for analysis or logging."""
        return {
            "session_id": self.session_id,
            "turn_count": len(self.turns),
            "timestamp": datetime.now().isoformat(),
            "turns": self.get_history(),
        }

    @property
    def conversation_length(self) -> int:
        """Get number of turns in conversation."""
        return len(self.turns)

    @property
    def last_user_message(self) -> Optional[str]:
        """Get the last user message."""
        for turn in reversed(self.turns):
            if turn.role == "user":
                return turn.content
        return None

    @property
    def last_assistant_message(self) -> Optional[str]:
        """Get the last assistant message."""
        for turn in reversed(self.turns):
            if turn.role == "assistant":
                return turn.content
        return None

    def format_for_display(self) -> str:
        """Format conversation for display."""
        formatted = f"Conversation {self.session_id}\n"
        formatted += "=" * 60 + "\n\n"

        for i, turn in enumerate(self.turns, 1):
            role_display = "🧑 User" if turn.role == "user" else "🤖 Assistant"
            formatted += f"{i}. {role_display} ({turn.timestamp.strftime('%H:%M:%S')})\n"
            formatted += f"{turn.content}\n\n"

        return formatted
