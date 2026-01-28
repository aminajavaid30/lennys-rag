"""Input validation module for production security."""

import re
from typing import Optional, Any
from dataclasses import dataclass


@dataclass
class ValidationResult:
    """Result of validation."""
    
    is_valid: bool
    error_message: Optional[str] = None
    sanitized_value: Optional[str] = None


class InputValidator:
    """Validate and sanitize user inputs for production."""

    # Maximum lengths
    MAX_QUERY_LENGTH = 5000
    MAX_CONTENT_LENGTH = 50000
    MAX_SESSION_ID_LENGTH = 36  # UUID length
    MAX_SPEAKER_LENGTH = 200
    MAX_ROLE_LENGTH = 20

    # Allowed roles
    ALLOWED_ROLES = {"user", "assistant", "system"}

    # SQL injection patterns
    SQL_INJECTION_PATTERNS = [
        r"(\bDROP\b|\bDELETE\b|\bUPDATE\b|\bINSERT\b|\bUNION\b|\bSELECT\b|\bEXEC\b|\bEXECUTE\b)",
        r"(--|;|\/\*|\*\/|xp_|sp_)",
        r"('|\"|\\\*)",
    ]

    # Script injection patterns
    SCRIPT_PATTERNS = [
        r"(<script|javascript:|onerror=|onclick=|on\w+\s*=)",
        r"(<iframe|<object|<embed|<img)",
    ]

    @classmethod
    def validate_query(cls, query: str) -> ValidationResult:
        """Validate user query."""
        if not query or not isinstance(query, str):
            return ValidationResult(
                is_valid=False,
                error_message="Query must be a non-empty string",
            )

        if len(query) > cls.MAX_QUERY_LENGTH:
            return ValidationResult(
                is_valid=False,
                error_message=f"Query too long (max {cls.MAX_QUERY_LENGTH} characters)",
            )

        sanitized = cls._sanitize_string(query)

        if cls._contains_injection_patterns(sanitized):
            return ValidationResult(
                is_valid=False,
                error_message="Query contains invalid patterns",
            )

        return ValidationResult(
            is_valid=True,
            sanitized_value=sanitized,
        )

    @classmethod
    def validate_content(cls, content: str) -> ValidationResult:
        """Validate content string."""
        if not content or not isinstance(content, str):
            return ValidationResult(
                is_valid=False,
                error_message="Content must be a non-empty string",
            )

        if len(content) > cls.MAX_CONTENT_LENGTH:
            return ValidationResult(
                is_valid=False,
                error_message=f"Content too long (max {cls.MAX_CONTENT_LENGTH} characters)",
            )

        sanitized = cls._sanitize_string(content)

        if cls._contains_script_patterns(sanitized):
            return ValidationResult(
                is_valid=False,
                error_message="Content contains invalid patterns",
            )

        return ValidationResult(
            is_valid=True,
            sanitized_value=sanitized,
        )

    @classmethod
    def validate_session_id(cls, session_id: str) -> ValidationResult:
        """Validate session ID (should be UUID format)."""
        if not session_id or not isinstance(session_id, str):
            return ValidationResult(
                is_valid=False,
                error_message="Session ID must be a non-empty string",
            )

        if len(session_id) > cls.MAX_SESSION_ID_LENGTH:
            return ValidationResult(
                is_valid=False,
                error_message=f"Session ID too long (max {cls.MAX_SESSION_ID_LENGTH} characters)",
            )

        # Check UUID format
        uuid_pattern = r"^[0-9a-f]{8}-[0-9a-f]{4}-[0-9a-f]{4}-[0-9a-f]{4}-[0-9a-f]{12}$"
        if not re.match(uuid_pattern, session_id, re.IGNORECASE):
            return ValidationResult(
                is_valid=False,
                error_message="Session ID must be a valid UUID",
            )

        return ValidationResult(is_valid=True)

    @classmethod
    def validate_role(cls, role: str) -> ValidationResult:
        """Validate conversation role."""
        if not role or not isinstance(role, str):
            return ValidationResult(
                is_valid=False,
                error_message="Role must be a non-empty string",
            )

        if len(role) > cls.MAX_ROLE_LENGTH:
            return ValidationResult(
                is_valid=False,
                error_message=f"Role too long (max {cls.MAX_ROLE_LENGTH} characters)",
            )

        if role.lower() not in cls.ALLOWED_ROLES:
            return ValidationResult(
                is_valid=False,
                error_message=f"Role must be one of {cls.ALLOWED_ROLES}",
            )

        return ValidationResult(is_valid=True)

    @classmethod
    def validate_speaker_name(cls, speaker: str) -> ValidationResult:
        """Validate speaker name."""
        if not speaker or not isinstance(speaker, str):
            return ValidationResult(
                is_valid=False,
                error_message="Speaker name must be a non-empty string",
            )

        if len(speaker) > cls.MAX_SPEAKER_LENGTH:
            return ValidationResult(
                is_valid=False,
                error_message=f"Speaker name too long (max {cls.MAX_SPEAKER_LENGTH} characters)",
            )

        sanitized = cls._sanitize_string(speaker)

        if cls._contains_injection_patterns(sanitized):
            return ValidationResult(
                is_valid=False,
                error_message="Speaker name contains invalid patterns",
            )

        return ValidationResult(
            is_valid=True,
            sanitized_value=sanitized,
        )

    @classmethod
    def validate_metadata(cls, metadata: dict) -> ValidationResult:
        """Validate metadata dictionary."""
        if not isinstance(metadata, dict):
            return ValidationResult(
                is_valid=False,
                error_message="Metadata must be a dictionary",
            )

        # Check depth (prevent deeply nested objects)
        if cls._get_dict_depth(metadata) > 5:
            return ValidationResult(
                is_valid=False,
                error_message="Metadata too deeply nested",
            )

        return ValidationResult(is_valid=True)

    @staticmethod
    def _sanitize_string(text: str) -> str:
        """Sanitize string by removing dangerous characters."""
        # Remove null bytes
        text = text.replace("\x00", "")

        # Normalize whitespace
        text = " ".join(text.split())

        return text.strip()

    @classmethod
    def _contains_injection_patterns(cls, text: str) -> bool:
        """Check if text contains SQL injection patterns."""
        text_upper = text.upper()
        for pattern in cls.SQL_INJECTION_PATTERNS:
            if re.search(pattern, text_upper, re.IGNORECASE):
                return True
        return False

    @classmethod
    def _contains_script_patterns(cls, text: str) -> bool:
        """Check if text contains script injection patterns."""
        for pattern in cls.SCRIPT_PATTERNS:
            if re.search(pattern, text, re.IGNORECASE):
                return True
        return False

    @staticmethod
    def _get_dict_depth(d: dict) -> int:
        """Get maximum depth of nested dictionary."""
        if not isinstance(d, dict):
            return 0
        if not d:
            return 1
        return 1 + max(
            InputValidator._get_dict_depth(v) if isinstance(v, dict) else 0
            for v in d.values()
        )


class RateLimiter:
    """Simple rate limiter for production."""

    def __init__(self, max_requests: int = 100, time_window: int = 60):
        """Initialize rate limiter."""
        self.max_requests = max_requests
        self.time_window = time_window
        self.requests = {}

    def is_allowed(self, identifier: str) -> bool:
        """Check if request is allowed."""
        import time

        current_time = time.time()

        if identifier not in self.requests:
            self.requests[identifier] = []

        # Remove old requests outside the time window
        self.requests[identifier] = [
            req_time
            for req_time in self.requests[identifier]
            if current_time - req_time < self.time_window
        ]

        if len(self.requests[identifier]) < self.max_requests:
            self.requests[identifier].append(current_time)
            return True

        return False

    def get_remaining(self, identifier: str) -> int:
        """Get remaining requests for identifier."""
        import time

        current_time = time.time()

        if identifier not in self.requests:
            return self.max_requests

        # Remove old requests
        self.requests[identifier] = [
            req_time
            for req_time in self.requests[identifier]
            if current_time - req_time < self.time_window
        ]

        return max(0, self.max_requests - len(self.requests[identifier]))
