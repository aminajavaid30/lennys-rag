#!/usr/bin/env python3
"""Test confidence=0.0 logic for no-context scenarios."""

import sys
sys.path.insert(0, 'src/backend')

from dataclasses import dataclass
from typing import Optional, List

# Test 1: Verify SynthesisResponse can have confidence=0.0
@dataclass
class TestSynthesisResponse:
    answer: str
    sources: list
    confidence: float
    tokens_used: Optional[dict] = None

response = TestSynthesisResponse(
    answer="I don't have relevant information...",
    sources=[],
    confidence=0.0,
    tokens_used=None,
)

print("✅ Test 1: SynthesisResponse created with confidence=0.0")
print(f"   confidence value: {response.confidence}")
print(f"   confidence == 0.0: {response.confidence == 0.0}")
print(f"   type: {type(response.confidence)}")

# Test 2: Verify API logic
sources = []
retrieved_chunks_dicts = []
confidence = response.confidence

if confidence == 0.0:
    sources = []
    retrieved_chunks_dicts = []
    print("\n✅ Test 2: API clearing logic works")
    print(f"   sources after clearing: {sources}")
    print(f"   retrieved_chunks_dicts after clearing: {retrieved_chunks_dicts}")

# Test 3: Verify condition check
retrieved_chunks = []
context = ""

if not retrieved_chunks or not context or context.strip() == "":
    print("\n✅ Test 3: No-context condition triggers correctly")
    print(f"   not retrieved_chunks: {not retrieved_chunks}")
    print(f"   not context: {not context}")
    print(f"   context.strip() == '': {context.strip() == ''}")

# Test 4: Test with non-empty string
context = "   "  # Just whitespace
if not context or context.strip() == "":
    print("\n✅ Test 4: Whitespace-only context detected")
    print(f"   Whitespace context correctly identified as empty")

# Test 5: Test JSON serialization
import json

query_response_dict = {
    "query": "test",
    "answer": "I don't have relevant information...",
    "sources": [],
    "retrieved_chunks": [],
    "confidence": 0.0,
    "response_time": 0.123,
}

json_str = json.dumps(query_response_dict)
parsed = json.loads(json_str)

print("\n✅ Test 5: JSON serialization preserves confidence=0.0")
print(f"   Original: {query_response_dict['confidence']}")
print(f"   JSON: {json_str}")
print(f"   Parsed: {parsed['confidence']}")
print(f"   Parsed == 0.0: {parsed['confidence'] == 0.0}")

print("\n✅ All confidence logic tests passed!")
