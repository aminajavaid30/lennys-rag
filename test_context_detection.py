#!/usr/bin/env python3
"""Test the context detection fix."""

# Test the condition logic

# Simulate different context scenarios
test_cases = [
    ("", True, "Empty string"),
    ("No relevant context found.", True, "Default message from retrieval"),
    ("   ", True, "Whitespace only"),
    ("Some actual context here", False, "Real context"),
    ("No relevant context found. Some other text", True, "Message with extra text"),
]

print("Testing context detection logic:\n")

for context, expected_no_context, description in test_cases:
    has_no_context = (
        not context or 
        context.strip() == "" or
        "No relevant context found" in context
    )
    
    status = "✅" if has_no_context == expected_no_context else "❌"
    print(f"{status} {description}")
    print(f"   Context: '{context}'")
    print(f"   has_no_context: {has_no_context} (expected: {expected_no_context})")
    if has_no_context != expected_no_context:
        print(f"   ERROR: Mismatch!")
    print()

print("All tests completed!")
