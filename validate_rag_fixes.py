#!/usr/bin/env python3
"""
Quick validation script to ensure all modified code imports successfully.
Run this to verify syntax and basic functionality of the fixes.
"""

import sys
import traceback

def test_imports():
    """Test that modified modules can be imported."""
    print("=" * 60)
    print("VALIDATION: Testing module imports...")
    print("=" * 60)
    
    try:
        print("\n1. Importing synthesis module...")
        from src.backend.synthesis import SynthesisEngine
        print("   ✓ SynthesisEngine imported successfully")
        
        # Check that _calculate_confidence has new signature
        import inspect
        sig = inspect.signature(SynthesisEngine._calculate_confidence)
        params = list(sig.parameters.keys())
        assert 'retrieved_chunks' in params, "Missing 'retrieved_chunks' parameter"
        assert 'similarity_scores' in params, "Missing 'similarity_scores' parameter"
        print("   ✓ _calculate_confidence has updated signature")
        
    except Exception as e:
        print(f"   ✗ Error importing synthesis: {e}")
        traceback.print_exc()
        return False
    
    try:
        print("\n2. Importing retrieval module...")
        from src.backend.retrieval import RetrieverEngine
        print("   ✓ RetrieverEngine imported successfully")
        
        # Check that new helper methods exist
        assert hasattr(RetrieverEngine, '_deduplicate_results'), "Missing _deduplicate_results"
        assert hasattr(RetrieverEngine, '_group_by_source_section'), "Missing _group_by_source_section"
        assert hasattr(RetrieverEngine, '_calculate_diversity_scores'), "Missing _calculate_diversity_scores"
        assert hasattr(RetrieverEngine, '_calculate_chunk_quality'), "Missing _calculate_chunk_quality"
        assert hasattr(RetrieverEngine, '_timestamp_to_seconds'), "Missing _timestamp_to_seconds"
        print("   ✓ All new helper methods are defined")
        
    except Exception as e:
        print(f"   ✗ Error importing retrieval: {e}")
        traceback.print_exc()
        return False
    
    try:
        print("\n3. Importing pipeline module...")
        from src.backend.pipeline import RAGPipeline
        print("   ✓ RAGPipeline imported successfully")
        
    except Exception as e:
        print(f"   ✗ Error importing pipeline: {e}")
        traceback.print_exc()
        return False
    
    print("\n" + "=" * 60)
    print("✓ ALL IMPORTS SUCCESSFUL")
    print("=" * 60)
    return True

def validate_logic():
    """Test basic logic of key functions."""
    print("\n" + "=" * 60)
    print("VALIDATION: Testing function logic...")
    print("=" * 60)
    
    try:
        print("\n1. Testing confidence calculation...")
        from src.backend.synthesis import SynthesisEngine
        
        # Test: No context
        conf = SynthesisEngine._calculate_confidence(
            context="",
            tokens_used=None,
            retrieved_chunks=None,
            similarity_scores=None
        )
        assert conf == 0.15, f"No context should give 0.15, got {conf}"
        print(f"   ✓ No context → confidence = {conf} (expected 0.15)")
        
        # Test: Good context with high similarity
        conf = SynthesisEngine._calculate_confidence(
            context="This is a long context with useful information about hiring strategies " * 5,
            tokens_used={"completion_tokens": 50},
            retrieved_chunks=[
                type('obj', (object,), {'similarity_score': 0.8})(),
                type('obj', (object,), {'similarity_score': 0.75})(),
            ],
            similarity_scores=[0.8, 0.75]
        )
        assert conf > 0.5, f"Good context should give confidence > 0.5, got {conf}"
        assert conf <= 1.0, f"Confidence should be <= 1.0, got {conf}"
        print(f"   ✓ Good context → confidence = {conf:.2f} (expected ~0.60-0.80)")
        
    except Exception as e:
        print(f"   ✗ Error testing confidence: {e}")
        traceback.print_exc()
        return False
    
    try:
        print("\n2. Testing timestamp conversion...")
        from src.backend.retrieval import RetrieverEngine
        
        retriever = RetrieverEngine()
        
        # Test various timestamp formats
        tests = [
            ("00:00:00", 0),
            ("00:01:00", 60),
            ("01:00:00", 3600),
            ("01:30:45", 5445),
        ]
        
        for ts, expected in tests:
            result = retriever._timestamp_to_seconds(ts)
            assert result == expected, f"Timestamp {ts} should give {expected}, got {result}"
        
        print(f"   ✓ Timestamp conversion working correctly")
        
    except Exception as e:
        print(f"   ✗ Error testing timestamps: {e}")
        traceback.print_exc()
        return False
    
    print("\n" + "=" * 60)
    print("✓ ALL LOGIC TESTS PASSED")
    print("=" * 60)
    return True

if __name__ == "__main__":
    success = True
    
    success = test_imports() and success
    success = validate_logic() and success
    
    if success:
        print("\n" + "=" * 60)
        print("✓✓✓ VALIDATION COMPLETE - ALL CHECKS PASSED ✓✓✓")
        print("=" * 60)
        sys.exit(0)
    else:
        print("\n" + "=" * 60)
        print("✗✗✗ VALIDATION FAILED - SEE ERRORS ABOVE ✗✗✗")
        print("=" * 60)
        sys.exit(1)
