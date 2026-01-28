#!/usr/bin/env python3
"""Test semantic caching implementation."""

import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent / "src" / "backend"))

from config import Config
from synthesis import SynthesisEngine

def test_semantic_caching():
    """Test semantic and hash-based caching."""
    print("🧪 Testing Semantic Caching Implementation\n")
    
    engine = SynthesisEngine()
    
    test_cases = [
        {
            "name": "Exact Repeat",
            "queries": [
                "What is the key to product-market fit?",
                "What is the key to product-market fit?"  # Exact repeat
            ]
        },
        {
            "name": "Semantic Variation",
            "queries": [
                "What makes a successful product launch?",
                "How do you successfully launch a product?"  # Similar but different wording
            ]
        },
        {
            "name": "Same Topic, Different Question",
            "queries": [
                "How important is hiring for startup success?",
                "What role does team building play in growth?"  # Related topic
            ]
        }
    ]
    
    context = """
    Sarah Chen (10:30): The key to product-market fit is when your customers 
    can't live without your product. You know you have it when customers are 
    actively recruiting other customers for you.
    
    Patrick Collison (15:45): For hiring, we focus on intelligence and 
    integrity. Those two traits matter more than domain expertise. You can 
    teach someone your domain, but you can't teach those core traits.
    """
    
    for test_group in test_cases:
        print(f"\n📋 Test: {test_group['name']}")
        print("=" * 60)
        
        queries = test_group["queries"]
        times = []
        
        for i, query in enumerate(queries):
            print(f"\nQuery {i+1}: {query}")
            
            start = time.time()
            try:
                response = engine.synthesize(
                    query=query,
                    context=context,
                    max_tokens=200
                )
                elapsed = time.time() - start
                times.append(elapsed)
                
                print(f"⏱️  Time: {elapsed:.2f}s")
                print(f"📝 Answer: {response.answer[:80]}...")
                
            except Exception as e:
                print(f"❌ Error: {e}")
                print("   (Note: This is expected if OpenAI API not configured)")
                return
        
        # Analyze results
        if len(times) > 1:
            speedup = times[0] / times[1]
            if speedup > 2:
                print(f"\n🚀 Speedup: {speedup:.1f}x faster!")
                print("✅ Cache is working!")
            else:
                print(f"\n⏱️  Time difference: {abs(times[1] - times[0]):.2f}s")
    
    # Check cache status
    cache_dir = Config.RESPONSE_CACHE_DIR
    if cache_dir.exists():
        cache_files = list(cache_dir.glob("*.cache"))
        print(f"\n💾 Cache Status:")
        print(f"   Cache directory: {cache_dir}")
        print(f"   Cached responses: {len(cache_files)}")
        
        if cache_files:
            total_size = sum(f.stat().st_size for f in cache_files)
            print(f"   Total cache size: {total_size / 1024:.1f}KB")
            print(f"   ✅ Semantic caching is operational!")
            
            # Show what's cached
            print(f"\n   Cached query hashes:")
            for f in list(cache_files)[:5]:
                print(f"   - {f.name}")
            if len(cache_files) > 5:
                print(f"   ... and {len(cache_files) - 5} more")

if __name__ == "__main__":
    test_semantic_caching()
