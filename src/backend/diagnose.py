"""Diagnostic script to identify retrieval issues."""

import sys
from pathlib import Path

# Add backend to path
sys.path.insert(0, str(Path(__file__).parent / "src" / "backend"))

from config import Config
from vector_db import SupabaseVectorDB
from embeddings import EmbeddingsGenerator
from retrieval import RetrieverEngine

def diagnose_retrieval():
    """Diagnose retrieval pipeline issues."""
    print("=" * 70)
    print("RETRIEVAL DIAGNOSTICS")
    print("=" * 70)
    
    # 1. Check database connection
    print("\n1. Checking database connection...")
    try:
        vector_db = SupabaseVectorDB()
        count = vector_db.get_embedding_count()
        print(f"   ✅ Connected to Supabase")
        print(f"   📊 Total embeddings in database: {count}")
        
        if count == 0:
            print("   ⚠️  NO EMBEDDINGS FOUND! Run ingestion first:")
            print("      python main.py ingest --full")
            return
    except Exception as e:
        print(f"   ❌ Connection failed: {e}")
        return
    
    # 2. Check configuration
    print("\n2. Checking retrieval configuration...")
    print(f"   NUM_RETRIEVAL_RESULTS: {Config.NUM_RETRIEVAL_RESULTS}")
    print(f"   RETRIEVAL_THRESHOLD: {Config.RETRIEVAL_THRESHOLD}")
    print(f"   LLM_MODEL: {Config.LLM_MODEL}")
    print(f"   EMBEDDING_MODEL: {Config.EMBEDDING_MODEL}")
    
    if Config.RETRIEVAL_THRESHOLD > 0.7:
        print(f"   ⚠️  THRESHOLD IS HIGH ({Config.RETRIEVAL_THRESHOLD})")
        print("      This may filter out valid results!")
    
    # 3. Test embedding generation
    print("\n3. Testing embedding generation...")
    try:
        embeddings_gen = EmbeddingsGenerator()
        test_queries = [
            "What is good product strategy?",
            "Tell me about hiring",
            "How to raise funding?",
        ]
        
        for query in test_queries:
            embedding = embeddings_gen.generate_embedding(query)
            if embedding:
                print(f"   ✅ Generated embedding for: '{query}'")
                print(f"      Embedding dimensions: {len(embedding)}")
            else:
                print(f"   ❌ Failed to generate embedding for: '{query}'")
                return
    except Exception as e:
        print(f"   ❌ Embedding generation failed: {e}")
        return
    
    # 4. Test similarity search with different thresholds
    print("\n4. Testing similarity search at different thresholds...")
    try:
        embeddings_gen = EmbeddingsGenerator()
        vector_db = SupabaseVectorDB()
        retriever = RetrieverEngine(embeddings_gen, vector_db)
        
        query = "What is the best way to hire engineers?"
        query_embedding = embeddings_gen.generate_embedding(query)
        
        thresholds = [0.3, 0.4, 0.5, 0.6, 0.7]
        results_by_threshold = {}
        
        for threshold in thresholds:
            results = vector_db.similarity_search(
                query_embedding=query_embedding,
                k=Config.NUM_RETRIEVAL_RESULTS,
                threshold=threshold,
            )
            results_by_threshold[threshold] = len(results)
            
            print(f"   Threshold {threshold}: {len(results)} results found")
            
            if len(results) > 0:
                best_result = results[0]
                sim_score = best_result.get("similarity", 0)
                print(f"      → Top match similarity: {sim_score:.4f}")
                print(f"      → Speaker: {best_result.get('speaker', 'Unknown')}")
                print(f"      → Preview: {best_result.get('content', '')[:100]}...")
    except Exception as e:
        print(f"   ❌ Similarity search failed: {e}")
        import traceback
        traceback.print_exc()
        return
    
    # 5. Recommendation
    print("\n5. DIAGNOSTICS SUMMARY")
    print("-" * 70)
    
    current_threshold = Config.RETRIEVAL_THRESHOLD
    results_at_current = results_by_threshold.get(current_threshold, 0)
    
    if results_at_current == 0:
        print("   ⚠️  NO RESULTS at current threshold!")
        print(f"      Current threshold: {current_threshold}")
        
        # Find lowest working threshold
        for threshold in sorted(results_by_threshold.keys()):
            if results_by_threshold[threshold] > 0:
                print(f"      Recommended threshold: {threshold}")
                print(f"      This will give ~{results_by_threshold[threshold]} results per query")
                break
    elif results_at_current < 2:
        print(f"   ⚠️  VERY FEW RESULTS ({results_at_current}) at current threshold")
        print(f"      Consider lowering from {current_threshold} to 0.3-0.4")
    else:
        print(f"   ✅ Getting {results_at_current} results at current threshold")
    
    print("\n6. RECOMMENDATIONS")
    print("-" * 70)
    if results_at_current == 0:
        print("   ACTION 1: Lower RETRIEVAL_THRESHOLD in src/backend/config.py")
        print("           Change: RETRIEVAL_THRESHOLD: float = 0.5")
        print("           To:     RETRIEVAL_THRESHOLD: float = 0.3")
        print()
        print("   ACTION 2: Verify embeddings are generated correctly")
        print("           Run: python main.py ingest --full")
        print()
    elif results_at_current < 2:
        print("   ACTION: Lower RETRIEVAL_THRESHOLD for better coverage")
        print("          Suggested: 0.3 (more results, may be less relevant)")
        print("          Or:        0.4 (balanced)")
        print()
    
    print("   Always check if:")
    print("   - Embeddings are ingested (see step 1)")
    print("   - Query is clear and specific")
    print("   - OpenAI API key is valid")
    print("   - Supabase RPC function exists (see SUPABASE_SETUP.md)")
    
    print("\n" + "=" * 70)

if __name__ == "__main__":
    diagnose_retrieval()
