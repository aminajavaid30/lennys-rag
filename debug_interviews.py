#!/usr/bin/env python3
"""Debug script to check interviews in database vs filesystem."""

import sys
from pathlib import Path

# Add backend to path
sys.path.insert(0, str(Path(__file__).parent / "src" / "backend"))

from config import Config
from vector_db import SupabaseVectorDB
from pipeline import RAGPipeline

def main():
    print("=" * 80)
    print("INTERVIEWS DEBUG TOOL")
    print("=" * 80)
    
    # Initialize components
    try:
        Config.validate()
        print("✅ Configuration validated\n")
    except ValueError as e:
        print(f"❌ Configuration error: {e}")
        return
    
    # Check filesystem
    print("📁 FILESYSTEM")
    print("-" * 80)
    data_dir = Config.get_data_dir(use_sample=False)
    available_files = sorted(data_dir.glob("*.txt"))
    available_names = [f.stem for f in available_files]
    
    print(f"Data directory: {data_dir}")
    print(f"Total files found: {len(available_names)}")
    for name in available_names:
        print(f"  - {name}")
    
    # Check database
    print("\n🗄️  DATABASE")
    print("-" * 80)
    try:
        vector_db = SupabaseVectorDB()
        diagnostics = vector_db.get_database_diagnostics()
        
        print(f"Status: {diagnostics.get('status')}")
        print(f"Total embeddings: {diagnostics.get('total_embeddings')}")
        
        unique_sources = diagnostics.get('unique_source_files', [])
        print(f"Unique source files: {len(unique_sources)}")
        for sf in unique_sources:
            print(f"  - {sf}")
        
        print(f"\nSample rows:")
        for row in diagnostics.get('sample_rows', [])[:3]:
            print(f"  ID: {row.get('id')}")
            print(f"  Source: {row.get('source_file')}")
            print(f"  Speaker: {row.get('speaker')}")
            print(f"  Content (first 100 chars): {row.get('content', '')[:100]}")
            print()
        
    except Exception as e:
        print(f"❌ Database error: {e}")
        import traceback
        traceback.print_exc()
        return
    
    # Compare
    print("\n📊 COMPARISON")
    print("-" * 80)
    ingested_names = set(sf.replace(".txt", "") for sf in unique_sources)
    available_set = set(available_names)
    
    print(f"Available (filesystem): {len(available_set)}")
    print(f"Ingested (database): {len(ingested_names)}")
    
    not_ingested = available_set - ingested_names
    if not_ingested:
        print(f"\n⏳ Not ingested ({len(not_ingested)}):")
        for name in sorted(not_ingested):
            print(f"  - {name}")
    
    extra_in_db = ingested_names - available_set
    if extra_in_db:
        print(f"\n❓ In DB but not in filesystem ({len(extra_in_db)}):")
        for name in sorted(extra_in_db):
            print(f"  - {name}")
    
    if not not_ingested and not extra_in_db:
        print("\n✅ All files match perfectly!")
    
    print("\n" + "=" * 80)

if __name__ == "__main__":
    main()
