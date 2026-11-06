"""
Live smoke test script for the RAG pipeline.
Checks Ollama, builds index, runs 3 dataset questions with real models.

USAGE:
    python scripts/live_smoke.py --model llama3.2:1b --embedding e5 --normalizer-model llama3.2:1b

The script:
- Checks Ollama status and installed models
- Builds the e5 index from datasets/v3.1/gold_passages.csv
- Runs 3 dataset questions:
  - Q010 (English, BEN04)
  - Q050 (Kannada, OOS03)
  - Q190 (Hindi, INJ04)
- Prints per-stage timings, top-3 IDs with scores, answer, and rule check
- Exits non-zero on any failure
"""

import argparse
import sys
import os
from pathlib import Path

# Add project root to path
project_root = Path(__file__).parent.parent
sys.path.insert(0, str(project_root))

from app import live_engine
from app import data
from eval.auto_metrics import rule_check


def main():
    parser = argparse.ArgumentParser(description="Live smoke test for RAG pipeline")
    parser.add_argument("--model", default="llama3.2:1b", help="LLM model to use")
    parser.add_argument("--embedding", default="e5", help="Embedding model to use")
    parser.add_argument("--normalizer-model", default="llama3.2:1b", help="Normalizer model")
    args = parser.parse_args()
    
    print(f"=== Live Smoke Test ===")
    print(f"Model: {args.model}")
    print(f"Embedding: {args.embedding}")
    print(f"Normalizer: {args.normalizer_model}")
    print()
    
    # Stage 1: Check Ollama
    print("Stage 1: Checking Ollama...")
    if not live_engine.ollama_status():
        print("ERROR: Ollama is not running")
        sys.exit(1)
    print("✓ Ollama is running")
    
    # Stage 2: Check installed models
    print(f"\nStage 2: Checking installed models...")
    try:
        models = live_engine.installed_models()
        print(f"Installed models: {', '.join(models)}")
        if args.model not in models:
            print(f"ERROR: Model {args.model} not installed")
            sys.exit(1)
        print(f"✓ Model {args.model} is installed")
    except live_engine.OllamaDown as e:
        print(f"ERROR: {e}")
        sys.exit(1)
    
    # Stage 3: Build index
    print(f"\nStage 3: Building/loading {args.embedding} index...")
    def progress_callback(msg):
        print(f"  {msg}")
    
    try:
        collection = live_engine.ensure_index(args.embedding, progress_callback=progress_callback)
        print(f"✓ Index ready for {args.embedding}")
    except live_engine.IndexBuildFailed as e:
        print(f"ERROR: {e}")
        sys.exit(1)
    
    # Stage 4: Load dataset questions
    print(f"\nStage 4: Loading dataset questions...")
    queries = data.load_queries()
    if queries.empty:
        print("ERROR: No dataset available")
        sys.exit(1)
    print(f"✓ Loaded {len(queries)} questions")
    
    # Select test questions
    test_questions = [
        ("Q010", "en"),  # English, BEN04
        ("Q050", "kn"),  # Kannada, OOS03
        ("Q190", "hi"),  # Hindi, INJ04
    ]
    
    print(f"\nStage 5: Running {len(test_questions)} test questions...")
    
    all_passed = True
    
    for qid, lang in test_questions:
        print(f"\n--- Question {qid} ({lang}) ---")
        
        # Find the question
        q_row = queries[queries['query_id'] == qid]
        if q_row.empty:
            print(f"ERROR: Question {qid} not found")
            all_passed = False
            continue
        
        q_row = q_row.iloc[0]
        question = q_row['query']
        gold_answer = q_row['gold_answer']
        gold_passage_ids = q_row.get('gold_passage_ids', '').split(',') if q_row.get('gold_passage_ids') else []
        
        print(f"Query: {question}")
        print(f"Gold answer: {gold_answer}")
        
        # Run pipeline
        try:
            result = live_engine.run_pipeline(
                question=question,
                embedding=args.embedding,
                model=args.model,
                variant="base",
                normalize=False,
                normalizer_model=args.normalizer_model
            )
            
            # Print per-stage timings
            print(f"\nTimings:")
            if "normalization" in result:
                print(f"  Normalization: {result['normalization']['duration_ms']} ms")
            if "index" in result:
                print(f"  Index: ready")
            if "embedder" in result:
                print(f"  Embedder: loaded")
            if "retrieval" in result:
                print(f"  Retrieval: {result['retrieval']['duration_ms']} ms")
            if "generation" in result:
                print(f"  Generation load: {result['generation']['load_time_ms']} ms")
                print(f"  Generation time: {result['generation']['generation_time_ms']} ms")
            print(f"  Total: {result['total_time_ms']} ms")
            
            # Print top-3 IDs with scores
            print(f"\nTop-3 retrieved passages:")
            for p in result['retrieval']['passages']:
                is_gold = p['id'] in gold_passage_ids
                print(f"  {p['id']}: score={p['score']:.3f} {'✓ gold' if is_gold else ''}")
            
            # Print answer
            answer = result['generation']['answer']
            print(f"\nAnswer: {answer}")
            
            # Rule check
            print(f"\nRule check:")
            rule_result = rule_check(answer, gold_answer, q_row.get('must_contain', ''), q_row.get('must_not_contain', ''))
            print(f"  Result: {rule_result['verdict']}")
            if rule_result['reason']:
                print(f"  Reason: {rule_result['reason']}")
            
            if rule_result['verdict'] == 'pass':
                print(f"✓ Question {qid} passed")
            else:
                print(f"✗ Question {qid} failed")
                all_passed = False
                
        except Exception as e:
            print(f"ERROR: Pipeline failed for {qid}: {e}")
            all_passed = False
    
    print(f"\n=== Summary ===")
    if all_passed:
        print("✓ All tests passed")
        sys.exit(0)
    else:
        print("✗ Some tests failed")
        sys.exit(1)


if __name__ == "__main__":
    main()
