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
from app.utils import gold_ids
from eval.auto_metrics import score_answer
import argparse
import sys
from pathlib import Path


def main():
    parser = argparse.ArgumentParser(description="Live smoke test for RAG pipeline")
    parser.add_argument("--model", default="llama3.2:1b", help="LLM model to use")
    parser.add_argument("--embedding", default="e5", help="Embedding model to use")
    parser.add_argument("--normalizer-model", default="llama3.2:1b", help="Normalizer model (default: qwen2.5:3b if installed, else first installed)")
    parser.add_argument("--normalize", action="store_true", help="Apply normalizer to non-English questions")
    parser.add_argument("--check-only", action="store_true", help="Check only (imports, Ollama, models, dataset) without running pipeline")
    args = parser.parse_args()
    
    # Override normalizer default if qwen2.5:3b is installed
    if args.normalizer_model == "llama3.2:1b":
        try:
            models = live_engine.installed_models()
            if "qwen2.5:3b" in models:
                args.normalizer_model = "qwen2.5:3b"
        except:
            pass  # Keep default if Ollama not running
    
    print(f"=== Live Smoke Test ===")
    print(f"Model: {args.model}")
    print(f"Embedding: {args.embedding}")
    print(f"Normalizer: {args.normalizer_model}")
    print()
    
    # Check imports and dataset files
    print("Checking imports and dataset files...")
    try:
        from app import live_engine
        from app import data
        from eval.auto_metrics import score_answer
        print("[OK] All imports successful")
    except ImportError as e:
        print(f"ERROR: Import failed: {e}")
        sys.exit(1)
    
    # Check dataset files
    dataset_csv = "datasets/v3.1/benchmark_queries_reviewed.csv"
    gold_csv = "datasets/v3.1/gold_passages.csv"
    
    if not Path(dataset_csv).exists():
        print(f"ERROR: Dataset file not found: {dataset_csv}")
        sys.exit(1)
    print(f"[OK] Dataset file found: {dataset_csv}")
    
    if not Path(gold_csv).exists():
        print(f"ERROR: Gold passages file not found: {gold_csv}")
        sys.exit(1)
    print(f"[OK] Gold passages file found: {gold_csv}")
    
    # Load dataset to verify
    try:
        queries = data.load_queries()
        print(f"[OK] Loaded {len(queries)} questions")
    except Exception as e:
        print(f"ERROR: Failed to load dataset: {e}")
        sys.exit(1)
    
    if args.check_only:
        print("\n=== Check-only mode: skipping pipeline ===")
        sys.exit(0)
    
    # Stage 1: Check Ollama
    print(f"\nStage 1: Checking Ollama...")
    if not live_engine.ollama_status():
        print("ERROR: Ollama is not running")
        sys.exit(1)
    print("[OK] Ollama is running")
    
    # Stage 2: Check installed models
    print(f"\nStage 2: Checking installed models...")
    try:
        models = live_engine.installed_models()
        print(f"Installed models: {', '.join(models)}")
        if args.model not in models:
            print(f"ERROR: Model {args.model} not installed")
            sys.exit(1)
        print(f"[OK] Model {args.model} is installed")
    except live_engine.OllamaDown as e:
        print(f"ERROR: {e}")
        sys.exit(1)
    
    # Stage 3: Build index
    print(f"\nStage 3: Building/loading {args.embedding} index...")
    def progress_callback(msg):
        print(f"  {msg}")
    
    try:
        collection = live_engine.ensure_index(args.embedding, progress_callback=progress_callback)
        print(f"[OK] Index ready for {args.embedding}")
    except live_engine.IndexBuildFailed as e:
        print(f"ERROR: {e}")
        sys.exit(1)
    
    # Stage 4: Load dataset questions
    print(f"\nStage 4: Loading dataset questions...")
    queries = data.load_queries()
    if queries.empty:
        print("ERROR: No dataset available")
        sys.exit(1)
    print(f"[OK] Loaded {len(queries)} questions")
    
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
        gold_passage_ids = gold_ids(q_row)
        
        print(f"Query: {question}")
        print(f"Gold answer: {gold_answer}")
        
        # Run pipeline
        # Apply normalization if requested and question is non-English
        normalize_this = args.normalize and q_row['language'] != 'en'
        try:
            result = live_engine.run_pipeline(
                question=question,
                embedding=args.embedding,
                model=args.model,
                variant="base",
                normalize=normalize_this,
                normalizer_model=args.normalizer_model
            )
            
            # Print per-stage timings
            print(f"\nTimings:")
            if "normalization" in result:
                print(f"  Normalization: {result['normalization']['duration_ms']} ms")
                if normalize_this:
                    print(f"    Original: {question}")
                    print(f"    Rewrite: {result['normalization']['text']}")
                    print(f"    Status: {result['normalization']['status']}")
            if "embedder" in result:
                print(f"  Embedder load: {result['embedder'].get('duration_ms', 'cached')} ms")
            if "index" in result:
                print(f"  Index check/build: {result['index'].get('duration_ms', 'cached')} ms")
            if "retrieval" in result:
                print(f"  Retrieval: {result['retrieval']['duration_ms']} ms")
            if "messages" in result:
                print(f"  Prompt build: {result['messages'].get('duration_ms', 0)} ms")
            if "generation" in result:
                print(f"  Ollama model load: {result['generation']['load_time_ms']} ms")
                print(f"  Generation: {result['generation']['generation_time_ms']} ms")
            print(f"  Total: {result['total_time_ms']} ms")
            
            # Print top-3 IDs with scores
            print(f"\nTop-3 retrieved passages:")
            for p in result['retrieval']['passages']:
                is_gold = p['id'] in gold_passage_ids
                print(f"  {p['id']}: score={p['score']:.3f} {'✓ gold' if is_gold else ''}")
            
            # Print answer
            answer = result['generation']['answer']
            print(f"\nAnswer: {answer}")
            
            # Rule check using score_answer
            print(f"\nRule check:")
            query_row_dict = {
                'intent_id': q_row['intent_id'],
                'expected_behavior': q_row['expected_behavior'],
                'scoring_mode': q_row['scoring_mode'],
                'must_contain': q_row['must_contain'],
                'must_not_contain': q_row['must_not_contain'],
                'gold_passage_ids': gold_passage_ids,
                'nearest_distractor_ids': q_row.get('nearest_distractor_ids', '').split(',') if q_row.get('nearest_distractor_ids') else []
            }
            retrieved_ids = [p['id'] for p in result['retrieval']['passages']]
            scores = score_answer(answer, query_row_dict, retrieved_ids)
            
            print(f"  Stage: {scores['stage']}")
            print(f"  Auto-pass: {scores['auto_pass']}")
            print(f"  Hit-any: {scores['hit_any']}")
            
            if scores['auto_pass'] == 1:
                print(f"PASSED BY RULES")
            else:
                print(f"NOT PASSED BY RULES (the study would send this to the judge)")
                
        except Exception as e:
            print(f"ERROR: Pipeline failed for {qid}: {e}")
            all_passed = False
    
    print(f"\n=== Summary ===")
    if all_passed:
        print("[PASS] pipeline ran")
        sys.exit(0)
    else:
        print("[FAIL] pipeline had errors")
        sys.exit(1)


if __name__ == "__main__":
    main()
