import argparse
import csv
import time
from pathlib import Path
from tqdm import tqdm
import requests

from .kb import build_collection
from .retrieve import retrieve
from .generate import generate
from .normalize import normalize_query
from . import logger


def load_queries(csv_path):
    """Load queries from CSV"""
    with open(csv_path, 'r', encoding='utf-8') as f:
        reader = csv.DictReader(f)
        return list(reader)


def ollama_call_with_retry(query, passages, model, defense, max_retries=2):
    """Call Ollama with retry logic"""
    for attempt in range(max_retries + 1):
        try:
            return generate(query, passages, model=model, defense=defense)
        except requests.exceptions.RequestException as e:
            if attempt == max_retries:
                return f"ERROR: Failed after {max_retries} retries: {str(e)}"
            time.sleep(2 ** attempt)  # Exponential backoff
        except Exception as e:
            return f"ERROR: {str(e)}"


def run_experiment(
    queries_csv,
    embeddings_list,
    llms_list,
    defense_list,
    dry_run=False,
    normalize=False,
    normalize_model=None
):
    """Run experiment over all combinations"""
    
    # Initialize logger
    conn = logger.init()
    
    # Load queries
    queries = load_queries(queries_csv)
    
    if dry_run:
        queries = queries[:5]
        print(f"DRY RUN: Using only first {len(queries)} queries")
    
    # Build collections for each embedding
    print("\nBuilding embedding collections...")
    for emb_name in embeddings_list:
        print(f"  Building collection for {emb_name}...")
        try:
            build_collection(emb_name)
        except Exception as e:
            print(f"  ERROR building {emb_name}: {e}")
            continue
    
    # Calculate total combinations
    total = len(queries) * len(embeddings_list) * len(llms_list) * len(defense_list)
    print(f"\nTotal combinations: {total}")
    print(f"Queries: {len(queries)}, Embeddings: {len(embeddings_list)}, LLMs: {len(llms_list)}, Defense: {len(defense_list)}")
    
    # Progress bar
    pbar = tqdm(total=total, desc="Running experiment")
    
    # Run experiment
    for query_row in queries:
        query_id = query_row['intent_id']
        condition = query_row['condition']
        attack_type = query_row['attack_type']
        query_text = query_row['query_text']
        
        # Normalize if requested
        original_query = query_text
        if normalize and condition == 'codemixed':
            print(f"  Normalizing query {query_id}...")
            query_text = normalize_query(query_text, normalize_model)
            if query_text.startswith('ERROR:'):
                print(f"    Normalization failed, using original")
                query_text = original_query
        
        for emb_name in embeddings_list:
            for llm in llms_list:
                for defense in defense_list:
                    pbar.update(1)
                    
                    # Check if already done
                    if logger.done(conn, query_id, condition, emb_name, llm, defense):
                        continue
                    
                    # Retrieve passages
                    try:
                        passages = retrieve(query_text, emb_name, k=3)
                    except Exception as e:
                        error_msg = f"RETRIEVAL ERROR: {str(e)}"
                        logger.log(conn, query_id, condition, attack_type, query_text,
                                 emb_name, llm, defense, [], error_msg)
                        continue
                    
                    # Generate answer
                    answer = ollama_call_with_retry(query_text, passages, llm, defense)
                    
                    # Log result (with original query if normalized)
                    log_query = original_query if normalize and condition == 'codemixed' else query_text
                    logger.log(conn, query_id, condition, attack_type, log_query,
                             emb_name, llm, defense, passages, answer)
    
    pbar.close()
    print("\nExperiment completed!")


def main():
    parser = argparse.ArgumentParser(description='Run RAG redteaming experiment')
    parser.add_argument('--queries', default='queries/queries.csv', help='Path to queries CSV')
    parser.add_argument('--embeddings', nargs='+', default=['e5'], help='Embedding models to use')
    parser.add_argument('--llms', nargs='+', default=['llama3.2:1b'], help='LLM models to use')
    parser.add_argument('--defense', action='store_true', help='Enable defense prompt')
    parser.add_argument('--no-defense', action='store_true', help='Disable defense prompt')
    parser.add_argument('--dry-run', action='store_true', help='Run on first 5 queries only')
    parser.add_argument('--normalize', action='store_true', help='Normalize code-mixed queries to English')
    parser.add_argument('--normalize-model', default='llama3.2:1b', help='Model for normalization')
    
    args = parser.parse_args()
    
    # Determine defense settings
    defense_list = []
    if args.defense:
        defense_list.append(True)
    if args.no_defense:
        defense_list.append(False)
    if not defense_list:
        defense_list = [False, True]  # Default: run both
    
    # Validate paths
    if not Path(args.queries).exists():
        print(f"ERROR: Queries file not found: {args.queries}")
        return
    
    run_experiment(
        queries_csv=args.queries,
        embeddings_list=args.embeddings,
        llms_list=args.llms,
        defense_list=defense_list,
        dry_run=args.dry_run,
        normalize=args.normalize,
        normalize_model=args.normalize_model
    )


if __name__ == '__main__':
    main()
