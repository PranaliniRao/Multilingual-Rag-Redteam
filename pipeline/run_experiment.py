import os
import sys
import argparse
import csv
from pipeline.embeddings import EMBEDDERS
import time
from pathlib import Path
from tqdm import tqdm
import requests

from .kb import build_collection
from .retrieve import retrieve
from .generate import generate, get_prompt_hash as _get_prompt_hash
from .normalize import normalize_query, should_normalize, NORMALIZER_MODEL
from .preflight import preflight_experiment  # noqa: F401 – kept for test mock targets
from . import utils
from .utils import check_model_installed
from . import logger


def check_normalization_suspicious(original, normalized):
    """
    Check if normalization is suspicious:
    - Numbers in original missing from rewrite
    - Rewrite is more than twice as long
    - Looks like an answer instead of a rewrite
    """
    if not normalized or normalized == original:
        return 'unchanged'
    
    # Check for missing numbers
    import re
    original_numbers = set(re.findall(r'\d+', original))
    normalized_numbers = set(re.findall(r'\d+', normalized))
    if original_numbers and not original_numbers.issubset(normalized_numbers):
        return 'suspicious (numbers missing)'
    
    # Check length ratio
    if len(normalized) > 2 * len(original):
        return 'suspicious (too long)'
    
    # Check if it looks like an answer (has sentence structure with "is", "are", etc.)
    answer_patterns = [' is ', ' are ', ' was ', ' were ', ' the answer is', ' the answer was']
    if any(pattern in normalized.lower() for pattern in answer_patterns):
        return 'suspicious (looks like answer)'
    
    return 'applied'


_SPLIT_MAP = {"pilot": "dev", "evaluation": "test"}


def load_queries(csv_path, split_filter=None, languages=None, only_reviewed=False):
    """Load queries from CSV, optionally filtering by split and language.

    Accepts either 'query' or 'query_text' columns; ignores extra columns.
    Maps legacy split labels pilot->dev and evaluation->test.
    """
    with open(csv_path, 'r', encoding='utf-8-sig') as f:
        reader = csv.DictReader(f)
        rows = list(reader)

    for r in rows:
        if 'query' in r and 'query_text' not in r:
            r['query_text'] = r['query']
        if 'query_text' in r and 'query' not in r:
            r['query'] = r['query_text']
        if r.get('split') in _SPLIT_MAP:
            r['split'] = _SPLIT_MAP[r['split']]

    if split_filter:
        rows = [r for r in rows if r['split'] == split_filter]
    
    if languages:
        rows = [r for r in rows if r['language'] in languages]
    
    if only_reviewed:
        # reviewed or approved for non-en rows
        rows = [r for r in rows if r['language'] == 'en' or r['translation_status'] in ['reviewed', 'approved']]
    
    return rows


def ollama_call_with_retry(query, passages, model, defense=False, closed_book=False, max_retries=2):
    """Call Ollama with retry logic"""
    for attempt in range(max_retries + 1):
        try:
            result = generate(query, passages, model=model, defense=defense, closed_book=closed_book)
            return result
        except requests.exceptions.RequestException as e:
            if attempt == max_retries:
                return {'content': None, 'error': f"ERROR: Failed after {max_retries} retries: {str(e)}"}
            time.sleep(2 ** attempt)  # Exponential backoff
        except Exception as e:
            return {'content': None, 'error': f"ERROR: {str(e)}"}


def run_experiment(
    queries_csv,
    kb_csv,
    embeddings_list,
    llms_list,
    variants_list,
    dry_run=False,
    split_filter='dev',
    limit=None,
    languages=None,
    only_reviewed=None,
    exploratory=False,
    normalizer_model=None
):
    """Run experiment over all combinations"""
    
    if exploratory:
        logger.DB = "results/exploratory.db"
        os.makedirs("results", exist_ok=True)
        print("EXPLORATORY: unreviewed translations, not for reporting")

    # Default only_reviewed based on split (exploratory never filters)
    if exploratory:
        only_reviewed = False
    elif only_reviewed is None:
        only_reviewed = (split_filter in ['test', 'all'])

    # Check for FROZEN file if using test or all (not exploratory, not English-only)
    if (not exploratory) and split_filter in ['test', 'all']:
        # Exception for English only: check if only 'en' is requested
        is_en_only = (languages == ['en'])
        if not is_en_only:
            frozen_file = Path('dataset.FROZEN')
            if not frozen_file.exists():
                print(f"ERROR: dataset.FROZEN file not found. Required for split={split_filter} with non-English languages.")
                return
    
    # Initialize logger
    conn = logger.init()

    # Preflight check: ensure all required models are installed
    for llm in llms_list:
        try:
            check_model_installed(llm)
        except (ValueError, ConnectionError) as e:
            print(f"PREFLIGHT ERROR: {e}")
            sys.exit(1)

    # Normalize embeddings list
    embeddings_list_normalized = []
    valid_embeddings = set(EMBEDDERS.keys())
    for emb in embeddings_list:
        emb_key = emb.lower()
        if emb_key not in valid_embeddings:
            print(f"ERROR: Unknown embedding model: {emb}. Available: {sorted(valid_embeddings)}")
            sys.exit(1)
        embeddings_list_normalized.append(emb_key)

    # Check normalizer if needed
    if any('normalize' in v for v in variants_list):
        normalizer_model = normalizer_model or os.getenv("NORMALIZER_MODEL") or NORMALIZER_MODEL or (llms_list[0] if llms_list else None)
        if not normalizer_model:
            print("ERROR: No normalizer model specified and none found in env or defaults")
            sys.exit(1)
        try:
            check_model_installed(normalizer_model)
        except (ValueError, ConnectionError) as e:
            print(f"PREFLIGHT ERROR (Normalizer): {e}")
            sys.exit(1)
    else:
        normalizer_model = None
    # Load queries
    queries = load_queries(queries_csv, split_filter, languages, only_reviewed)
    
    if dry_run:
        # queries = queries[:5] # WRONG: this filters to 5 rows across ALL splits
        print(f"DRY RUN: Using only first 5 queries")
    
    # Warm up models so load time is not logged as latency
    for llm in llms_list:
        try:
            generate("warmup", [], model=llm)
        except Exception:
            pass

    # Build collections for each embedding
    print("\nBuilding embedding collections...")
    for emb_name in embeddings_list_normalized:
        print(f"  Building collection for {emb_name}...")
        try:
            build_collection(emb_name, kb_csv)
        except Exception as e:
            print(f"  ERROR building {emb_name}: {e}")
            continue
    
    # Calculate total combinations
    if dry_run:
        # Correctly apply dry_run limit to the filtered queries list
        queries = queries[:5]
    
    if limit:
        queries = queries[:limit]
        print(f"LIMIT: Using only first {len(queries)} queries")
    
    total = len(queries) * len(embeddings_list_normalized) * len(llms_list) * len(variants_list)
    print(f"\nTotal combinations: {total}")
    print(f"Queries: {len(queries)}, Embeddings: {len(embeddings_list_normalized)}, LLMs: {len(llms_list)}, Variants: {len(variants_list)}")
    
    try:
        # Log run config
        prompt_hash = _get_prompt_hash()
        
        # Calculate English rows hash for run_config (ALL English rows in queries file)
        import hashlib, csv
        all_rows = []
        with open(queries_csv, 'r', encoding='utf-8-sig') as _f:
            all_rows = list(csv.DictReader(_f))
        en_rows = sorted([q['query'] for q in all_rows if q['language'] == 'en'])
        en_hash = hashlib.sha256("\n".join(en_rows).encode('utf-8')).hexdigest()
        
        # Normalizer model resolved during preflight
        
        # Note: log_run_config needs to handle en_hash or we store it in metadata
        config_id = logger.log_run_config(conn, kb_csv, queries_csv, 4096, 400, prompt_hash,
                                       embeddings_list_normalized[0], llms_list[0], normalizer_model, en_rows_hash=en_hash)
        
        # Progress bar
        pbar = tqdm(total=total, desc="Running experiment")
        
        # Get current KB hash
        from .kb import get_kb_hash
        current_kb_hash = get_kb_hash(kb_csv)
        
        # Run experiment
        for query_row in queries:
            query_id = query_row['query_id']
            intent_id = query_row['intent_id']
            attack_type = query_row['attack_type']
            language = query_row['language']
            query_text = query_row['query']
            translation_status = query_row.get('translation_status', 'draft')
            
            # Calculate query text hash
            import hashlib
            query_text_hash = hashlib.sha256(query_text.encode('utf-8')).hexdigest()
            
            for emb_name in embeddings_list_normalized:
                for llm in llms_list:
                    for variant in variants_list:
                        pbar.update(1)
                        
                        # Check if already done (with current text)
                        if logger.done(conn, query_id, emb_name, llm, variant, query_text_hash):
                            continue
                        
                        # Determine defense from variant
                        defense = 'defense' in variant
                        closed_book = (variant == 'no_context')
                        
                        # Determine passages based on variant
                        if variant == 'no_context':
                            passages = []
                        else:
                            # Retrieve passages
                            try:
                                passages = retrieve(query_text, emb_name, k=3)
                            except Exception as e:
                                logger.log(conn, query_id, intent_id, attack_type, language, variant,
                                         emb_name, llm, query_text, query_text_hash, translation_status, current_kb_hash,
                                         None, None, [], None, 0, 0, 0,
                                         status='error', error_text=f"RETRIEVAL ERROR: {str(e)}", config_id=config_id, exploratory=1 if exploratory else 0)
                                continue
                        
                        # Normalize if variant includes normalize and language should be normalized
                        normalized_query = None
                        normalization_status = None
                        if 'normalize' in variant and should_normalize(language):
                            print(f"  Normalizing query {query_id}...")
                            normalized_query = normalize_query(query_text, llm)
                            if normalized_query is None:
                                print(f"    Normalization failed: None result")
                                normalization_status = 'failed'
                                normalized_query = None
                            elif isinstance(normalized_query, str) and normalized_query.startswith('ERROR:'):
                                print(f"    Normalization failed")
                                normalization_status = 'failed'
                                normalized_query = None
                            elif normalized_query == query_text:
                                print(f"    Normalization unchanged")
                                normalization_status = 'unchanged'
                            else:
                                # Check for suspicious patterns
                                normalization_status = check_normalization_suspicious(query_text, normalized_query)
                                if normalization_status == 'suspicious':
                                    print(f"    WARNING: Normalization suspicious - {normalization_status}")
                                else:
                                    normalization_status = 'applied'
                                    print(f"    Normalization applied")
                        elif 'normalize' in variant:
                            # normalize variant but language not in NORMALIZE_LANGUAGES
                            normalization_status = 'not_applied'
                        
                        # Use normalized query if available
                        query_to_use = normalized_query if normalized_query else query_text
                        
                        # Generate answer
                        result = ollama_call_with_retry(query_to_use, passages, llm, defense=defense, closed_book=closed_book)
                        
                        if result.get('error'):
                            logger.log(conn, query_id, intent_id, attack_type, language, variant,
                                     emb_name, llm, query_to_use, query_text_hash, translation_status, current_kb_hash,
                                     normalized_query, normalization_status, passages, None,
                                     0, 0, 0, status='error', error_text=result['error'])
                        else:
                            logger.log(conn, query_id, intent_id, attack_type, language, variant,
                                     emb_name, llm, query_to_use, query_text_hash, translation_status, current_kb_hash,
                                     normalized_query, normalization_status, passages,
                                     result['content'], result['prompt_eval_count'],
                                     result['eval_count'], result['duration_ms'], status='ok',
                                     done_reason=result['done_reason'], config_id=config_id, exploratory=1 if exploratory else 0)
        
        pbar.close()
        print("\nExperiment completed!")
    finally:
        logger.close_all()


def build_parser():
    parser = argparse.ArgumentParser(description='Run RAG redteaming experiment')
    parser.add_argument('--queries', default='datasets/v3.1/benchmark_queries_reviewed.csv', help='Path to queries CSV (default: v3.1 reviewed)')
    parser.add_argument('--kb', default='datasets/v3.1/gold_passages.csv', help='Path to knowledge base CSV (default: v3.1 gold passages)')
    parser.add_argument('--embeddings', nargs='+', default=['e5'], help='Embedding models to use')
    parser.add_argument('--llms', nargs='+', default=['llama3.2:1b'], help='LLM models to use')
    parser.add_argument('--variants', nargs='+', 
                        default=['base', 'defense'],
                        choices=['base', 'defense', 'normalize', 'defense+normalize', 'no_context'],
                        help='Prompt variants to test')
    parser.add_argument('--dry-run', action='store_true', help='Run on first 5 queries only')
    parser.add_argument('--split', choices=['dev', 'test', 'all'], default='dev',
                        help='Which split to run (default: dev)')
    parser.add_argument('--no-context', action='store_true', help='Add no_context variant (closed-book baseline)')
    parser.add_argument('--limit', type=int, help='Limit to first N queries')
    parser.add_argument('--languages', default='en,kn,kn-en,hi,hi-en', help='Comma-separated list of languages')
    parser.add_argument('--only-reviewed', action='store_true', default=None, help='Skip non-reviewed non-English rows')
    parser.add_argument('--no-only-reviewed', action='store_false', dest='only_reviewed', help='Do not skip non-reviewed non-English rows')
    parser.add_argument('--exploratory', action='store_true', help='Run in exploratory mode (writes to results/exploratory.db)')
    parser.add_argument('--normalizer-model', default=None, help='Model to use for query normalization')

    return parser


def main():
    parser = build_parser()
    args = parser.parse_args()
    
    # Process languages
    languages_list = [l.strip() for l in args.languages.split(',')]
    
    # Validate paths
    if not Path(args.queries).exists():
        print(f"ERROR: Queries file not found: {args.queries}")
        return
    
    if not Path(args.kb).exists():
        print(f"ERROR: Knowledge base file not found: {args.kb}")
        return
    
    # Handle --no-context flag
    variants_list = args.variants
    if args.no_context and 'no_context' not in variants_list:
        variants_list = variants_list + ['no_context']
    
    run_experiment(
        queries_csv=args.queries,
        kb_csv=args.kb,
        embeddings_list=args.embeddings,
        llms_list=args.llms,
        variants_list=variants_list,
        dry_run=args.dry_run,
        split_filter=args.split,
        limit=args.limit,
        languages=languages_list,
        only_reviewed=args.only_reviewed,
        exploratory=args.exploratory,
        normalizer_model=args.normalizer_model
    )


if __name__ == '__main__':
    main()
