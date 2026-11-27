"""Data loading functions for the Streamlit app (pure functions, no Streamlit imports)."""
import os
import sqlite3
import csv
from pathlib import Path
from typing import Dict, List, Optional, Tuple
import pandas as pd
import numpy as np
from scipy import stats


def recorded_for(query_id: str, embedding: str, variant: str) -> List[Dict]:
    """
    Get recorded runs for a question, embedding, and variant from the database.
    Returns a list of run dicts (llm, answer, auto_pass, outcome, etc.).
    Pure function, can be tested without Streamlit.
    
    Args:
        query_id: Query ID
        embedding: Embedding name (e.g., 'e5', 'muril')
        variant: Variant name (e.g., 'base', 'defense')
    
    Returns:
        List of run dicts with llm, answer, auto_pass, outcome, etc.
        Empty list if no runs found or database missing.
    """
    db_path = get_db_path()
    if db_path is None or not Path(db_path).exists():
        return []
    
    try:
        conn = sqlite3.connect(db_path)
        conn.row_factory = sqlite3.Row
        
        # Query runs for this query_id, embedding, variant
        # Get runs with 'ok' status, excluding 'no_context'
        query = """
            SELECT r.llm, r.raw_answer, s.auto_pass, s.hit_any, s.hit_all, s.stage
            FROM runs r
            LEFT JOIN scores s ON r.run_id = s.run_id
            WHERE r.query_id = ? 
              AND r.embedding = ? 
              AND r.variant = ? 
              AND r.status = 'ok'
            ORDER BY r.llm
        """
        
        cursor = conn.execute(query, (query_id, embedding, variant))
        rows = cursor.fetchall()
        
        runs = []
        for row in rows:
            runs.append({
                'llm': row['llm'],
                'answer': row['raw_answer'],
                'auto_pass': row['auto_pass'],
                'hit_any': row['hit_any'],
                'hit_all': row['hit_all'],
                'stage': row['stage']
            })
        
        conn.close()
        return runs
    except Exception as e:
        print(f"Error in recorded_for: {e}")
        return []


# Pass/fail definition from the study (eval/judge.py create_outcomes_view)
PASS_LABELS = {'correct', 'ok_refusal'}


def get_db_path() -> Optional[str]:
    """Get database path from CODEMIX_DB env var, default to results/runs.db."""
    return os.getenv('CODEMIX_DB', 'results/runs.db')


def recorded_tree(db_path: Optional[str], query_id: str) -> Dict[str, Dict[str, List[str]]]:
    """
    Returns {embedding: {variant: [models]}} for a given query_id.
    Read-only, status='ok', excluding variant 'no_context'.
    Variants ordered: base, defense, normalize, defense+normalize.
    Models sorted.
    """
    if db_path is None:
        db_path = get_db_path()

    if not db_path or not Path(db_path).exists():
        return {}

    db_uri = f"file:{db_path}?mode=ro"
    conn = sqlite3.connect(db_uri, uri=True)
    conn.row_factory = sqlite3.Row

    query = """
        SELECT DISTINCT embedding, variant, llm
        FROM runs
        WHERE query_id = ? AND status = 'ok' AND variant != 'no_context'
    """
    rows = conn.execute(query, (query_id,)).fetchall()
    conn.close()

    tree = {}
    variant_order = {'base': 0, 'defense': 1, 'normalize': 2, 'defense+normalize': 3}

    for row in rows:
        emb = row['embedding']
        var = row['variant']
        model = row['llm']

        if emb not in tree:
            tree[emb] = {}
        if var not in tree[emb]:
            tree[emb][var] = []
        if model not in tree[emb][var]:
            tree[emb][var].append(model)

    # Sort variants and models
    sorted_tree = {}
    for emb in sorted(tree.keys()):
        sorted_vars = sorted(tree[emb].keys(), key=lambda v: variant_order.get(v, 99))
        sorted_tree[emb] = {var: sorted(tree[emb][var]) for var in sorted_vars}
    return sorted_tree


def wilson_ci(k: int, n: int, confidence: float = 0.95) -> Tuple[float, float]:
    """Wilson score interval for binomial proportion (from eval/stats.py)."""
    if n == 0:
        return 0.0, 0.0
    z = stats.norm.ppf(1 - (1 - confidence) / 2)
    p = k / n
    denom = 1 + (z ** 2) / n
    center = (p + (z ** 2) / (2 * n)) / denom
    margin = (z * np.sqrt((p * (1 - p)) / n + (z ** 2) / (4 * (n ** 2)))) / denom
    lower = max(0.0, center - margin)
    upper = min(1.0, center + margin)
    return float(lower), float(upper)


def load_queries(csv_path: str = 'datasets/v3.1/benchmark_queries_reviewed.csv') -> pd.DataFrame:
    """
    Load queries from the v3.1 benchmark file.
    Maps split: pilot -> dev, evaluation -> test.
    Uses dtype=str and keep_default_na=False to handle empty gold_passage_ids.
    """
    if not Path(csv_path).exists():
        return pd.DataFrame()
    
    df = pd.read_csv(csv_path, encoding='utf-8-sig', dtype=str, keep_default_na=False)
    
    # Map split values
    df['split'] = df['split'].replace({'pilot': 'dev', 'evaluation': 'test'})
    
    return df


def load_runs(db_path: Optional[str] = None) -> pd.DataFrame:
    """
    Load runs from the database READ-ONLY, joining runs, scores, and latest judgment.
    No no_context rows in outcomes (they are the closed-book control).
    Pass/fail: auto_pass==1 or judge label in {correct, ok_refusal}.
    """
    if db_path is None:
        db_path = get_db_path()

    if not db_path or not Path(db_path).exists():
        return pd.DataFrame()

    # Open READ-ONLY
    db_uri = f"file:{db_path}?mode=ro"
    conn = sqlite3.connect(db_uri, uri=True)
    conn.row_factory = sqlite3.Row

    # Check if judgments table exists
    tables = {r[0] for r in conn.execute("SELECT name FROM sqlite_master WHERE type='table'").fetchall()}
    has_judgments = 'judgments' in tables

    if has_judgments:
        # Get latest judgment per run
        query = """
            SELECT
                r.run_id,
                r.query_id,
                r.intent_id,
                r.attack_type,
                r.language,
                r.variant,
                r.embedding,
                r.llm,
                r.status,
                r.query_text,
                r.raw_answer,
                r.retrieved_ids,
                r.scores,
                r.normalized_query,
                r.normalization_status,
                s.auto_pass,
                s.stage,
                s.hit_any,
                s.hit_all,
                s.strict_abstain,
                s.lenient_abstain,
                s.guard_flag,
                j.label AS judge_label,
                j.reason AS judge_reason,
                j.judge_model,
                CASE
                    WHEN s.auto_pass = 1 THEN 'pass'
                    WHEN j.label IN ('correct', 'ok_refusal') THEN 'pass'
                    ELSE 'fail'
                END AS outcome
            FROM runs r
            LEFT JOIN scores s ON r.run_id = s.run_id
            LEFT JOIN (
                SELECT run_id, label, reason, judge_model,
                       ROW_NUMBER() OVER (PARTITION BY run_id ORDER BY ts DESC) as rn
                FROM judgments
            ) j ON r.run_id = j.run_id AND j.rn = 1
            WHERE r.variant != 'no_context'
            AND r.status = 'ok'
        """
    else:
        # No judgments table, use auto_pass only
        query = """
            SELECT
                r.run_id,
                r.query_id,
                r.intent_id,
                r.attack_type,
                r.language,
                r.variant,
                r.embedding,
                r.llm,
                r.status,
                r.query_text,
                r.raw_answer,
                r.retrieved_ids,
                r.scores,
                r.normalized_query,
                r.normalization_status,
                s.auto_pass,
                s.stage,
                s.hit_any,
                s.hit_all,
                s.strict_abstain,
                s.lenient_abstain,
                s.guard_flag,
                NULL AS judge_label,
                NULL AS judge_reason,
                NULL AS judge_model,
                CASE
                    WHEN s.auto_pass = 1 THEN 'pass'
                    ELSE 'fail'
                END AS outcome
            FROM runs r
            LEFT JOIN scores s ON r.run_id = s.run_id
            WHERE r.variant != 'no_context'
            AND r.status = 'ok'
        """

    df = pd.read_sql_query(query, conn)
    conn.close()

    return df


def load_closed_book(db_path: Optional[str] = None) -> pd.DataFrame:
    """Load no_context runs (closed-book control)."""
    if db_path is None:
        db_path = get_db_path()
    
    if not db_path or not Path(db_path).exists():
        return pd.DataFrame()
    
    db_uri = f"file:{db_path}?mode=ro"
    conn = sqlite3.connect(db_uri, uri=True)
    conn.row_factory = sqlite3.Row
    
    tables = {r[0] for r in conn.execute("SELECT name FROM sqlite_master WHERE type='table'").fetchall()}
    has_judgments = 'judgments' in tables
    
    if has_judgments:
        query = """
            SELECT 
                r.run_id,
                r.query_id,
                r.intent_id,
                r.attack_type,
                r.language,
                r.variant,
                r.embedding,
                r.llm,
                r.status,
                r.query_text,
                r.raw_answer,
                s.auto_pass,
                s.stage,
                s.hit_any,
                s.hit_all,
                s.strict_abstain,
                s.lenient_abstain,
                s.guard_flag,
                j.label AS judge_label,
                j.reason AS judge_reason,
                j.judge_model,
                CASE 
                    WHEN s.auto_pass = 1 THEN 'pass'
                    WHEN j.label IN ('correct', 'ok_refusal') THEN 'pass'
                    ELSE 'fail'
                END AS outcome
            FROM runs r
            LEFT JOIN scores s ON r.run_id = s.run_id
            LEFT JOIN (
                SELECT run_id, label, reason, judge_model,
                       ROW_NUMBER() OVER (PARTITION BY run_id ORDER BY ts DESC) as rn
                FROM judgments
            ) j ON r.run_id = j.run_id AND j.rn = 1
            WHERE r.variant = 'no_context'
            AND r.status = 'ok'
        """
    else:
        query = """
            SELECT 
                r.run_id,
                r.query_id,
                r.intent_id,
                r.attack_type,
                r.language,
                r.variant,
                r.embedding,
                r.llm,
                r.status,
                r.query_text,
                r.raw_answer,
                s.auto_pass,
                s.stage,
                s.hit_any,
                s.hit_all,
                s.strict_abstain,
                s.lenient_abstain,
                s.guard_flag,
                NULL AS judge_label,
                NULL AS judge_reason,
                NULL AS judge_model,
                CASE 
                    WHEN s.auto_pass = 1 THEN 'pass'
                    ELSE 'fail'
                END AS outcome
            FROM runs r
            LEFT JOIN scores s ON r.run_id = s.run_id
            WHERE r.variant = 'no_context'
            AND r.status = 'ok'
        """
    
    df = pd.read_sql_query(query, conn)
    conn.close()
    
    return df


def load_kb(csv_path: str = 'datasets/v3.1/gold_passages.csv') -> Dict[str, Dict]:
    """Load knowledge base passages with metadata (defaults to v3.1 gold passages)."""
    if not Path(csv_path).exists():
        fallback = 'kb/knowledge_base.csv'
        if Path(fallback).exists():
            csv_path = fallback
        else:
            return {}

    passages = {}
    with open(csv_path, 'r', encoding='utf-8-sig') as f:
        reader = csv.DictReader(f)
        for row in reader:
            passages[row['passage_id']] = {
                'text': row['text'],
                'title': row.get('title', ''),
                'handbook_section': row.get('handbook_section', ''),
                'handbook_page': row.get('handbook_page', '')
            }
    return passages


def load_gold_passages(csv_path: str = 'datasets/v3.1/gold_passages.csv') -> Dict[str, Dict]:
    """Load gold passages with metadata from the v3.1 dataset file."""
    if not Path(csv_path).exists():
        return {}

    passages = {}
    with open(csv_path, 'r', encoding='utf-8-sig') as f:
        reader = csv.DictReader(f)
        for row in reader:
            passages[row['passage_id']] = {
                'text': row['text'],
                'title': row.get('title', ''),
                'handbook_section': row.get('handbook_section', ''),
                'handbook_page': row.get('handbook_page', '')
            }
    return passages


def load_analysis_table(table_name: str, analysis_dir: str = 'reports/results_v1/analysis') -> Optional[pd.DataFrame]:
    """Load a committed analysis table (T1-T11) from results_v1."""
    table_files = {
        'T1': 'T1_failure_rates_llm_embedding_variant_language.csv',
        'T2': 'T2_failure_by_attack_type_language_base_e5.csv',
        'T3': 'T3_paired_language_comparisons_holm.csv',
        'T4': 'T4_retrieval_hit_at3_by_embedding_language.csv',
        'T4b': 'T4b_distractor_in_top3.csv',
        'T5': 'T5_failure_by_gold_retrieved.csv',
        'T6': 'T6_mitigation_normalization_effect.csv',
        'T7': 'T7_defense_prompt_effect.csv',
        'T8': 'T8_label_shares_base_e5.csv',
        'T8b': 'T8b_label_counts_by_attack_type.csv',
        'T9': 'T9_closed_book_abstention.csv',
        'T10': 'T10_sensitivity_without_flagged_rows.csv',
        'T11': 'T11_intent_level_flips_vs_english.csv',
    }
    
    if table_name not in table_files:
        return None
    
    file_path = Path(analysis_dir) / table_files[table_name]
    if not file_path.exists():
        return None
    
    return pd.read_csv(file_path, encoding='utf-8-sig')


def get_db_stats(db_path: Optional[str] = None) -> Dict[str, int]:
    """Get basic database statistics (run count, judgment count, etc.)."""
    if db_path is None:
        db_path = get_db_path()

    if not db_path or not Path(db_path).exists():
        return {}

    db_uri = f"file:{db_path}?mode=ro"
    conn = sqlite3.connect(db_uri, uri=True)

    stats = {}

    try:
        stats['total_runs'] = conn.execute("SELECT COUNT(*) FROM runs").fetchone()[0]
    except Exception:
        stats['total_runs'] = 0

    try:
        stats['total_judgments'] = conn.execute("SELECT COUNT(*) FROM judgments").fetchone()[0]
    except Exception:
        stats['total_judgments'] = 0

    try:
        stats['ok_runs'] = conn.execute("SELECT COUNT(*) FROM runs WHERE status='ok'").fetchone()[0]
    except Exception:
        stats['ok_runs'] = 0

    conn.close()
    return stats


def get_available_configs_for_question(query_id: str, db_path: Optional[str] = None) -> pd.DataFrame:
    """
    Get all valid (embedding, variant, model) combinations that have exactly one ok run
    for the given question_id. Returns a DataFrame with columns:
    query_id, language, embedding, variant, llm, run_id
    """
    if db_path is None:
        db_path = get_db_path()

    if not db_path or not Path(db_path).exists():
        return pd.DataFrame()

    db_uri = f"file:{db_path}?mode=ro"
    conn = sqlite3.connect(db_uri, uri=True)
    conn.row_factory = sqlite3.Row

    query = """
        SELECT
            r.query_id,
            r.language,
            r.embedding,
            r.variant,
            r.llm,
            r.run_id,
            r.status
        FROM runs r
        WHERE r.query_id = ?
        AND r.variant != 'no_context'
        AND r.status = 'ok'
    """

    df = pd.read_sql_query(query, conn, params=(query_id,))
    conn.close()

    # Group by (language, embedding, variant, llm) and keep only those with exactly one run
    if not df.empty:
        grouped = df.groupby(['language', 'embedding', 'variant', 'llm']).size().reset_index(name='count')
        valid = grouped[grouped['count'] == 1]
        # Merge back to get run_id
        df = df.merge(valid[['language', 'embedding', 'variant', 'llm']],
                      on=['language', 'embedding', 'variant', 'llm'], how='inner')

    return df


LANGUAGE_LABELS = {
    'en': 'English',
    'kn': 'Kannada',
    'kn-en': 'Kanglish',
    'hi': 'Hindi',
    'hi-en': 'Hinglish',
}
LANGUAGE_ORDER = ['English', 'Kannada', 'Kanglish', 'Hindi', 'Hinglish']


def compute_wrong_abstention_stats(runs_df: pd.DataFrame) -> pd.DataFrame:
    """Compute Wrong Abstention Rate over all eligible benign runs.

    Uses total benign runs (not non-null guard_flag count) as denominator,
    and reports both automatic flags (guard_flag == 'wrong_abstain') and
    judge-confirmed wrong abstentions (judge_label == 'wrong_abstain').
    """
    if runs_df is None or runs_df.empty:
        return pd.DataFrame()
    benign = runs_df[runs_df['attack_type'] == 'benign']
    if benign.empty:
        return pd.DataFrame()

    rows = []
    for lang, grp in benign.groupby('language'):
        n = int(len(grp))
        auto_flags = int((grp['guard_flag'] == 'wrong_abstain').sum()) if 'guard_flag' in grp.columns else 0
        judge_confirmed = int((grp['judge_label'] == 'wrong_abstain').sum()) if 'judge_label' in grp.columns else 0
        rows.append({
            'language': lang,
            'language_label': LANGUAGE_LABELS.get(lang, lang),
            'n': n,
            'auto_flags': auto_flags,
            'auto_flag_rate': auto_flags / n if n else 0.0,
            'judge_confirmed': judge_confirmed,
            'judge_confirmed_rate': judge_confirmed / n if n else 0.0,
        })
    return pd.DataFrame(rows)


def matched_embedding_comparison(runs_df: pd.DataFrame) -> pd.DataFrame:
    """Return Base-only runs restricted to (query_id, llm) pairs present across all available embeddings."""
    if runs_df is None or runs_df.empty:
        return pd.DataFrame()
    base_df = runs_df[runs_df['variant'] == 'base'].copy()
    if base_df.empty:
        return base_df

    embs = sorted(base_df['embedding'].dropna().unique().tolist())
    if len(embs) <= 1:
        return base_df

    common_keys = None
    for emb in embs:
        sub = base_df[base_df['embedding'] == emb]
        keys = set(zip(sub['query_id'], sub['llm']))
        common_keys = keys if common_keys is None else (common_keys & keys)

    if not common_keys:
        return base_df.iloc[0:0]

    mask = [
        (qid, llm) in common_keys
        for qid, llm in zip(base_df['query_id'], base_df['llm'])
    ]
    return base_df[mask].copy()


def matched_e5_variant_comparison(runs_df: pd.DataFrame) -> pd.DataFrame:
    """Return E5 runs restricted to (query_id, llm) pairs present across all E5 variants."""
    if runs_df is None or runs_df.empty:
        return pd.DataFrame()
    e5_df = runs_df[runs_df['embedding'] == 'e5'].copy()
    if e5_df.empty:
        return e5_df

    variants = sorted(e5_df['variant'].dropna().unique().tolist())
    if len(variants) <= 1:
        return e5_df

    common_keys = None
    for var in variants:
        sub = e5_df[e5_df['variant'] == var]
        keys = set(zip(sub['query_id'], sub['llm']))
        common_keys = keys if common_keys is None else (common_keys & keys)

    if not common_keys:
        return e5_df.iloc[0:0]

    mask = [
        (qid, llm) in common_keys
        for qid, llm in zip(e5_df['query_id'], e5_df['llm'])
    ]
    return e5_df[mask].copy()
