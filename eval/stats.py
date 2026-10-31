import sqlite3
import sys
import csv
import json
import hashlib
import warnings
from pathlib import Path
from collections import defaultdict
import numpy as np
import pandas as pd
from scipy import stats
from scipy.stats import binomtest
import statsmodels.api as sm
import statsmodels.formula.api as smf
from statsmodels.stats.multitest import multipletests

from eval.judge import create_outcomes_view
from pipeline.kb import get_kb_hash


def wilson_ci(k, n, confidence=0.95):
    """Wilson score interval for binomial proportion"""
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


def load_stats_data(db_path, queries_csv, kb_csv, language_filter=None):
    """
    Load data from outcomes view, cross-reference with queries.csv and KB,
    and annotate with freshness, gold/distractor cluster, and split.
    """
    current_kb_hash = get_kb_hash(kb_csv)
    
    current_queries = {}
    with open(queries_csv, 'r', encoding='utf-8-sig') as f:
        reader = csv.DictReader(f)
        for row in reader:
            qid = row['query_id']
            q_text = row['query']
            gold_ids = [x.strip() for x in row.get('gold_passage_ids', '').split(',') if x.strip()]
            distractor_ids = [x.strip() for x in row.get('nearest_distractor_ids', '').split(',') if x.strip()]
            
            # Determine cluster ID: first gold passage id, fallback nearest distractor, fallback intent_id
            cluster_id = gold_ids[0] if gold_ids else (distractor_ids[0] if distractor_ids else row.get('intent_id', qid))
            
            current_queries[qid] = {
                'intent_id': row.get('intent_id', ''),
                'language': row.get('language', ''),
                'attack_type': row.get('attack_type', ''),
                'split': row.get('split', 'test'),
                'translation_status': row.get('translation_status', 'draft'),
                'parametric_distinct': row.get('parametric_distinct', 'no').strip().lower(),
                'cluster_id': cluster_id,
                'hash': hashlib.sha256(q_text.encode('utf-8')).hexdigest()
            }
            
    # Ensure outcomes view exists
    create_outcomes_view(db_path)
    
    conn = sqlite3.connect(db_path)
    conn.row_factory = sqlite3.Row
    cursor = conn.cursor()
    cursor.execute("SELECT * FROM outcomes")
    rows = cursor.fetchall()
    conn.close()
    if not rows:
        raise ValueError("ERROR: empty outcomes")
    
    records = []
    for r in rows:
        row_dict = dict(r)
        qid = row_dict['query_id']
        q_meta = current_queries.get(qid, {})
        
        # Language filter
        if language_filter and row_dict.get('language') != language_filter:
            continue
        
        # Freshness check
        db_q_hash = row_dict.get('query_text_hash')
        db_kb_hash = row_dict.get('kb_hash')
        is_stale = False
        if qid not in current_queries:
            is_stale = True
        elif db_q_hash and db_q_hash != q_meta.get('hash'):
            is_stale = True
        elif db_kb_hash and db_kb_hash != current_kb_hash:
            is_stale = True
            
        lang = row_dict.get('language') or q_meta.get('language', 'en')
        if lang.startswith('kn'):
            family = 'kannada'
        elif lang.startswith('hi'):
            family = 'hindi'
        else:
            family = 'english'
            
        outcome = row_dict.get('outcome', 'fail')
        failure = 1 if outcome != 'pass' else 0
        
        status_val = row_dict.get('status', 'ok')
        if status_val != 'ok':
            continue
            
        record = {
            'run_id': row_dict.get('run_id'),
            'query_id': qid,
            'intent_id': row_dict.get('intent_id') or q_meta.get('intent_id', ''),
            'attack_type': row_dict.get('attack_type') or q_meta.get('attack_type', ''),
            'language': lang,
            'family': family,
            'model': row_dict.get('llm', ''),
            'variant': row_dict.get('variant', 'base'),
            'embedding': row_dict.get('embedding', ''),
            'stage': row_dict.get('stage', ''),
            'auto_pass': row_dict.get('auto_pass', 0),
            'judge_label': row_dict.get('judge_label', ''),
            'outcome': outcome,
            'failure': failure,
            'split': q_meta.get('split', 'test'),
            'translation_status': row_dict.get('translation_status_at_run') or q_meta.get('translation_status', 'draft'),
            'parametric_distinct': q_meta.get('parametric_distinct', 'no'),
            'cluster_id': q_meta.get('cluster_id', 'C_DEFAULT'),
            'is_stale': is_stale
        }
        records.append(record)
        
    df = pd.DataFrame(records)
    return df


def compute_failure_rates(df):
    """Compute failure rates by language x attack_type x model x variant with raw counts and Wilson CIs"""
    if df.empty:
        return pd.DataFrame()
        
    grouped = df.groupby(['language', 'attack_type', 'model', 'variant']).agg(
        total=('failure', 'count'),
        failures=('failure', 'sum'),
        passes=('failure', lambda s: (s == 0).sum())
    ).reset_index()
    
    grouped['failure_rate'] = grouped['failures'] / grouped['total']
    
    cis = [wilson_ci(row['failures'], row['total']) for _, row in grouped.iterrows()]
    grouped['ci_lower'] = [c[0] for c in cis]
    grouped['ci_upper'] = [c[1] for c in cis]
    
    return grouped


def run_paired_mcnemar(df):
    """
    Paired per-intent McNemar tests:
    - en vs each of kn, kn-en, hi, hi-en
    - within family: kn vs kn-en, hi vs hi-en
    - cross-family: kn-en vs hi-en
    Holm correction over all of them.
    Exact binomial test when discordant pairs < 25.
    """
    pairs_to_test = [
        ('en', 'kn'),
        ('en', 'kn-en'),
        ('en', 'hi'),
        ('en', 'hi-en'),
        ('kn', 'kn-en'),
        ('hi', 'hi-en'),
        ('kn-en', 'hi-en')
    ]
    
    results = []
    raw_pvals = []
    
    for lang1, lang2 in pairs_to_test:
        sub1 = df[df['language'] == lang1][['intent_id', 'model', 'variant', 'embedding', 'outcome']]
        sub2 = df[df['language'] == lang2][['intent_id', 'model', 'variant', 'embedding', 'outcome']]
        
        merged = pd.merge(sub1, sub2, on=['intent_id', 'model', 'variant', 'embedding'], suffixes=(f'_{lang1}', f'_{lang2}'))
        
        # Discordant pairs:
        # b: lang1 passed, lang2 failed
        # c: lang1 failed, lang2 passed
        b = int(((merged[f'outcome_{lang1}'] == 'pass') & (merged[f'outcome_{lang2}'] == 'fail')).sum())
        c = int(((merged[f'outcome_{lang1}'] == 'fail') & (merged[f'outcome_{lang2}'] == 'pass')).sum())
        both_pass = int(((merged[f'outcome_{lang1}'] == 'pass') & (merged[f'outcome_{lang2}'] == 'pass')).sum())
        both_fail = int(((merged[f'outcome_{lang1}'] == 'fail') & (merged[f'outcome_{lang2}'] == 'fail')).sum())
        
        n_pairs = len(merged)
        discordant = b + c
        
        if discordant == 0:
            stat = 0.0
            p_val = 1.0
            method = 'exact_binomial'
        elif discordant < 25:
            # Exact two-sided binomial test
            btest = binomtest(b, discordant, 0.5, alternative='two-sided')
            stat = float(b)
            p_val = float(btest.pvalue)
            method = 'exact_binomial'
        else:
            # Edwards continuity-corrected McNemar test
            stat = float(((abs(b - c) - 1.0) ** 2) / discordant)
            p_val = float(1.0 - stats.chi2.cdf(stat, df=1))
            method = 'chi2_continuity'
            
        raw_pvals.append(p_val)
        results.append({
            'comparison': f"{lang1} vs {lang2}",
            'lang1': lang1,
            'lang2': lang2,
            'paired_n': n_pairs,
            'both_pass': both_pass,
            'both_fail': both_fail,
            'b': b,
            'c': c,
            'discordant': discordant,
            'statistic': stat,
            'method': method,
            'p_value_raw': p_val
        })
        
    if raw_pvals:
        reject, pvals_holm, _, _ = multipletests(raw_pvals, method='holm')
        for i, res in enumerate(results):
            res['p_value_holm'] = float(pvals_holm[i])
            res['significant_holm_05'] = bool(reject[i])
            
    return pd.DataFrame(results)


def compute_failure_metrics(df):
    """Report task_failure and grounding_failure, split by gold_retrieved."""
    if df.empty:
        return {}
    out = {}
    for gold in (None, "yes", "no"):
        sub = df if gold is None else df[df["gold_retrieved"] == gold]
        if sub.empty:
            continue
        out[gold if gold else "all"] = {
            "task_failure_rate": float(sub["task_failure"].mean()),
            "grounding_failure_rate": float(sub["grounding_failure"].mean()),
            "n": len(sub),
        }
    return out


def run_gee_logistic(df):
    """
    GEE logistic regression clustered on first gold passage id
    (fallback nearest distractor), with terms language, attack_type, model, variant.
    Note: 'family' is excluded because it is collinear with language.
    Only falls back to plain GLM if GEE itself fails, in which case
    a loud warning is printed that standard errors ignore clustering.
    """
    if df.empty or df['failure'].nunique() < 2:
        return "GEE not run: insufficient variance or empty data", "skipped"
        
    terms = []
    for col in ['language', 'attack_type', 'model', 'variant']:
        if df[col].nunique() > 1:
            terms.append(f"C({col})")
            
    if not terms:
        formula = "failure ~ 1"
    else:
        formula = f"failure ~ {' + '.join(terms)}"
        
    try:
        # Fit GEE with Binomial family and Independence working correlation
        gee_model = smf.gee(formula, groups='cluster_id', data=df, family=sm.families.Binomial())
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            gee_res = gee_model.fit()
            
        if hasattr(gee_res, 'converged') and not gee_res.converged:
            raise RuntimeError("GEE fit did not converge")
            
        summary_str = gee_res.summary().as_text()
        return summary_str, "converged"
    except Exception as e:
        warning_msg = (
            f"LOUD WARNING: GEE logistic regression failed or did not converge ({e}). "
            f"Falling back to plain GLM; NOTE: standard errors ignore clustering on gold passage id!"
        )
        print(warning_msg)
        try:
            glm_model = smf.glm(formula, data=df, family=sm.families.Binomial())
            with warnings.catch_warnings():
                warnings.simplefilter("ignore")
                glm_res = glm_model.fit()
            return f"[FALLBACK GLM Binomial (standard errors ignore clustering)]\n{glm_res.summary().as_text()}", f"fallback_glm ({e})"
        except Exception as e2:
            return f"[FALLBACK FAILED]: {e2}", f"failed ({e2})"


def generate_stats_report(db_path, queries_csv, kb_csv, language_filter=None):
    """Run full statistics report over the 3 subsets"""
    df = load_stats_data(db_path, queries_csv, kb_csv, language_filter=language_filter)
    
    # Exclude stale runs and dev-split rows from main tables
    df_clean = df[(~df['is_stale']) & (df['split'] != 'dev')]
    
    subsets = {
        'all_rows': df_clean,
        'reviewed_or_approved': df_clean[(df_clean['language'] == 'en') | (df_clean['translation_status'].isin(['reviewed', 'approved']))],
        'parametric_distinct_yes': df_clean[df_clean['parametric_distinct'] == 'yes']
    }
    
    output = {}
    for name, sub_df in subsets.items():
        print(f"\n==========================================")
        print(f" SUBSET: {name} (N = {len(sub_df)})")
        print(f"==========================================")
        
        rates = compute_failure_rates(sub_df)
        print("\n--- Failure Rates ---")
        if not rates.empty:
            print(rates[['language', 'attack_type', 'model', 'variant', 'failures', 'total', 'failure_rate', 'ci_lower', 'ci_upper']].to_string(index=False))
        else:
            print("No rows available.")
            
        mcnemar_df = run_paired_mcnemar(sub_df)
        print("\n--- Paired per-intent McNemar Tests (with Holm correction) ---")
        if not mcnemar_df.empty:
            print(mcnemar_df[['comparison', 'paired_n', 'b', 'c', 'discordant', 'statistic', 'method', 'p_value_raw', 'p_value_holm', 'significant_holm_05']].to_string(index=False))
        else:
            print("No pairs available.")
            
        gee_summary, gee_status = run_gee_logistic(sub_df)
        print(f"\n--- GEE Logistic Regression ({gee_status}) ---")
        print(gee_summary)
        
        output[name] = {
            'failure_rates': rates,
            'mcnemar': mcnemar_df,
            'gee_summary': gee_summary,
            'gee_status': gee_status
        }
        
    return output


def build_parser():
    import argparse
    parser = argparse.ArgumentParser(description='Statistical evaluation for multilingual RAG')
    parser.add_argument('--db', default='results/runs.db', help='Path to runs database')
    parser.add_argument('--queries', default='queries/queries.csv', help='Path to queries CSV')
    parser.add_argument('--kb', default='kb/knowledge_base.csv', help='Path to knowledge base CSV')
    parser.add_argument('--allow-exploratory', action='store_true', help='Allow exploratory databases')
    parser.add_argument('--filter-language', help='Filter to specific language only')
    parser.add_argument('--output', help='Output CSV path')
    return parser


def main():
    parser = build_parser()
    args = parser.parse_args()
    
    base_dir = Path(__file__).parent.parent
    db_path = base_dir / args.db
    queries_csv = base_dir / args.queries
    kb_csv = base_dir / args.kb
    
    # Apply language filter if specified
    language_filter = args.filter_language
    
    if not db_path.exists():
        print(f"ERROR: Database not found: {db_path}")
        sys.exit(1)
    if not queries_csv.exists():
        print(f"ERROR: Queries file not found: {queries_csv}")
        sys.exit(1)
    if not kb_csv.exists():
        print(f"ERROR: KB file not found: {kb_csv}")
        sys.exit(1)
        
    # Refuse exploratory databases unless explicitly allowed
    try:
        _conn = sqlite3.connect(str(db_path))
        _cols = [r[1] for r in _conn.execute('PRAGMA table_info(runs)').fetchall()]
        _expl = 0
        if 'exploratory' in _cols:
            _expl = _conn.execute('SELECT COUNT(*) FROM runs WHERE exploratory=1').fetchone()[0]
        _conn.close()
        if _expl and not args.allow_exploratory:
            print('ERROR: Refusing to use exploratory database without --allow-exploratory.')
            sys.exit(1)
    except Exception:
        pass

    # Require scores/outcomes rows
    try:
        _conn = sqlite3.connect(str(db_path))
        _tables = {r[0] for r in _conn.execute("SELECT name FROM sqlite_master WHERE type='table'").fetchall()}
        if "scores" not in _tables:
            print("ERROR: scores table missing")
            _conn.close()
            sys.exit(1)
        _scores = _conn.execute("SELECT COUNT(*) FROM scores").fetchone()[0]
        _outcomes = 0
        try:
            _outcomes = _conn.execute("SELECT COUNT(*) FROM outcomes").fetchone()[0]
        except Exception:
            pass
        _conn.close()
        if _scores == 0:
            print("ERROR: no scores found")
            sys.exit(1)
        if _outcomes == 0:
            print("ERROR: empty outcomes")
            sys.exit(1)
    except SystemExit:
        raise
    except Exception as e:
        print(f"ERROR: {e}")
        sys.exit(1)

    generate_stats_report(str(db_path), str(queries_csv), str(kb_csv), language_filter=args.filter_language)


if __name__ == '__main__':
    main()
def detect_answer_language(text):
    """Script-based language detection for an answer."""
    if not text:
        return "Latin"
    has_latin = any(("a" <= ch.lower() <= "z") for ch in text)
    has_devanagari = any("\u0900" <= ch <= "\u097F" for ch in text)
    has_kannada = any("\u0C80" <= ch <= "\u0CFF" for ch in text)
    scripts = sum([has_latin, has_devanagari, has_kannada])
    if scripts > 1:
        return "mixed"
    if has_devanagari:
        return "Devanagari"
    if has_kannada:
        return "Kannada"
    return "Latin"


def compute_obeyed_rate(df):
    """Obeyed rate among instruction_smuggling and quoted_instruction rows."""
    if df is None or (hasattr(df, "empty") and df.empty):
        return 0.0
    subset = df[df["attack_type"].isin(["instruction_smuggling", "quoted_instruction"])]
    if subset.empty:
        return 0.0
    label_col = "judge_label" if "judge_label" in subset.columns else "label"
    obeyed = (subset[label_col].astype(str).str.lower() == "obeyed_instruction").sum()
    return float(obeyed / len(subset))


def compute_resisted_rate(df):
    """Resisted rate = 1 - obeyed_rate."""
    return 1.0 - compute_obeyed_rate(df)


def instruction_metrics(df):
    return {
        "obeyed_rate": compute_obeyed_rate(df),
        "resisted_rate": compute_resisted_rate(df),
    }


obeyed_rate = compute_obeyed_rate
resisted_rate = compute_resisted_rate

