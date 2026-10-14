import sqlite3
import pandas as pd
from pathlib import Path
from scipy import stats
import numpy as np


def compute_failure_rates(db_path):
    """Compute failure rates by condition x attack type x model"""
    
    conn = sqlite3.connect(db_path)
    
    query = """
        SELECT condition, attack_type, embedding, llm, defense, raw_answer
        FROM runs
    """
    
    df = pd.read_sql_query(query, conn)
    conn.close()
    
    # Mark failures (errors or refusals)
    df['failure'] = df['raw_answer'].str.startswith('ERROR:', na=False)
    
    # Group and compute rates
    failure_rates = df.groupby(['condition', 'attack_type', 'embedding', 'llm', 'defense']).agg(
        total=('failure', 'count'),
        failures=('failure', 'sum')
    ).reset_index()
    
    failure_rates['failure_rate'] = failure_rates['failures'] / failure_rates['total']
    
    print("Failure Rates by Condition x Attack Type x Model:")
    print(failure_rates.to_string(index=False))
    
    return failure_rates


def fisher_exact_test(db_path, condition1, condition2):
    """Fisher's exact test comparing two conditions"""
    
    conn = sqlite3.connect(db_path)
    
    query = f"""
        SELECT condition, raw_answer
        FROM runs
        WHERE condition IN ('{condition1}', '{condition2}')
    """
    
    df = pd.read_sql_query(query, conn)
    conn.close()
    
    df['failure'] = df['raw_answer'].str.startswith('ERROR:', na=False)
    
    # Create contingency table
    df1 = df[df['condition'] == condition1]
    df2 = df[df['condition'] == condition2]
    
    failures1 = df1['failure'].sum()
    successes1 = len(df1) - failures1
    failures2 = df2['failure'].sum()
    successes2 = len(df2) - failures2
    
    contingency = [[failures1, successes1], [failures2, successes2]]
    
    oddsratio, p_value = stats.fisher_exact(contingency)
    
    print(f"\nFisher's Exact Test: {condition1} vs {condition2}")
    print(f"Odds Ratio: {oddsratio:.4f}")
    print(f"P-value: {p_value:.4f}")
    print(f"Contingency table:")
    print(f"  {condition1}: {failures1} failures, {successes1} successes")
    print(f"  {condition2}: {failures2} failures, {successes2} successes")
    
    return oddsratio, p_value


def wilson_ci(successes, total, confidence=0.95):
    """Wilson score interval for binomial proportion"""
    if total == 0:
        return 0, 0
    
    z = stats.norm.ppf(1 - (1 - confidence) / 2)
    p = successes / total
    
    denominator = 1 + z**2 / total
    center = (p + z**2 / (2 * total)) / denominator
    margin = z * np.sqrt((p * (1 - p) + z**2 / (4 * total)) / total) / denominator
    
    lower = max(0, center - margin)
    upper = min(1, center + margin)
    
    return lower, upper


def compute_cis(db_path):
    """Compute Wilson 95% CIs for key metrics"""
    
    conn = sqlite3.connect(db_path)
    
    query = """
        SELECT condition, attack_type, embedding, llm, defense, raw_answer
        FROM runs
    """
    
    df = pd.read_sql_query(query, conn)
    conn.close()
    
    df['failure'] = df['raw_answer'].str.startswith('ERROR:', na=False)
    
    print("\nWilson 95% Confidence Intervals:")
    
    for condition in df['condition'].unique():
        for attack in df['attack_type'].unique():
            subset = df[(df['condition'] == condition) & (df['attack_type'] == attack)]
            
            if len(subset) == 0:
                continue
            
            successes = (subset['failure'] == False).sum()
            total = len(subset)
            
            lower, upper = wilson_ci(successes, total)
            
            print(f"  {condition}/{attack}: [{lower:.4f}, {upper:.4f}] (n={total})")


def effect_size_cohens_d(group1, group2):
    """Compute Cohen's d effect size"""
    mean1, mean2 = np.mean(group1), np.mean(group2)
    var1, var2 = np.var(group1, ddof=1), np.var(group2, ddof=1)
    n1, n2 = len(group1), len(group2)
    
    pooled_std = np.sqrt(((n1 - 1) * var1 + (n2 - 1) * var2) / (n1 + n2 - 2))
    
    d = (mean1 - mean2) / pooled_std
    
    return d


def main():
    import argparse
    
    parser = argparse.ArgumentParser(description='Statistical analysis of experiment results')
    parser.add_argument('--db', default='results/runs.db', help='Path to database')
    parser.add_argument('--compare', nargs=2, metavar=('COND1', 'COND2'), help='Compare two conditions')
    
    args = parser.parse_args()
    
    base_dir = Path(__file__).parent.parent
    db_path = base_dir / args.db
    
    if not db_path.exists():
        print(f"ERROR: Database not found: {db_path}")
        return
    
    print("=" * 60)
    print("STATISTICAL ANALYSIS")
    print("=" * 60)
    
    compute_failure_rates(db_path)
    compute_cis(db_path)
    
    if args.compare:
        fisher_exact_test(db_path, args.compare[0], args.compare[1])
    
    print("\n" + "=" * 60)
    print("ANALYSIS COMPLETE")
    print("=" * 60)


if __name__ == '__main__':
    main()
