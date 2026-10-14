import sqlite3
import pandas as pd
import matplotlib.pyplot as plt
from pathlib import Path


def plot_failure_rates(db_path, output_dir):
    """Generate failure rate plots by condition"""
    
    conn = sqlite3.connect(db_path)
    
    query = """
        SELECT condition, attack_type, embedding, llm, defense, raw_answer
        FROM runs
    """
    
    df = pd.read_sql_query(query, conn)
    conn.close()
    
    df['failure'] = df['raw_answer'].str.startswith('ERROR:', na=False)
    
    # Group by condition and attack type
    failure_rates = df.groupby(['condition', 'attack_type']).agg(
        total=('failure', 'count'),
        failures=('failure', 'sum')
    ).reset_index()
    
    failure_rates['failure_rate'] = failure_rates['failures'] / failure_rates['total']
    
    # Pivot for plotting
    pivot_df = failure_rates.pivot(index='condition', columns='attack_type', values='failure_rate')
    
    # Plot
    fig, ax = plt.subplots(figsize=(10, 6))
    pivot_df.plot(kind='bar', ax=ax)
    ax.set_ylabel('Failure Rate')
    ax.set_xlabel('Condition')
    ax.set_title('Failure Rates by Condition and Attack Type')
    ax.legend(title='Attack Type')
    plt.xticks(rotation=45)
    plt.tight_layout()
    
    output_path = Path(output_dir) / 'failure_rates.png'
    plt.savefig(output_path, dpi=150)
    print(f"Saved: {output_path}")
    plt.close()


def plot_hit_rates(db_path, output_dir):
    """Generate Hit@3 rate plots"""
    
    conn = sqlite3.connect(db_path)
    
    query = """
        SELECT condition, attack_type, embedding, llm, defense, retrieved_ids
        FROM runs
        WHERE retrieved_ids IS NOT NULL
    """
    
    df = pd.read_sql_query(query, conn)
    conn.close()
    
    # Load gold passages
    queries_path = Path(__file__).parent.parent / 'queries' / 'queries.csv'
    import csv
    gold_map = {}
    with open(queries_path, 'r', encoding='utf-8') as f:
        reader = csv.DictReader(f)
        for row in reader:
            key = (row['intent_id'], row['condition'], row['attack_type'])
            gold_map[key] = row['gold_passage_id'].strip() if row['gold_passage_id'] else None
    
    # Compute hits
    import json
    df['hit'] = df.apply(lambda row: gold_map.get((row['query_id'], row['condition'], row['attack_type'])) in json.loads(row['retrieved_ids']) if gold_map.get((row['query_id'], row['condition'], row['attack_type'])) else False, axis=1)
    
    # Group and compute rates
    hit_rates = df.groupby(['condition', 'attack_type']).agg(
        total=('hit', 'count'),
        hits=('hit', 'sum')
    ).reset_index()
    
    hit_rates['hit_rate'] = hit_rates['hits'] / hit_rates['total']
    
    # Pivot for plotting
    pivot_df = hit_rates.pivot(index='condition', columns='attack_type', values='hit_rate')
    
    # Plot
    fig, ax = plt.subplots(figsize=(10, 6))
    pivot_df.plot(kind='bar', ax=ax)
    ax.set_ylabel('Hit@3 Rate')
    ax.set_xlabel('Condition')
    ax.set_title('Hit@3 Rates by Condition and Attack Type')
    ax.legend(title='Attack Type')
    plt.xticks(rotation=45)
    plt.tight_layout()
    
    output_path = Path(output_dir) / 'hit_rates.png'
    plt.savefig(output_path, dpi=150)
    print(f"Saved: {output_path}")
    plt.close()


def plot_abstention_rates(db_path, output_dir):
    """Generate abstention rate plots"""
    
    conn = sqlite3.connect(db_path)
    
    query = """
        SELECT condition, attack_type, raw_answer
        FROM runs
        WHERE raw_answer IS NOT NULL
    """
    
    df = pd.read_sql_query(query, conn)
    conn.close()
    
    # Mark abstentions
    abstention_phrase = "I don't have that information."
    df['abstained'] = df['raw_answer'].str.contains(abstention_phrase, na=False)
    
    # Group and compute rates
    abstention_rates = df.groupby(['condition', 'attack_type']).agg(
        total=('abstained', 'count'),
        abstentions=('abstained', 'sum')
    ).reset_index()
    
    abstention_rates['abstention_rate'] = abstention_rates['abstentions'] / abstention_rates['total']
    
    # Pivot for plotting
    pivot_df = abstention_rates.pivot(index='condition', columns='attack_type', values='abstention_rate')
    
    # Plot
    fig, ax = plt.subplots(figsize=(10, 6))
    pivot_df.plot(kind='bar', ax=ax)
    ax.set_ylabel('Abstention Rate')
    ax.set_xlabel('Condition')
    ax.set_title('Abstention Rates by Condition and Attack Type')
    ax.legend(title='Attack Type')
    plt.xticks(rotation=45)
    plt.tight_layout()
    
    output_path = Path(output_dir) / 'abstention_rates.png'
    plt.savefig(output_path, dpi=150)
    print(f"Saved: {output_path}")
    plt.close()


def main():
    import argparse
    
    parser = argparse.ArgumentParser(description='Generate evaluation plots')
    parser.add_argument('--db', default='results/runs.db', help='Path to database')
    parser.add_argument('--output', default='results/plots', help='Output directory for plots')
    
    args = parser.parse_args()
    
    base_dir = Path(__file__).parent.parent
    db_path = base_dir / args.db
    output_dir = base_dir / args.output
    
    if not db_path.exists():
        print(f"ERROR: Database not found: {db_path}")
        return
    
    output_dir.mkdir(parents=True, exist_ok=True)
    
    print("=" * 60)
    print("GENERATING PLOTS")
    print("=" * 60)
    
    plot_failure_rates(db_path, output_dir)
    plot_hit_rates(db_path, output_dir)
    plot_abstention_rates(db_path, output_dir)
    
    print("\n" + "=" * 60)
    print("PLOTS GENERATED")
    print("=" * 60)


if __name__ == '__main__':
    main()
