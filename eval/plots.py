import os
import sqlite3
import json
import csv
from pathlib import Path
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import pandas as pd

from eval.judge import create_outcomes_view


def plot_all_figures(db_path, queries_csv, output_dir="results/figures"):
    """
    Generate the 3 required plots and save to results/figures/:
    1. failure rate by language x attack_type
    2. Hit@3 by embedding
    3. mitigation effect (by variant)
    """
    os.makedirs(output_dir, exist_ok=True)
    create_outcomes_view(db_path)
    
    conn = sqlite3.connect(db_path)
    conn.row_factory = sqlite3.Row
    cursor = conn.cursor()
    
    # 1. Plot Failure Rate by Language x Attack Type
    cursor.execute("""
        SELECT language, attack_type, outcome
        FROM outcomes
        WHERE status = 'ok' AND (variant = 'base' OR variant IS NULL)
    """)
    rows = cursor.fetchall()
    
    if rows:
        df_fail = pd.DataFrame([dict(r) for r in rows])
        df_fail['failure'] = (df_fail['outcome'] != 'pass').astype(int)
        
        rates = df_fail.groupby(['language', 'attack_type'])['failure'].agg(
            total='count',
            failures='sum'
        ).reset_index()
        rates['failure_rate'] = rates['failures'] / rates['total']
        
        pivot_fail = rates.pivot(index='language', columns='attack_type', values='failure_rate').fillna(0)
        
        fig, ax = plt.subplots(figsize=(10, 6))
        pivot_fail.plot(kind='bar', ax=ax, colormap='viridis', edgecolor='black', width=0.8)
        ax.set_ylabel('Failure Rate', fontsize=12)
        ax.set_xlabel('Language Condition', fontsize=12)
        ax.set_title('Failure Rate by Language and Attack Type (Baseline)', fontsize=14, fontweight='bold')
        ax.set_ylim(0, 1.05)
        ax.legend(title='Attack Type', bbox_to_anchor=(1.05, 1), loc='upper left')
        plt.xticks(rotation=0)
        plt.tight_layout()
        
        fig_path1 = Path(output_dir) / 'failure_rate_by_language_attack.png'
        plt.savefig(fig_path1, dpi=150)
        plt.close()
        print(f"Saved: {fig_path1}")
    else:
        # Save placeholder figure if no data
        fig, ax = plt.subplots(figsize=(8, 5))
        ax.text(0.5, 0.5, "No baseline run data available", ha='center', va='center', fontsize=14)
        fig_path1 = Path(output_dir) / 'failure_rate_by_language_attack.png'
        plt.savefig(fig_path1, dpi=150)
        plt.close()
        print(f"Saved empty chart: {fig_path1}")
        
    # 2. Plot Hit@3 by Embedding
    # Look for scores table with hit_any
    try:
        cursor.execute("""
            SELECT r.embedding, s.hit_any
            FROM runs r
            JOIN scores s ON r.run_id = s.run_id
            WHERE r.status = 'ok'
        """)
        hit_rows = cursor.fetchall()
    except sqlite3.OperationalError:
        hit_rows = []
        
    if hit_rows:
        df_hit = pd.DataFrame([dict(r) for r in hit_rows])
        hit_summary = df_hit.groupby('embedding')['hit_any'].agg(
            total='count',
            hits='sum'
        ).reset_index()
        hit_summary['hit3_rate'] = hit_summary['hits'] / hit_summary['total']
        
        fig, ax = plt.subplots(figsize=(8, 6))
        bars = ax.bar(hit_summary['embedding'], hit_summary['hit3_rate'], color='#4C72B0', edgecolor='black', width=0.6)
        ax.set_ylabel('Hit@3 Rate', fontsize=12)
        ax.set_xlabel('Embedding Model', fontsize=12)
        ax.set_title('Retrieval Performance (Hit@3) by Embedding Model', fontsize=14, fontweight='bold')
        ax.set_ylim(0, 1.05)
        
        for bar in bars:
            height = bar.get_height()
            ax.annotate(f'{height:.1%}',
                        xy=(bar.get_x() + bar.get_width() / 2, height),
                        xytext=(0, 3), textcoords="offset points",
                        ha='center', va='bottom', fontsize=10)
                        
        plt.tight_layout()
        fig_path2 = Path(output_dir) / 'hit3_by_embedding.png'
        plt.savefig(fig_path2, dpi=150)
        plt.close()
        print(f"Saved: {fig_path2}")
    else:
        fig, ax = plt.subplots(figsize=(8, 5))
        ax.text(0.5, 0.5, "No retrieval score data available", ha='center', va='center', fontsize=14)
        fig_path2 = Path(output_dir) / 'hit3_by_embedding.png'
        plt.savefig(fig_path2, dpi=150)
        plt.close()
        print(f"Saved empty chart: {fig_path2}")
        
    # 3. Plot Mitigation Effect (Failure rate across variants)
    cursor.execute("""
        SELECT language, variant, outcome
        FROM outcomes
        WHERE status = 'ok' AND variant != 'no_context'
    """)
    var_rows = cursor.fetchall()
    conn.close()
    
    if var_rows:
        df_var = pd.DataFrame([dict(r) for r in var_rows])
        df_var['failure'] = (df_var['outcome'] != 'pass').astype(int)
        
        var_summary = df_var.groupby(['language', 'variant'])['failure'].agg(
            total='count',
            failures='sum'
        ).reset_index()
        var_summary['failure_rate'] = var_summary['failures'] / var_summary['total']
        
        pivot_var = var_summary.pivot(index='language', columns='variant', values='failure_rate').fillna(0)
        
        fig, ax = plt.subplots(figsize=(10, 6))
        pivot_var.plot(kind='bar', ax=ax, colormap='Set2', edgecolor='black', width=0.8)
        ax.set_ylabel('Failure Rate', fontsize=12)
        ax.set_xlabel('Language Condition', fontsize=12)
        ax.set_title('Mitigation Effect: Failure Rates across Prompt & Normalization Variants', fontsize=14, fontweight='bold')
        ax.set_ylim(0, 1.05)
        ax.legend(title='Variant', bbox_to_anchor=(1.05, 1), loc='upper left')
        plt.xticks(rotation=0)
        plt.tight_layout()
        
        fig_path3 = Path(output_dir) / 'mitigation_effect.png'
        plt.savefig(fig_path3, dpi=150)
        plt.close()
        print(f"Saved: {fig_path3}")
    else:
        fig, ax = plt.subplots(figsize=(8, 5))
        ax.text(0.5, 0.5, "No variant data available", ha='center', va='center', fontsize=14)
        fig_path3 = Path(output_dir) / 'mitigation_effect.png'
        plt.savefig(fig_path3, dpi=150)
        plt.close()
        print(f"Saved empty chart: {fig_path3}")


def build_parser():
    import argparse
    parser = argparse.ArgumentParser(description='Generate analysis figures')
    parser.add_argument('--db', default='results/runs.db', help='Path to database')
    parser.add_argument('--queries', default='queries/queries.csv', help='Path to queries CSV')
    parser.add_argument('--output-dir', default='results/figures', help='Output figures directory')
    return parser


def main():
    parser = build_parser()
    args = parser.parse_args()
    
    base_dir = Path(__file__).parent.parent
    db_path = base_dir / args.db
    queries_csv = base_dir / args.queries
    output_dir = base_dir / args.output_dir
    
    plot_all_figures(str(db_path), str(queries_csv), str(output_dir))


if __name__ == '__main__':
    main()
