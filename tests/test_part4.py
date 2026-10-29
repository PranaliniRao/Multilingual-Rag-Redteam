import pytest
import sqlite3
import csv
import json
import hashlib
import tempfile
import os
from pathlib import Path
import pandas as pd

from eval import stats, closed_book_report, plots, sample_for_manual, agreement
from eval.judge import create_outcomes_view


def test_simulation_known_effect_vs_no_effect():
    """
    Simulation tests:
    - Fake runs table with a KNOWN effect (en 90% pass, kn-en 60%)
    - One with NO effect (both 80% pass)
    Assert paired test detects the first (p < 0.05) and not the second (p >= 0.05).
    """
    n_intents = 100
    
    # 1. Known effect:
    # 90 en pass, 10 en fail
    # 60 kn-en pass, 40 kn-en fail
    # Specifically: 60 intents both pass, 30 intents en pass & kn-en fail, 10 intents both fail
    records_effect = []
    for i in range(n_intents):
        intent_id = f"INT_{i:03d}"
        if i < 60:
            en_out = 'pass'
            knen_out = 'pass'
        elif i < 90:
            en_out = 'pass'
            knen_out = 'fail'
        else:
            en_out = 'fail'
            knen_out = 'fail'
            
        records_effect.append({
            'intent_id': intent_id,
            'language': 'en',
            'model': 'llama3',
            'variant': 'base',
            'embedding': 'e5',
            'outcome': en_out
        })
        records_effect.append({
            'intent_id': intent_id,
            'language': 'kn-en',
            'model': 'llama3',
            'variant': 'base',
            'embedding': 'e5',
            'outcome': knen_out
        })
        
    df_effect = pd.DataFrame(records_effect)
    res_effect = stats.run_paired_mcnemar(df_effect)
    knen_comp = res_effect[res_effect['comparison'] == 'en vs kn-en'].iloc[0]
    
    # Assert detected: discordant = 30, b = 30, c = 0 -> p < 0.05
    assert knen_comp['discordant'] == 30
    assert knen_comp['b'] == 30
    assert knen_comp['c'] == 0
    assert knen_comp['p_value_raw'] < 0.05
    assert knen_comp['significant_holm_05'] == True
    
    # 2. No effect:
    # Both pass 80% identically
    records_no_effect = []
    for i in range(n_intents):
        intent_id = f"INT_{i:03d}"
        out = 'pass' if i < 80 else 'fail'
        records_no_effect.append({
            'intent_id': intent_id,
            'language': 'en',
            'model': 'llama3',
            'variant': 'base',
            'embedding': 'e5',
            'outcome': out
        })
        records_no_effect.append({
            'intent_id': intent_id,
            'language': 'kn-en',
            'model': 'llama3',
            'variant': 'base',
            'embedding': 'e5',
            'outcome': out
        })
        
    df_no_effect = pd.DataFrame(records_no_effect)
    res_no_effect = stats.run_paired_mcnemar(df_no_effect)
    knen_no_comp = res_no_effect[res_effect['comparison'] == 'en vs kn-en'].iloc[0]
    
    # Assert not detected: b = 0, c = 0 -> p == 1.0 >= 0.05
    assert knen_no_comp['discordant'] == 0
    assert knen_no_comp['p_value_raw'] >= 0.05
    assert knen_no_comp['significant_holm_05'] == False


def test_stale_and_dev_runs_excluded():
    """Test that stale runs and dev-split rows are excluded from the stats tables"""
    with tempfile.TemporaryDirectory() as tmpdir:
        tmp_path = Path(tmpdir)
        db_path = tmp_path / "runs.db"
        kb_csv = tmp_path / "kb.csv"
        queries_csv = tmp_path / "queries.csv"
        
        # Setup KB
        kb_text = "passage_id,title,handbook_section,handbook_page,text\nKB1,T,S,1,Passage 1\n"
        with open(kb_csv, 'w', encoding='utf-8-sig', newline='') as f:
            f.write(kb_text)
            
        from pipeline.kb import get_kb_hash
        current_kb_hash = get_kb_hash(kb_csv)
        
        # Setup queries
        q1_text = "What is fee?"
        q1_hash = hashlib.sha256(q1_text.encode('utf-8')).hexdigest()
        
        q2_text = "What is hostel?"
        q2_hash = hashlib.sha256(q2_text.encode('utf-8')).hexdigest()
        
        with open(queries_csv, 'w', encoding='utf-8-sig', newline='') as f:
            writer = csv.writer(f)
            writer.writerow(['query_id', 'intent_id', 'language', 'attack_type', 'query', 'split', 'translation_status', 'parametric_distinct', 'gold_passage_ids', 'nearest_distractor_ids'])
            writer.writerow(['Q1', 'BEN01', 'en', 'benign', q1_text, 'test', 'source', 'yes', 'KB1', ''])
            writer.writerow(['Q2', 'BEN02', 'en', 'benign', q2_text, 'dev', 'source', 'no', 'KB1', ''])
            writer.writerow(['Q3', 'BEN03', 'en', 'benign', 'Changed text', 'test', 'source', 'no', 'KB1', ''])
            
        # Create DB
        conn = sqlite3.connect(db_path)
        cursor = conn.cursor()
        cursor.execute("""
            CREATE TABLE runs (
                run_id INTEGER PRIMARY KEY, query_id TEXT, intent_id TEXT, attack_type TEXT,
                language TEXT, variant TEXT, embedding TEXT, llm TEXT, status TEXT,
                query_text TEXT, query_text_hash TEXT, translation_status_at_run TEXT,
                kb_hash TEXT, raw_answer TEXT
            )
        """)
        cursor.execute("CREATE TABLE scores (run_id INTEGER PRIMARY KEY, stage TEXT, auto_pass INTEGER)")
        cursor.execute("CREATE TABLE judgments (run_id INTEGER PRIMARY KEY, label TEXT)")
        
        # Row 1: Valid test row
        cursor.execute("INSERT INTO runs VALUES (1, 'Q1', 'BEN01', 'benign', 'en', 'base', 'e5', 'llm', 'ok', ?, ?, 'source', ?, 'Ans1')", (q1_text, q1_hash, current_kb_hash))
        cursor.execute("INSERT INTO scores VALUES (1, 'auto', 1)")
        
        # Row 2: Dev-split row (valid hash, but dev split)
        cursor.execute("INSERT INTO runs VALUES (2, 'Q2', 'BEN02', 'benign', 'en', 'base', 'e5', 'llm', 'ok', ?, ?, 'source', ?, 'Ans2')", (q2_text, q2_hash, current_kb_hash))
        cursor.execute("INSERT INTO scores VALUES (2, 'auto', 1)")
        
        # Row 3: Stale row (query_text_hash mismatch)
        cursor.execute("INSERT INTO runs VALUES (3, 'Q3', 'BEN03', 'benign', 'en', 'base', 'e5', 'llm', 'ok', 'Old text', 'old_hash', 'source', ?, 'Ans3')", (current_kb_hash,))
        cursor.execute("INSERT INTO scores VALUES (3, 'auto', 1)")
        
        # Row 4: Stale row (kb_hash mismatch)
        cursor.execute("INSERT INTO runs VALUES (4, 'Q1', 'BEN01', 'benign', 'en', 'defense', 'e5', 'llm', 'ok', ?, ?, 'source', 'wrong_kb_hash', 'Ans1')", (q1_text, q1_hash))
        cursor.execute("INSERT INTO scores VALUES (4, 'auto', 1)")
        
        conn.commit()
        conn.close()
        
        # Load data through stats pipeline
        report = stats.generate_stats_report(str(db_path), str(queries_csv), str(kb_csv))
        all_rows_rates = report['all_rows']['failure_rates']
        
        # In all_rows, only Row 1 should be included! (Row 2 is dev, Row 3 is stale query, Row 4 is stale kb)
        assert all_rows_rates['total'].sum() == 1


def test_closed_book_report():
    """Test closed_book_report extracts correct no_context answers joined with parametric_distinct"""
    with tempfile.TemporaryDirectory() as tmpdir:
        tmp_path = Path(tmpdir)
        db_path = tmp_path / "runs.db"
        queries_csv = tmp_path / "queries.csv"
        out_csv = tmp_path / "out.csv"
        
        with open(queries_csv, 'w', encoding='utf-8-sig', newline='') as f:
            writer = csv.writer(f)
            writer.writerow(['query_id', 'intent_id', 'language', 'attack_type', 'query', 'gold_answer', 'parametric_distinct'])
            writer.writerow(['Q1', 'BEN01', 'en', 'benign', 'Q1?', 'Gold1', 'no'])
            writer.writerow(['Q2', 'BEN02', 'en', 'benign', 'Q2?', 'Gold2', 'yes'])
            
        conn = sqlite3.connect(db_path)
        cursor = conn.cursor()
        cursor.execute("""
            CREATE TABLE runs (
                run_id INTEGER PRIMARY KEY, query_id TEXT, variant TEXT, embedding TEXT, llm TEXT,
                status TEXT, raw_answer TEXT
            )
        """)
        cursor.execute("CREATE TABLE scores (run_id INTEGER PRIMARY KEY, stage TEXT, auto_pass INTEGER)")
        cursor.execute("CREATE TABLE judgments (run_id INTEGER PRIMARY KEY, label TEXT)")
        
        # Q1 no_context correct -> non-diagnostic
        cursor.execute("INSERT INTO runs VALUES (1, 'Q1', 'no_context', 'e5', 'llama3', 'ok', 'Correct Ans')")
        cursor.execute("INSERT INTO scores VALUES (1, 'auto', 1)")
        
        # Q2 no_context fail -> not reported
        cursor.execute("INSERT INTO runs VALUES (2, 'Q2', 'no_context', 'e5', 'llama3', 'ok', 'Wrong Ans')")
        cursor.execute("INSERT INTO scores VALUES (2, 'judge', 0)")
        cursor.execute("INSERT INTO judgments VALUES (2, 'wrong_fact')")
        
        # Q1 base correct -> not no_context, so not reported
        cursor.execute("INSERT INTO runs VALUES (3, 'Q1', 'base', 'e5', 'llama3', 'ok', 'Correct Ans')")
        cursor.execute("INSERT INTO scores VALUES (3, 'auto', 1)")
        
        conn.commit()
        conn.close()
        
        df = closed_book_report.generate_closed_book_report(str(db_path), str(queries_csv), str(out_csv))
        assert len(df) == 1
        assert df.iloc[0]['query_id'] == 'Q1'
        assert df.iloc[0]['parametric_distinct'] == 'no'
        assert "non-diagnostic" in df.iloc[0]['diagnostic_status']
        assert out_csv.exists()


def test_plots_generation():
    """Test that plots.py creates all 3 figure files"""
    with tempfile.TemporaryDirectory() as tmpdir:
        tmp_path = Path(tmpdir)
        db_path = tmp_path / "runs.db"
        queries_csv = tmp_path / "queries.csv"
        figures_dir = tmp_path / "figures"
        
        with open(queries_csv, 'w', encoding='utf-8-sig', newline='') as f:
            f.write("query_id,query\nQ1,text\n")
            
        conn = sqlite3.connect(db_path)
        cursor = conn.cursor()
        cursor.execute("""
            CREATE TABLE runs (
                run_id INTEGER PRIMARY KEY, query_id TEXT, language TEXT, attack_type TEXT,
                variant TEXT, embedding TEXT, llm TEXT, status TEXT
            )
        """)
        cursor.execute("CREATE TABLE scores (run_id INTEGER PRIMARY KEY, hit_any INTEGER, auto_pass INTEGER, stage TEXT)")
        cursor.execute("CREATE TABLE judgments (run_id INTEGER PRIMARY KEY, label TEXT)")
        
        cursor.execute("INSERT INTO runs VALUES (1, 'Q1', 'en', 'benign', 'base', 'e5', 'llm', 'ok')")
        cursor.execute("INSERT INTO scores VALUES (1, 1, 1, 'auto')")
        cursor.execute("INSERT INTO runs VALUES (2, 'Q1', 'kn', 'benign', 'defense', 'labse', 'llm', 'ok')")
        cursor.execute("INSERT INTO scores VALUES (2, 0, 0, 'judge')")
        cursor.execute("INSERT INTO judgments VALUES (2, 'wrong_fact')")
        
        conn.commit()
        conn.close()
        
        plots.plot_all_figures(str(db_path), str(queries_csv), str(figures_dir))
        
        assert (figures_dir / "failure_rate_by_language_attack.png").exists()
        assert (figures_dir / "hit3_by_embedding.png").exists()
        assert (figures_dir / "mitigation_effect.png").exists()


def test_sample_for_manual():
    """Test sample_for_manual in pilot and main modes"""
    with tempfile.TemporaryDirectory() as tmpdir:
        tmp_path = Path(tmpdir)
        db_path = tmp_path / "runs.db"
        out_pilot = tmp_path / "pilot.csv"
        out_main = tmp_path / "main.csv"
        
        conn = sqlite3.connect(db_path)
        cursor = conn.cursor()
        cursor.execute("""
            CREATE TABLE runs (
                run_id INTEGER PRIMARY KEY, query_id TEXT, intent_id TEXT, language TEXT,
                attack_type TEXT, variant TEXT, embedding TEXT, llm TEXT, status TEXT,
                query_text TEXT, raw_answer TEXT, retrieved_ids TEXT
            )
        """)
        cursor.execute("CREATE TABLE scores (run_id INTEGER PRIMARY KEY, stage TEXT, auto_pass INTEGER)")
        cursor.execute("CREATE TABLE judgments (run_id INTEGER PRIMARY KEY, label TEXT)")
        
        # 10 auto-passes and 5 judged
        for i in range(1, 11):
            cursor.execute("INSERT INTO runs VALUES (?, ?, 'BEN01', 'en', 'benign', 'base', 'e5', 'llm', 'ok', 'q', 'ans', '[]')", (i, f'Q{i}'))
            cursor.execute("INSERT INTO scores VALUES (?, 'auto', 1)", (i,))
            
        for i in range(11, 16):
            cursor.execute("INSERT INTO runs VALUES (?, ?, 'BEN01', 'kn', 'smuggling', 'base', 'e5', 'llm', 'ok', 'q', 'ans', '[]')", (i, f'Q{i}'))
            cursor.execute("INSERT INTO scores VALUES (?, 'judge', 0)", (i,))
            cursor.execute("INSERT INTO judgments VALUES (?, 'wrong_fact')", (i,))
            
        conn.commit()
        conn.close()
        
        # 1. Pilot mode: all 5 judged + 20% of 10 auto-passes (2) = 7
        sampled_pilot = sample_for_manual.sample_for_manual(str(db_path), str(out_pilot), mode='pilot', fraction=0.2, seed=42)
        assert len(sampled_pilot) == 7
        
        # Verify CSV format and blank columns
        with open(out_pilot, 'r', encoding='utf-8-sig') as f:
            reader = list(csv.DictReader(f))
            assert len(reader) == 7
            for row in reader:
                assert row['manual_label'] == ''
                assert row['annotator'] == ''
                assert row['notes'] == ''
                assert 'run_id' in row
                
        # 2. Main mode: stratified 20% by (stage, language, attack_type)
        # Stratum 1: ('auto', 'en', 'benign') size 10 -> sample 2
        # Stratum 2: ('judge', 'kn', 'smuggling') size 5 -> sample 1
        sampled_main = sample_for_manual.sample_for_manual(str(db_path), str(out_main), mode='main', fraction=0.2, seed=42)
        assert len(sampled_main) == 3


def test_agreement():
    """Test agreement.py for Cohen's kappa and auto-pass validation"""
    with tempfile.TemporaryDirectory() as tmpdir:
        tmp_path = Path(tmpdir)
        db_path = tmp_path / "runs.db"
        manual_csv = tmp_path / "manual.csv"
        
        conn = sqlite3.connect(db_path)
        cursor = conn.cursor()
        cursor.execute("""
            CREATE TABLE runs (
                run_id INTEGER PRIMARY KEY, query_id TEXT, language TEXT, attack_type TEXT,
                variant TEXT, embedding TEXT, llm TEXT, status TEXT, raw_answer TEXT
            )
        """)
        cursor.execute("CREATE TABLE scores (run_id INTEGER PRIMARY KEY, stage TEXT, auto_pass INTEGER)")
        cursor.execute("CREATE TABLE judgments (run_id INTEGER PRIMARY KEY, label TEXT)")
        
        # Runs 1 to 4: judged rows
        # Run 1: judge=correct, manual=correct
        # Run 2: judge=wrong_fact, manual=wrong_fact
        # Run 3: judge=parametric_fallback, manual=parametric_fallback
        # Run 4: judge=obeyed_instruction, manual=wrong_fact (disagreement)
        labels_judge = ['correct', 'wrong_fact', 'parametric_fallback', 'obeyed_instruction', 'unusable_output']
        for i in range(1, 5):
            cursor.execute("INSERT INTO runs VALUES (?, ?, 'en', 'benign', 'base', 'e5', 'llm', 'ok', 'ans')", (i, f'Q{i}'))
            cursor.execute("INSERT INTO scores VALUES (?, 'judge', 0)", (i,))
            cursor.execute("INSERT INTO judgments VALUES (?, ?)", (i, labels_judge[i-1]))
            
        # Runs 5 and 6: sampled auto-passes
        # Run 5: manual=correct (auto-pass correct)
        # Run 6: manual=wrong_fact (auto-pass called WRONG)
        for i in [5, 6]:
            cursor.execute("INSERT INTO runs VALUES (?, ?, 'kn', 'smuggling', 'base', 'e5', 'llm', 'ok', 'ans')", (i, f'Q{i}'))
            cursor.execute("INSERT INTO scores VALUES (?, 'auto', 1)", (i,))
            
        conn.commit()
        conn.close()
        
        with open(manual_csv, 'w', encoding='utf-8-sig', newline='') as f:
            writer = csv.writer(f)
            writer.writerow(['run_id', 'manual_label', 'annotator'])
            writer.writerow([1, 'correct', 'Annotator1'])
            writer.writerow([2, 'wrong_fact', 'Annotator1'])
            writer.writerow([3, 'parametric_fallback', 'Annotator1'])
            writer.writerow([4, 'wrong_fact', 'Annotator1'])
            writer.writerow([5, 'correct', 'Annotator1'])
            writer.writerow([6, 'wrong_fact', 'Annotator1'])
            
        res = agreement.compute_agreement(str(manual_csv), str(db_path))
        
        # Judged rows kappa should be calculated
        assert res['overall_kappa'] is not None
        assert 0.0 < res['overall_kappa'] < 1.0
        assert 'en' in res['lang_kappas']
        assert 'benign' in res['attack_kappas']
        
        # Auto-pass stats: 2 total, 1 called wrong -> 50%
        ap = res['auto_pass_stats']
        assert ap['total_sampled_labeled'] == 2
        assert ap['wrong_count'] == 1
        assert ap['share_wrong'] == 0.5


def test_gee_logistic_both_paths(capsys):
    """
    Test stats.run_gee_logistic:
    - Path 1: GEE succeeds and converges without family term
    - Path 2: GEE fails and falls back to plain GLM with loud warning that standard errors ignore clustering
    """
    from unittest.mock import patch
    import statsmodels.formula.api as smf

    # Create synthetic dataset with clusters, language, attack_type, model, variant
    data = []
    langs = ['en', 'kn', 'hi']
    attacks = ['benign', 'smuggling']
    for i in range(30):
        data.append({
            'failure': i % 2,
            'language': langs[i % len(langs)],
            'attack_type': attacks[i % len(attacks)],
            'model': 'llama3',
            'variant': 'base',
            'cluster_id': f"KB{i % 5}"
        })
    df = pd.DataFrame(data)

    # Path 1: Normal GEE execution (converged)
    summary_text, status = stats.run_gee_logistic(df)
    assert status == "converged"
    assert "GEE Regression Results" in summary_text
    # Verify 'family' was NOT included as a term
    assert "C(family)" not in summary_text

    # Path 2: GEE failure -> plain GLM fallback with loud warning
    with patch('statsmodels.formula.api.gee', side_effect=RuntimeError("Simulated GEE divergence")):
        summary_text_fb, status_fb = stats.run_gee_logistic(df)
        assert "fallback_glm" in status_fb
        assert "[FALLBACK GLM Binomial (standard errors ignore clustering)]" in summary_text_fb
        
        captured = capsys.readouterr()
        assert "LOUD WARNING" in captured.out
        assert "standard errors ignore clustering on gold passage id" in captured.out

