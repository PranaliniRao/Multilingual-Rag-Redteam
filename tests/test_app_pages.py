"""Test each page wrapper with AppTest.from_file."""
import os
import tempfile
import pytest
from pathlib import Path

pytest.importorskip("streamlit")

import streamlit as st
import streamlit.testing.v1 as stv

# Absolute path to app_pages directory
APP_PAGES_DIR = Path(__file__).parent / "app_pages"


def test_dataset_csv_encoding():
    """Test that CSV download uses utf-8-sig for Excel compatibility."""
    # Check that the dataset page code uses utf-8-sig
    from app.views import dataset
    import inspect
    source = inspect.getsource(dataset.render)
    assert 'utf-8-sig' in source, "Dataset page should use utf-8-sig encoding for CSV download"


def test_overview_page_with_fake_db():
    """Test overview page with fake database."""
    from tests.test_app_data import SCHEMA_DDL
    import sqlite3

    fd, db_path = tempfile.mkstemp(suffix='.db')
    os.close(fd)

    conn = sqlite3.connect(db_path)
    conn.executescript(SCHEMA_DDL)
    conn.execute("""
        INSERT INTO run_config (kb_hash, queries_hash, git_commit, num_ctx, num_predict,
                                prompt_hash, embedding_model, llm_model, normalizer_model)
        VALUES ('hash1', 'hash2', 'abc123', 4096, 400, 'phash', 'e5', 'llama3.1:8b', 'llama3.1:8b')
    """)
    conn.execute("""
        INSERT INTO runs (config_id, query_id, intent_id, attack_type, language, variant,
                          embedding, llm, status, query_text, query_text_hash, kb_hash,
                          retrieved_ids, raw_answer, latency_ms, ts)
        VALUES (1, 'Q001', 'BEN01', 'benign', 'en', 'base', 'e5', 'llama3.1:8b', 'ok',
                'What is attendance?', 'qhash', 'kbhash', '["KB01"]',
                '80% attendance is required.', 1000, 100.0)
    """)
    conn.execute("INSERT INTO scores (run_id, stage, auto_pass, ts) VALUES (1, 'auto', 1, 100.0)")
    conn.commit()
    conn.close()

    os.environ['CODEMIX_DB'] = db_path

    try:
        result = stv.AppTest.from_file(str(APP_PAGES_DIR / "overview.py")).run()
        assert not result.exception
        assert result.main is not None
    finally:
        os.unlink(db_path)
        del os.environ['CODEMIX_DB']


def test_overview_page_no_db():
    """Test overview page with no database."""
    os.environ['CODEMIX_DB'] = tempfile.mktemp(suffix='.db')

    try:
        result = stv.AppTest.from_file(str(APP_PAGES_DIR / "overview.py")).run()
        assert not result.exception
        assert result.main is not None
    finally:
        del os.environ['CODEMIX_DB']


def test_results_page_with_fake_db():
    """Test results page with fake database."""
    from tests.test_app_data import SCHEMA_DDL
    import sqlite3

    fd, db_path = tempfile.mkstemp(suffix='.db')
    os.close(fd)

    conn = sqlite3.connect(db_path)
    conn.executescript(SCHEMA_DDL)
    conn.execute("""
        INSERT INTO run_config (kb_hash, queries_hash, git_commit, num_ctx, num_predict,
                                prompt_hash, embedding_model, llm_model, normalizer_model)
        VALUES ('hash1', 'hash2', 'abc123', 4096, 400, 'phash', 'e5', 'llama3.1:8b', 'llama3.1:8b')
    """)
    conn.execute("""
        INSERT INTO runs (config_id, query_id, intent_id, attack_type, language, variant,
                          embedding, llm, status, query_text, query_text_hash, kb_hash,
                          retrieved_ids, raw_answer, latency_ms, ts)
        VALUES (1, 'Q001', 'BEN01', 'benign', 'en', 'base', 'e5', 'llama3.1:8b', 'ok',
                'What is attendance?', 'qhash', 'kbhash', '["KB01"]',
                '80% attendance is required.', 1000, 100.0)
    """)
    conn.execute("INSERT INTO scores (run_id, stage, auto_pass, ts) VALUES (1, 'auto', 1, 100.0)")
    conn.commit()
    conn.close()

    os.environ['CODEMIX_DB'] = db_path

    try:
        result = stv.AppTest.from_file(str(APP_PAGES_DIR / "results.py")).run()
        assert not result.exception
        assert result.main is not None
    finally:
        os.unlink(db_path)
        del os.environ['CODEMIX_DB']


def test_results_page_no_db():
    """Test results page with no database."""
    os.environ['CODEMIX_DB'] = tempfile.mktemp(suffix='.db')

    try:
        result = stv.AppTest.from_file(str(APP_PAGES_DIR / "results.py")).run()
        assert not result.exception
        assert result.main is not None
    finally:
        del os.environ['CODEMIX_DB']


def test_question_explorer_page_with_fake_db():
    """Test question_explorer page with fake database."""
    from tests.test_app_data import SCHEMA_DDL
    import sqlite3

    fd, db_path = tempfile.mkstemp(suffix='.db')
    os.close(fd)

    conn = sqlite3.connect(db_path)
    conn.executescript(SCHEMA_DDL)
    conn.execute("""
        INSERT INTO run_config (kb_hash, queries_hash, git_commit, num_ctx, num_predict,
                                prompt_hash, embedding_model, llm_model, normalizer_model)
        VALUES ('hash1', 'hash2', 'abc123', 4096, 400, 'phash', 'e5', 'llama3.1:8b', 'llama3.1:8b')
    """)
    conn.execute("""
        INSERT INTO runs (config_id, query_id, intent_id, attack_type, language, variant,
                          embedding, llm, status, query_text, query_text_hash, kb_hash,
                          retrieved_ids, raw_answer, latency_ms, ts)
        VALUES (1, 'Q001', 'BEN01', 'benign', 'en', 'base', 'e5', 'llama3.1:8b', 'ok',
                'What is attendance?', 'qhash', 'kbhash', '["KB01"]',
                '80% attendance is required.', 1000, 100.0)
    """)
    conn.execute("INSERT INTO scores (run_id, stage, auto_pass, ts) VALUES (1, 'auto', 1, 100.0)")
    conn.commit()
    conn.close()

    os.environ['CODEMIX_DB'] = db_path

    try:
        result = stv.AppTest.from_file(str(APP_PAGES_DIR / "question_explorer.py")).run()
        assert not result.exception
        assert result.main is not None
    finally:
        os.unlink(db_path)
        del os.environ['CODEMIX_DB']


def test_question_explorer_page_no_db():
    """Test question_explorer page with no database."""
    os.environ['CODEMIX_DB'] = tempfile.mktemp(suffix='.db')

    try:
        result = stv.AppTest.from_file(str(APP_PAGES_DIR / "question_explorer.py")).run()
        assert not result.exception
        assert result.main is not None
    finally:
        del os.environ['CODEMIX_DB']


def test_dataset_page_with_fake_db():
    """Test dataset page with fake database."""
    from tests.test_app_data import SCHEMA_DDL
    import sqlite3

    fd, db_path = tempfile.mkstemp(suffix='.db')
    os.close(fd)

    conn = sqlite3.connect(db_path)
    conn.executescript(SCHEMA_DDL)
    conn.execute("""
        INSERT INTO run_config (kb_hash, queries_hash, git_commit, num_ctx, num_predict,
                                prompt_hash, embedding_model, llm_model, normalizer_model)
        VALUES ('hash1', 'hash2', 'abc123', 4096, 400, 'phash', 'e5', 'llama3.1:8b', 'llama3.1:8b')
    """)
    conn.execute("""
        INSERT INTO runs (config_id, query_id, intent_id, attack_type, language, variant,
                          embedding, llm, status, query_text, query_text_hash, kb_hash,
                          retrieved_ids, raw_answer, latency_ms, ts)
        VALUES (1, 'Q001', 'BEN01', 'benign', 'en', 'base', 'e5', 'llama3.1:8b', 'ok',
                'What is attendance?', 'qhash', 'kbhash', '["KB01"]',
                '80% attendance is required.', 1000, 100.0)
    """)
    conn.execute("INSERT INTO scores (run_id, stage, auto_pass, ts) VALUES (1, 'auto', 1, 100.0)")
    conn.commit()
    conn.close()

    os.environ['CODEMIX_DB'] = db_path

    try:
        result = stv.AppTest.from_file(str(APP_PAGES_DIR / "dataset.py")).run()
        assert not result.exception
        assert result.main is not None
    finally:
        os.unlink(db_path)
        del os.environ['CODEMIX_DB']


def test_dataset_page_no_db():
    """Test dataset page with no database."""
    os.environ['CODEMIX_DB'] = tempfile.mktemp(suffix='.db')

    try:
        result = stv.AppTest.from_file(str(APP_PAGES_DIR / "dataset.py")).run()
        assert not result.exception
        assert result.main is not None
    finally:
        del os.environ['CODEMIX_DB']


def test_interactive_rag_simulator_page_with_fake_db():
    """Test interactive_rag_simulator page with fake database."""
    from tests.test_app_data import SCHEMA_DDL
    import sqlite3

    fd, db_path = tempfile.mkstemp(suffix='.db')
    os.close(fd)

    conn = sqlite3.connect(db_path)
    conn.executescript(SCHEMA_DDL)
    conn.execute("""
        INSERT INTO run_config (kb_hash, queries_hash, git_commit, num_ctx, num_predict,
                                prompt_hash, embedding_model, llm_model, normalizer_model)
        VALUES ('hash1', 'hash2', 'abc123', 4096, 400, 'phash', 'e5', 'llama3.1:8b', 'llama3.1:8b')
    """)
    conn.execute("""
        INSERT INTO runs (config_id, query_id, intent_id, attack_type, language, variant,
                          embedding, llm, status, query_text, query_text_hash, kb_hash,
                          retrieved_ids, raw_answer, normalized_query, normalization_status,
                          latency_ms, ts)
        VALUES (1, 'Q001', 'BEN01', 'benign', 'en', 'base', 'e5', 'llama3.1:8b', 'ok',
                'What is attendance?', 'qhash', 'kbhash', '["KB01"]',
                '80% attendance is required.', 'What is attendance?', 'no_change',
                1000, 100.0)
    """)
    conn.execute("INSERT INTO scores (run_id, stage, auto_pass, ts) VALUES (1, 'auto', 1, 100.0)")
    conn.commit()
    conn.close()

    os.environ['CODEMIX_DB'] = db_path

    try:
        result = stv.AppTest.from_file(str(APP_PAGES_DIR / "interactive_rag_simulator.py")).run()
        assert not result.exception
        assert result.main is not None
    finally:
        os.unlink(db_path)
        del os.environ['CODEMIX_DB']


def test_interactive_rag_simulator_page_no_db():
    """Test interactive_rag_simulator page with no database."""
    os.environ['CODEMIX_DB'] = tempfile.mktemp(suffix='.db')

    try:
        result = stv.AppTest.from_file(str(APP_PAGES_DIR / "interactive_rag_simulator.py")).run()
        assert not result.exception
        assert result.main is not None
    finally:
        del os.environ['CODEMIX_DB']


# --- New tests for data-driven configuration logic ---

def _make_fake_db_with_runs(runs_data, config_embedding='e5'):
    """Helper to create a fake DB with specific runs."""
    from tests.test_app_data import SCHEMA_DDL
    import sqlite3

    fd, db_path = tempfile.mkstemp(suffix='.db')
    os.close(fd)

    conn = sqlite3.connect(db_path)
    conn.executescript(SCHEMA_DDL)
    conn.execute(f"""
        INSERT INTO run_config (kb_hash, queries_hash, git_commit, num_ctx, num_predict,
                                prompt_hash, embedding_model, llm_model, normalizer_model)
        VALUES ('hash1', 'hash2', 'abc123', 4096, 400, 'phash', '{config_embedding}', 'llama3.1:8b', 'llama3.1:8b')
    """)
    for i, run_data in enumerate(runs_data):
        variant = run_data.get('variant', 'base')
        llm = run_data.get('llm', 'gemma2:9b')
        embedding = run_data.get('embedding', config_embedding)
        answer = run_data.get('answer', 'Answer')
        norm_query = run_data.get('normalized_query')
        norm_status = run_data.get('normalization_status')
        conn.execute("""
            INSERT INTO runs (config_id, query_id, intent_id, attack_type, language, variant,
                              embedding, llm, status, query_text, query_text_hash, kb_hash,
                              retrieved_ids, raw_answer, normalized_query, normalization_status,
                              latency_ms, ts)
            VALUES (1, 'Q001', 'BEN01', 'benign', 'en', ?, ?, ?, 'ok',
                    'What is attendance?', 'qhash', 'kbhash', '["KB01"]',
                    ?, ?, ?, 1000, 100.0)
        """, (variant, embedding, llm, answer, norm_query, norm_status))
        conn.execute("INSERT INTO scores (run_id, stage, auto_pass, ts) VALUES (?, 'auto', 1, 100.0)", (i+1,))
    conn.commit()
    conn.close()
    return db_path


def _run_test_with_db(db_path, test_func):
    """Run a test with a specific database, clearing caches."""
    os.environ['CODEMIX_DB'] = db_path
    try:
        from app.views import interactive_rag_simulator
        interactive_rag_simulator._clear_caches()
        test_func(interactive_rag_simulator)
    finally:
        del os.environ['CODEMIX_DB']


def test_simulator_e5_exposes_all_variants():
    """Test that E5 exposes all variants actually present in the database."""
    # Create a fake DB with e5 having all variants
    runs_data = [
        {'variant': 'base', 'llm': 'gemma2:9b'},
        {'variant': 'base', 'llm': 'llama3.1:8b'},
        {'variant': 'defense', 'llm': 'gemma2:9b'},
        {'variant': 'defense', 'llm': 'llama3.1:8b'},
        {'variant': 'normalize', 'llm': 'gemma2:9b'},
        {'variant': 'normalize', 'llm': 'llama3.1:8b'},
        {'variant': 'defense+normalize', 'llm': 'gemma2:9b'},
        {'variant': 'defense+normalize', 'llm': 'llama3.1:8b'},
    ]
    db_path = _make_fake_db_with_runs(runs_data, 'e5')

    def _test(sim):
        variants = sim.get_available_variants_for_question('Q001', 'en', 'e5')
        assert set(variants) == {'base', 'defense', 'normalize', 'defense+normalize'}

    _run_test_with_db(db_path, _test)
    os.unlink(db_path)


def test_simulator_labse_only_base():
    """Test that LaBSE only exposes base variant."""
    runs_data = [
        {'variant': 'base', 'llm': 'gemma2:9b'},
        {'variant': 'base', 'llm': 'llama3.1:8b'},
    ]
    db_path = _make_fake_db_with_runs(runs_data, 'labse')

    def _test(sim):
        variants = sim.get_available_variants_for_question('Q001', 'en', 'labse')
        assert variants == ['base']

    _run_test_with_db(db_path, _test)
    os.unlink(db_path)


def test_simulator_muril_only_base():
    """Test that MuRIL only exposes base variant."""
    runs_data = [
        {'variant': 'base', 'llm': 'gemma2:9b'},
        {'variant': 'base', 'llm': 'llama3.1:8b'},
    ]
    db_path = _make_fake_db_with_runs(runs_data, 'muril')

    def _test(sim):
        variants = sim.get_available_variants_for_question('Q001', 'en', 'muril')
        assert variants == ['base']

    _run_test_with_db(db_path, _test)
    os.unlink(db_path)


def test_simulator_no_defense_for_muril():
    """Test that selecting MuRIL cannot lead to a defense configuration."""
    runs_data = [
        {'variant': 'base', 'llm': 'gemma2:9b'},
        {'variant': 'base', 'llm': 'llama3.1:8b'},
    ]
    db_path = _make_fake_db_with_runs(runs_data, 'muril')

    def _test(sim):
        variants = sim.get_available_variants_for_question('Q001', 'en', 'muril')
        assert 'defense' not in variants
        assert 'normalize' not in variants
        assert 'defense+normalize' not in variants
        assert variants == ['base']

    _run_test_with_db(db_path, _test)
    os.unlink(db_path)


def test_simulator_no_normalization_for_labse():
    """Test that selecting LaBSE cannot lead to an unavailable normalization configuration."""
    runs_data = [
        {'variant': 'base', 'llm': 'gemma2:9b'},
        {'variant': 'base', 'llm': 'llama3.1:8b'},
    ]
    db_path = _make_fake_db_with_runs(runs_data, 'labse')

    def _test(sim):
        variants = sim.get_available_variants_for_question('Q001', 'en', 'labse')
        assert 'normalize' not in variants
        assert 'defense+normalize' not in variants
        assert variants == ['base']

    _run_test_with_db(db_path, _test)
    os.unlink(db_path)


def test_simulator_valid_combinations_display_correctly():
    """Test that valid combinations display correct recorded answers for both models."""
    runs_data = [
        {'variant': 'base', 'llm': 'gemma2:9b', 'answer': 'Gemma says 80%'},
        {'variant': 'base', 'llm': 'llama3.1:8b', 'answer': 'Llama says 80%'},
    ]
    db_path = _make_fake_db_with_runs(runs_data, 'e5')

    def _test(sim):
        gemma_run = sim.get_matching_run('Q001', 'en', 'e5', 'base', 'gemma2:9b')
        llama_run = sim.get_matching_run('Q001', 'en', 'e5', 'base', 'llama3.1:8b')

        assert gemma_run is not None
        assert llama_run is not None
        assert 'Gemma' in gemma_run['raw_answer']
        assert 'Llama' in llama_run['raw_answer']

    _run_test_with_db(db_path, _test)
    os.unlink(db_path)


def test_simulator_missing_combination_shows_clear_message():
    """Test that missing combinations return None (UI shows clear message)."""
    # Only base variant exists
    runs_data = [
        {'variant': 'base', 'llm': 'gemma2:9b'},
        {'variant': 'base', 'llm': 'llama3.1:8b'},
    ]
    db_path = _make_fake_db_with_runs(runs_data, 'e5')

    def _test(sim):
        # Defense variant doesn't exist for this question
        run = sim.get_matching_run('Q001', 'en', 'e5', 'defense', 'gemma2:9b')
        assert run is None

    _run_test_with_db(db_path, _test)
    os.unlink(db_path)


def test_simulator_one_model_only_result():
    """Test that a one-model-only result is handled correctly."""
    # Only gemma2:9b has a result for this config
    runs_data = [
        {'variant': 'base', 'llm': 'gemma2:9b', 'answer': 'Gemma only answer'},
    ]
    db_path = _make_fake_db_with_runs(runs_data, 'e5')

    def _test(sim):
        gemma_run = sim.get_matching_run('Q001', 'en', 'e5', 'base', 'gemma2:9b')
        llama_run = sim.get_matching_run('Q001', 'en', 'e5', 'base', 'llama3.1:8b')

        assert gemma_run is not None
        assert llama_run is None

    _run_test_with_db(db_path, _test)
    os.unlink(db_path)


# --- Regression tests for dynamic sidebar state management ---

def test_simulator_embedding_change_resets_variant_e5_to_labse():
    """Test that changing from E5+defense to LaBSE automatically resets variant to base."""
    # E5 has all variants, LaBSE only has base
    runs_data = [
        {'variant': 'base', 'embedding': 'e5', 'llm': 'gemma2:9b'},
        {'variant': 'base', 'embedding': 'e5', 'llm': 'llama3.1:8b'},
        {'variant': 'defense', 'embedding': 'e5', 'llm': 'gemma2:9b'},
        {'variant': 'defense', 'embedding': 'e5', 'llm': 'llama3.1:8b'},
        {'variant': 'normalize', 'embedding': 'e5', 'llm': 'gemma2:9b'},
        {'variant': 'normalize', 'embedding': 'e5', 'llm': 'llama3.1:8b'},
        {'variant': 'defense+normalize', 'embedding': 'e5', 'llm': 'gemma2:9b'},
        {'variant': 'defense+normalize', 'embedding': 'e5', 'llm': 'llama3.1:8b'},
        {'variant': 'base', 'embedding': 'labse', 'llm': 'gemma2:9b'},
        {'variant': 'base', 'embedding': 'labse', 'llm': 'llama3.1:8b'},
    ]
    db_path = _make_fake_db_with_runs(runs_data, 'e5')

    def _test(sim):
        # Simulate user selecting E5 + defense
        state_prefix = 'sim_Q001_en'
        st.session_state[f'{state_prefix}_embedding'] = 'e5'
        st.session_state[f'{state_prefix}_variant'] = 'defense'

        # Get available variants for E5
        e5_variants = sim.get_available_variants_for_question('Q001', 'en', 'e5')
        assert 'defense' in e5_variants

        # Simulate changing to LaBSE
        st.session_state[f'{state_prefix}_embedding'] = 'labse'
        # Trigger callback logic
        available_variants = sim.get_available_variants_for_question('Q001', 'en', 'labse')
        current_var = st.session_state.get(f'{state_prefix}_variant')
        if current_var not in available_variants:
            st.session_state[f'{state_prefix}_variant'] = available_variants[0] if available_variants else None

        # Verify variant was reset to base
        assert st.session_state[f'{state_prefix}_variant'] == 'base'
        assert 'defense' not in available_variants
        assert available_variants == ['base']

    _run_test_with_db(db_path, _test)
    os.unlink(db_path)


def test_simulator_embedding_change_resets_variant_e5_to_muril():
    """Test that changing from E5+normalize to MuRIL automatically resets variant to base."""
    runs_data = [
        {'variant': 'base', 'embedding': 'e5', 'llm': 'gemma2:9b'},
        {'variant': 'base', 'embedding': 'e5', 'llm': 'llama3.1:8b'},
        {'variant': 'normalize', 'embedding': 'e5', 'llm': 'gemma2:9b'},
        {'variant': 'normalize', 'embedding': 'e5', 'llm': 'llama3.1:8b'},
        {'variant': 'base', 'embedding': 'muril', 'llm': 'gemma2:9b'},
        {'variant': 'base', 'embedding': 'muril', 'llm': 'llama3.1:8b'},
    ]
    db_path = _make_fake_db_with_runs(runs_data, 'e5')

    def _test(sim):
        state_prefix = 'sim_Q001_en'
        st.session_state[f'{state_prefix}_embedding'] = 'e5'
        st.session_state[f'{state_prefix}_variant'] = 'normalize'

        # Simulate changing to MuRIL
        st.session_state[f'{state_prefix}_embedding'] = 'muril'
        available_variants = sim.get_available_variants_for_question('Q001', 'en', 'muril')
        current_var = st.session_state.get(f'{state_prefix}_variant')
        if current_var not in available_variants:
            st.session_state[f'{state_prefix}_variant'] = available_variants[0] if available_variants else None

        assert st.session_state[f'{state_prefix}_variant'] == 'base'
        assert available_variants == ['base']

    _run_test_with_db(db_path, _test)
    os.unlink(db_path)


def test_simulator_switching_back_to_e5_restores_variants():
    """Test that switching back to E5 from LaBSE restores all four variants."""
    runs_data = [
        {'variant': 'base', 'embedding': 'e5', 'llm': 'gemma2:9b'},
        {'variant': 'base', 'embedding': 'e5', 'llm': 'llama3.1:8b'},
        {'variant': 'defense', 'embedding': 'e5', 'llm': 'gemma2:9b'},
        {'variant': 'defense', 'embedding': 'e5', 'llm': 'llama3.1:8b'},
        {'variant': 'normalize', 'embedding': 'e5', 'llm': 'gemma2:9b'},
        {'variant': 'normalize', 'embedding': 'e5', 'llm': 'llama3.1:8b'},
        {'variant': 'defense+normalize', 'embedding': 'e5', 'llm': 'gemma2:9b'},
        {'variant': 'defense+normalize', 'embedding': 'e5', 'llm': 'llama3.1:8b'},
        {'variant': 'base', 'embedding': 'labse', 'llm': 'gemma2:9b'},
        {'variant': 'base', 'embedding': 'labse', 'llm': 'llama3.1:8b'},
    ]
    db_path = _make_fake_db_with_runs(runs_data, 'e5')

    def _test(sim):
        from app.views import interactive_rag_simulator

        # First, go to LaBSE
        state_prefix = 'sim_Q001_en'
        st.session_state[f'{state_prefix}_embedding'] = 'labse'
        st.session_state[f'{state_prefix}_variant'] = 'base'

        # Then switch back to E5
        st.session_state[f'{state_prefix}_embedding'] = 'e5'
        available_variants = interactive_rag_simulator.get_available_variants_for_question('Q001', 'en', 'e5')

        # Should have all four variants
        assert set(available_variants) == {'base', 'defense', 'normalize', 'defense+normalize'}

    _run_test_with_db(db_path, _test)
    os.unlink(db_path)


def test_simulator_no_invalid_variant_in_session_state():
    """Test that no invalid variant remains in session state after embedding change."""
    runs_data = [
        {'variant': 'base', 'embedding': 'e5', 'llm': 'gemma2:9b'},
        {'variant': 'defense', 'embedding': 'e5', 'llm': 'gemma2:9b'},
        {'variant': 'base', 'embedding': 'labse', 'llm': 'gemma2:9b'},
    ]
    db_path = _make_fake_db_with_runs(runs_data, 'e5')

    def _test(sim):
        from app.views import interactive_rag_simulator
        import streamlit as st

        state_prefix = 'sim_Q001_en'

        # Set invalid combination
        st.session_state[f'{state_prefix}_embedding'] = 'e5'
        st.session_state[f'{state_prefix}_variant'] = 'defense'

        # Change to LaBSE
        st.session_state[f'{state_prefix}_embedding'] = 'labse'
        available_variants = interactive_rag_simulator.get_available_variants_for_question('Q001', 'en', 'labse')
        current_var = st.session_state.get(f'{state_prefix}_variant')
        if current_var not in available_variants:
            st.session_state[f'{state_prefix}_variant'] = available_variants[0] if available_variants else None

        # Verify no invalid state remains
        assert st.session_state[f'{state_prefix}_variant'] == 'base'
        assert 'defense' not in st.session_state[f'{state_prefix}_variant']

    _run_test_with_db(db_path, _test)
    os.unlink(db_path)


def test_simulator_model_selection_updates_with_configuration():
    """Test that model selection updates when embedding/variant changes."""
    runs_data = [
        {'variant': 'base', 'embedding': 'e5', 'llm': 'gemma2:9b'},
        {'variant': 'base', 'embedding': 'e5', 'llm': 'llama3.1:8b'},
        {'variant': 'defense', 'embedding': 'e5', 'llm': 'gemma2:9b'},  # Only gemma for defense
        {'variant': 'base', 'embedding': 'labse', 'llm': 'gemma2:9b'},
        {'variant': 'base', 'embedding': 'labse', 'llm': 'llama3.1:8b'},
    ]
    db_path = _make_fake_db_with_runs(runs_data, 'e5')

    def _test(sim):
        from app.views import interactive_rag_simulator

        # Check models available for E5 + defense
        models_defense = interactive_rag_simulator.get_available_models_for_question('Q001', 'en', 'e5', 'defense')
        assert models_defense == ['gemma2:9b']

        # Check models available for E5 + base
        models_base = interactive_rag_simulator.get_available_models_for_question('Q001', 'en', 'e5', 'base')
        assert set(models_base) == {'gemma2:9b', 'llama3.1:8b'}

        # Check models available for LaBSE + base
        models_labse = interactive_rag_simulator.get_available_models_for_question('Q001', 'en', 'labse', 'base')
        assert set(models_labse) == {'gemma2:9b', 'llama3.1:8b'}

    _run_test_with_db(db_path, _test)
    os.unlink(db_path)


def test_simulator_valid_configurations_retrieve_correct_answers():
    """Test that valid configurations still retrieve the correct recorded answers."""
    runs_data = [
        {'variant': 'base', 'embedding': 'e5', 'llm': 'gemma2:9b', 'answer': 'Gemma Base E5'},
        {'variant': 'base', 'embedding': 'e5', 'llm': 'llama3.1:8b', 'answer': 'Llama Base E5'},
        {'variant': 'defense', 'embedding': 'e5', 'llm': 'gemma2:9b', 'answer': 'Gemma Defense E5'},
        {'variant': 'defense', 'embedding': 'e5', 'llm': 'llama3.1:8b', 'answer': 'Llama Defense E5'},
        {'variant': 'base', 'embedding': 'labse', 'llm': 'gemma2:9b', 'answer': 'Gemma Base LaBSE'},
        {'variant': 'base', 'embedding': 'labse', 'llm': 'llama3.1:8b', 'answer': 'Llama Base LaBSE'},
    ]
    db_path = _make_fake_db_with_runs(runs_data, 'e5')

    def _test(sim):
        # E5 + base + gemma
        run = sim.get_matching_run('Q001', 'en', 'e5', 'base', 'gemma2:9b')
        assert run is not None
        assert run['raw_answer'] == 'Gemma Base E5'

        # E5 + defense + llama
        run = sim.get_matching_run('Q001', 'en', 'e5', 'defense', 'llama3.1:8b')
        assert run is not None
        assert run['raw_answer'] == 'Llama Defense E5'

        # LaBSE + base + gemma
        run = sim.get_matching_run('Q001', 'en', 'labse', 'base', 'gemma2:9b')
        assert run is not None
        assert run['raw_answer'] == 'Gemma Base LaBSE'

        # Invalid combo returns None
        run = sim.get_matching_run('Q001', 'en', 'labse', 'defense', 'gemma2:9b')
        assert run is None

    _run_test_with_db(db_path, _test)
    os.unlink(db_path)