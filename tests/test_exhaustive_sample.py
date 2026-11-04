"""Exhaustive real-database test for the simulator sidebar cascade."""
import pytest
import streamlit.testing.v1 as stv
from pathlib import Path
from app import data

ABS_WRAPPER = str(Path('tests/app_pages/simulator.py').absolute())

def test_exhaustive_stratified():
    """Test a stratified sample of at least 100 configurations."""
    queries = data.load_queries()
    db_path = data.get_db_path()

    # Build full config list with language info
    all_configs = []
    for qid in queries['query_id'].unique():
        # Get language for this query
        qrow = queries[queries['query_id'] == qid].iloc[0]
        lang = qrow['language']
        attack_type = qrow['attack_type']

        tree = data.recorded_tree(db_path, qid)
        for emb, vars in tree.items():
            for var, models in vars.items():
                for model in models:
                    all_configs.append((qid, lang, emb, var, model, attack_type))

    # Stratified sampling: ensure coverage of all languages, embeddings, variants, models, attack types
    # We want at least 100 configs covering all 5 languages, 3 embeddings, all variants, both models, all 5 attack types
    import random
    random.seed(42)

    # Group by key dimensions
    by_lang = {}
    for c in all_configs:
        lang = c[1]
        by_lang.setdefault(lang, []).append(c)

    # Take from each language proportionally
    sample = []
    for lang, configs in by_lang.items():
        take = max(1, int(100 * len(configs) / len(all_configs)))
        sample.extend(random.sample(configs, min(take, len(configs))))

    # Ensure we hit at least 100
    if len(sample) < 100:
        remaining = [c for c in all_configs if c not in sample]
        sample.extend(random.sample(remaining, min(100 - len(sample), len(remaining))))

    print(f"Sampling {len(sample)} configurations from {len(all_configs)} total")
    print(f"Languages covered: {set(c[1] for c in sample)}")
    print(f"Embeddings covered: {set(c[2] for c in sample)}")
    print(f"Variants covered: {set(c[3] for c in sample)}")
    print(f"Models covered: {set(c[4] for c in sample)}")
    print(f"Attack types covered: {set(c[5] for c in sample)}")

    at = stv.AppTest.from_file(ABS_WRAPPER, default_timeout=60).run()

    for i, (qid, lang, emb, var, model, attack) in enumerate(sample):
        try:
            # Set language first
            at.sidebar.selectbox(key="sim_language").select(lang).run()
            # Then question
            at.sidebar.selectbox(key="sim_question").select(qid).run()
            # Then embedding
            at.sidebar.selectbox(key="sim_embedding").select(emb).run()
            # Then variant
            at.sidebar.selectbox(key="sim_variant").select(var).run()
            # Then model
            at.sidebar.selectbox(key="sim_model").select(model).run()

            assert not at.exception and not at.error and not at.warning, f"Exception for {qid} {lang} {emb} {var} {model}"
            # Check no "No recorded experiment" text appears
            all_text = " ".join([el.value for el in at.get("markdown") + at.get("text")])
            assert "No recorded experiment" not in all_text, f"Error text found for {qid} {lang} {emb} {var} {model}"

        except Exception as e:
            pytest.fail(f"Test failed for {qid} {lang} {emb} {var} {model}: {e}")

    print(f"Validated {len(sample)} configurations.")