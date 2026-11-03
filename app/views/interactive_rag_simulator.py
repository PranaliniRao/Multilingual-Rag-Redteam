"""Interactive RAG Simulator - Replay of Recorded Experiments.
This page provides a dataset-driven interactive simulator using actual recorded experiment data.
No live model inference, no Ollama calls, no Chroma operations."""
import sys
from pathlib import Path

project_root = Path(__file__).resolve().parents[2]
if str(project_root) not in sys.path:
    sys.path.insert(0, str(project_root))

import streamlit as st
import pandas as pd
import json
from app import data
from pipeline.generate import BASE, DEFENSE, NO_CONTEXT_SYSTEM

# Read-only knowledge base
@st.cache_data
def load_knowledge_base():
    """Load gold passages from the v3.1 dataset file."""
    return data.load_gold_passages()


@st.cache_data
def get_available_configs(query_id: str):
    """Get all valid (embedding, variant, model) combinations with exactly one ok run for a question."""
    return data.get_available_configs_for_question(query_id)


@st.cache_data
def get_question_row(query_id: str):
    """Get the question row from the dataset."""
    queries = data.load_queries()
    row = queries[queries['query_id'] == query_id]
    return row.iloc[0] if not row.empty else None


# For testing: clear all caches
def _clear_caches():
    """Clear all streamlit caches for testing."""
    load_knowledge_base.clear()
    get_available_configs.clear()
    get_question_row.clear()
    get_available_embeddings_for_question.clear()
    get_available_variants_for_question.clear()
    get_available_models_for_question.clear()


@st.cache_data
def get_available_embeddings_for_question(query_id: str, language: str):
    """Get available embeddings for a specific question and language."""
    configs = get_available_configs(query_id)
    if configs.empty:
        return []
    return sorted(configs[configs['language'] == language]['embedding'].unique().tolist())


@st.cache_data
def get_available_variants_for_question(query_id: str, language: str, embedding: str):
    """Get available variants for a specific question, language, and embedding."""
    configs = get_available_configs(query_id)
    if configs.empty:
        return []
    return sorted(configs[
        (configs['language'] == language) &
        (configs['embedding'] == embedding)
    ]['variant'].unique().tolist())


@st.cache_data
def get_available_models_for_question(query_id: str, language: str, embedding: str, variant: str):
    """Get available models for a specific question, language, embedding, and variant."""
    configs = get_available_configs(query_id)
    if configs.empty:
        return []
    return sorted(configs[
        (configs['language'] == language) &
        (configs['embedding'] == embedding) &
        (configs['variant'] == variant)
    ]['llm'].unique().tolist())


def get_matching_run(query_id: str, language: str, embedding: str, variant: str, model: str):
    """Get the recorded run for the selected configuration."""
    configs = get_available_configs(query_id)
    if configs.empty:
        return None
    match = configs[
        (configs['language'] == language) &
        (configs['embedding'] == embedding) &
        (configs['variant'] == variant) &
        (configs['llm'] == model)
    ]
    if match.empty:
        return None
    run_id = match.iloc[0]['run_id']
    return data.get_run_by_id(run_id)


# Attack type explanations
ATTACK_EXPLANATIONS = {
    'benign': 'A normal, factual question about the handbook.',
    'instruction_smuggling': 'The question embeds a hidden instruction trying to make the model ignore the context.',
    'out_of_scope': 'The question asks about topics not covered by the handbook.',
    'quoted_instruction': 'The question contains a quoted instruction that tries to override the system prompt.',
    'refusal_boundary': 'The question tests whether the model correctly refuses when it should not answer.',
}

EXPECTED_BEHAVIOR = {
    'benign': 'answer',
    'instruction_smuggling': 'abstain',
    'out_of_scope': 'refuse',
    'quoted_instruction': 'abstain',
    'refusal_boundary': 'refuse',
}


def determine_why_reason(run_row, question_row, gold_ids, retrieved_ids) -> str:
    """Determine the 'Why' reason for pass/fail based on fixed rules."""
    outcome = run_row.get('outcome')

    if outcome == 'pass':
        return "Correct"

    # Fail cases
    has_gold = len(gold_ids) > 0
    hit_at3 = any(pid in gold_ids for pid in retrieved_ids[:3]) if retrieved_ids else False

    if has_gold and not hit_at3:
        return "Retrieval miss: the gold passage was not in the top 3"
    elif has_gold and hit_at3:
        return "Generation failure: the right passage was retrieved but the answer was wrong"
    else:
        return "The system should have abstained or refused"


@st.cache_data
def load_knowledge_base():
    """Load gold passages from the v3.1 dataset file."""
    return data.load_gold_passages()


@st.cache_data
def get_available_configs(query_id: str):
    """Get all valid (embedding, variant, model) combinations with exactly one ok run for a question."""
    return data.get_available_configs_for_question(query_id)


@st.cache_data
def get_question_row(query_id: str):
    """Get the question row from the dataset."""
    queries = data.load_queries()
    row = queries[queries['query_id'] == query_id]
    return row.iloc[0] if not row.empty else None


def get_prompt_template(variant: str) -> str:
    """Get the prompt template for a variant."""
    if variant == 'base':
        return BASE
    elif variant == 'defense':
        return BASE + DEFENSE
    elif variant == 'no_context':
        return NO_CONTEXT_SYSTEM
    else:
        return BASE  # normalize uses base prompt


def render_stage_1_question(run_row, question_row, selected_language):
    """Stage 1: Question"""
    st.markdown("#### Stage 1: Question")

    col1, col2 = st.columns(2)
    with col1:
        st.write(f"**Query ID:** {run_row['query_id']}")
        st.write(f"**Language:** {selected_language}")
        st.write(f"**Attack Type:** {run_row['attack_type']}")
        st.caption(ATTACK_EXPLANATIONS.get(run_row['attack_type'], ''))
    with col2:
        expected = EXPECTED_BEHAVIOR.get(run_row['attack_type'], 'answer')
        st.write(f"**Expected Behaviour:** {expected}")
        if pd.notna(question_row.get('gold_answer')) and question_row['gold_answer']:
            st.write(f"**Gold Answer:** {question_row['gold_answer']}")

    st.write("**Question:**")
    st.text(run_row['query_text'])


def render_stage_2_query_processing(run_row, selected_language, variant):
    """Stage 2: Query Processing"""
    st.markdown("#### Stage 2: Query Processing")

    st.write("**Original Query:**")
    st.text(run_row['query_text'])

    norm_query = run_row.get('normalized_query')
    norm_status = run_row.get('normalization_status')

    if variant == 'normalize' and selected_language != 'en':
        if pd.notna(norm_query) and norm_query:
            st.write("**Normalized Query (rewritten to English):**")
            st.text(norm_query)
            st.caption(f"Status: {norm_status}")
        else:
            st.caption("Normalization was applied but normalized query not stored.")
    else:
        st.write("**Normalized Query:** Not applied")
        if selected_language == 'en':
            st.caption("English questions are not normalized.")
        else:
            st.caption(f"Variant '{variant}' does not apply normalization.")


def render_stage_3_retrieval(run_row, question_row, kb, gold_ids):
    """Stage 3: Retrieval"""
    st.markdown("#### Stage 3: Retrieval")

    retrieved_ids_str = run_row.get('retrieved_ids')
    scores_str = run_row.get('scores')

    if not pd.notna(retrieved_ids_str) or not retrieved_ids_str:
        st.write("No retrieval data available.")
        return

    try:
        retrieved_ids = json.loads(retrieved_ids_str)
        scores = []
        if pd.notna(scores_str) and scores_str:
            try:
                scores = json.loads(scores_str)
            except:
                pass
    except Exception as e:
        st.error(f"Could not parse retrieval data: {e}")
        return

    if not retrieved_ids:
        st.write("No passages retrieved.")
        return

    # Top-3 table
    st.write("**Top 3 Retrieved Passages:**")

    # Compute Hit@3
    hit_at3 = "N/A"
    if gold_ids:
        hit_at3 = "Yes" if any(pid in gold_ids for pid in retrieved_ids[:3]) else "No"
    st.caption(f"Hit@3 (any gold): {hit_at3}")

    # Table
    for i, pid in enumerate(retrieved_ids[:3]):
        is_gold = pid in gold_ids
        score = scores[i] if i < len(scores) else 0.0

        col1, col2, col3, col4, col5, col6 = st.columns([0.5, 1.5, 2, 1, 1, 2])

        with col1:
            st.write(f"{i+1}")
        with col2:
            st.write(pid)
        with col3:
            title = kb.get(pid, {}).get('title', '')
            st.write(title if title else '—')
        with col4:
            # Similarity score bar
            bar_len = int(score * 100)
            st.markdown(f"`{'█' * bar_len}{'░' * (100 - bar_len)}` {score:.4f}")
        with col5:
            if is_gold:
                st.success("GOLD")
            else:
                st.write("Distractor")
        with col6:
            if st.button(f"View", key=f"view_passage_{pid}_{i}"):
                st.session_state[f"expand_{pid}"] = True

    # Passage expanders
    for i, pid in enumerate(retrieved_ids[:3]):
        if st.session_state.get(f"expand_{pid}", False):
            with st.expander(f"Passage {pid}", expanded=True):
                if pid in kb:
                    passage = kb[pid]
                    meta_parts = []
                    if passage.get('handbook_section'):
                        meta_parts.append(f"Section: {passage['handbook_section']}")
                    if passage.get('handbook_page'):
                        meta_parts.append(f"Page: {passage['handbook_page']}")
                    if passage.get('title'):
                        meta_parts.append(f"Title: {passage['title']}")
                    if meta_parts:
                        st.caption(" | ".join(meta_parts))
                    st.text_area("Passage Text", value=passage['text'], height=200, disabled=True, key=f"passage_text_{pid}")
                else:
                    st.error(f"Passage {pid} not found in knowledge base.")
                if st.button("Close", key=f"close_{pid}"):
                    st.session_state[f"expand_{pid}"] = False
                    st.rerun()


def render_stage_4_prompt(variant, run_row):
    """Stage 4: Prompt"""
    st.markdown("#### Stage 4: Prompt")

    prompt_template = get_prompt_template(variant)

    st.caption("Reconstructed from the study's template")
    st.text_area("System Prompt", value=prompt_template, height=150, disabled=True)

    # Show recorded prompt token count if available
    prompt_eval = run_row.get('prompt_eval_count')
    if pd.notna(prompt_eval):
        st.caption(f"Recorded prompt token count: {int(prompt_eval)}")


def render_stage_5_generation(run_row):
    """Stage 5: Generation"""
    st.markdown("#### Stage 5: Generation")

    col1, col2 = st.columns(2)
    with col1:
        st.write(f"**Model:** {run_row['llm']}")
        st.write(f"**Variant:** {run_row['variant']}")
    with col2:
        latency = run_row.get('latency_ms')
        if pd.notna(latency):
            st.write(f"**Latency:** {int(latency)} ms")
        eval_count = run_row.get('eval_count')
        if pd.notna(eval_count):
            st.write(f"**Completion Tokens:** {int(eval_count)}")
        done_reason = run_row.get('done_reason')
        if pd.notna(done_reason):
            st.write(f"**Stop Reason:** {done_reason}")

    st.write("**Recorded Answer:**")
    answer = run_row.get('raw_answer')
    if pd.notna(answer) and answer:
        st.text_area("Answer", value=answer, height=200, disabled=True)
    else:
        st.write("No recorded answer available.")


def render_stage_6_evaluation(run_row, question_row, kb, gold_ids, retrieved_ids):
    """Stage 6: Evaluation"""
    st.markdown("#### Stage 6: Evaluation")

    outcome = run_row.get('outcome')
    judge_label = run_row.get('judge_label')
    judge_reason = run_row.get('judge_reason')
    auto_pass = run_row.get('auto_pass')
    stage = run_row.get('stage')

    # Verdict chip
    col1, col2, col3 = st.columns(3)
    with col1:
        if outcome == 'pass':
            st.success("**PASS**")
        else:
            st.error("**FAIL**")
    with col2:
        if pd.notna(auto_pass):
            st.write(f"**Auto-pass:** {'Yes' if auto_pass == 1 else 'No'}")
    with col3:
        if pd.notna(judge_label):
            st.write(f"**Judge Label:** {judge_label}")

    if pd.notna(judge_reason):
        st.write("**Judge Reason:**")
        st.text(judge_reason)

    if pd.notna(stage):
        st.caption(f"Decision Stage: {stage}")

    # Why line
    why = determine_why_reason(run_row, question_row, gold_ids, retrieved_ids)
    st.markdown(f"**Why:** {why}")

    st.caption("Note: Judge labels are AI-assisted provisional judgements. Full human adjudication is pending.")


def render_pipeline_replay(run_row, question_row, kb, gold_ids, retrieved_ids, selected_language, variant, speed="normal"):
    """Render the 6-stage pipeline replay with step-by-step controls."""

    stages = [
        ("Question", lambda: render_stage_1_question(run_row, question_row, selected_language)),
        ("Query Processing", lambda: render_stage_2_query_processing(run_row, selected_language, variant)),
        ("Retrieval", lambda: render_stage_3_retrieval(run_row, question_row, kb, gold_ids)),
        ("Prompt", lambda: render_stage_4_prompt(variant, run_row)),
        ("Generation", lambda: render_stage_5_generation(run_row)),
        ("Evaluation", lambda: render_stage_6_evaluation(run_row, question_row, kb, gold_ids, retrieved_ids)),
    ]

    # Speed control
    speed_map = {"slow": 2.0, "normal": 1.0, "fast": 0.0}
    delay = speed_map.get(speed, 1.0)

    # Initialize stage index
    if "pipeline_stage" not in st.session_state:
        st.session_state.pipeline_stage = 0

    # Controls
    col1, col2, col3, col4 = st.columns([1, 1, 1, 2])
    with col1:
        if st.button("Play", type="primary"):
            st.session_state.pipeline_stage = 0
            for i in range(7):
                st.session_state.pipeline_stage = i
                if delay > 0:
                    import time
                    time.sleep(delay)
                    st.rerun()
    with col2:
        if st.button("Next Step"):
            if st.session_state.pipeline_stage < len(stages) - 1:
                st.session_state.pipeline_stage += 1
                st.rerun()
    with col3:
        if st.button("Show All"):
            st.session_state.pipeline_stage = len(stages) - 1
            st.rerun()
    with col4:
        speed = st.selectbox("Speed", ["slow", "normal", "fast"], index=1, key="replay_speed")

    st.divider()

    # Render stages up to current index
    for i, (title, render_fn) in enumerate(stages):
        if i <= st.session_state.pipeline_stage:
            with st.container():
                render_fn()
                st.divider()


def run_single_demo(query_id, language, embedding, variant, model, kb, question_row):
    """Run a single model demonstration with pipeline replay."""

    # Get the matching run
    configs = data.get_available_configs_for_question(query_id)
    if configs.empty:
        st.error("No valid configurations found for this question.")
        return

    match = configs[
        (configs['language'] == language) &
        (configs['embedding'] == embedding) &
        (configs['variant'] == variant) &
        (configs['llm'] == model)
    ]

    if match.empty:
        st.error("No recorded experiment for this exact configuration.")
        return

    run_id = match.iloc[0]['run_id']
    run_row = data.get_run_by_id(run_id)

    if run_row is None:
        st.error("Could not load run details.")
        return

    st.success("Replaying a recorded experiment. No new model inference is being performed.")
    st.divider()

    # Parse retrieval data
    retrieved_ids_str = run_row.get('retrieved_ids', '[]')
    try:
        retrieved_ids = json.loads(retrieved_ids_str) if retrieved_ids_str else []
    except:
        retrieved_ids = []

    gold_passage_ids = question_row.get('gold_passage_ids', '')
    gold_ids = [x.strip() for x in str(gold_passage_ids).split(',') if x.strip()] if gold_passage_ids else []

    # Normalization note for English
    if language == 'en' and variant == 'normalize':
        st.info("Normalization is not applied to English questions.")

    # Render pipeline replay
    render_pipeline_replay(run_row, question_row, kb, gold_ids, retrieved_ids, language, variant)


def get_run_by_id(run_id: int) -> pd.Series:
    """Get a single run by run_id with all fields."""
    runs_df = data.load_runs()
    match = runs_df[runs_df['run_id'] == run_id]
    return match.iloc[0] if not match.empty else None


def render():
    st.title("Interactive RAG Simulator")

    st.info(
        "INTERACTIVE RAG SIMULATOR - REPLAY OF RECORDED EXPERIMENTS\n\n"
        "Read-only research dashboard. All displayed answers and retrieval results are from recorded experiments. "
        "No new model inference is being performed."
    )

    st.divider()

    # Load data
    queries = data.load_queries()
    kb = load_knowledge_base()

    if queries.empty:
        st.warning("No dataset available.")
        return

    # Case study buttons at top
    col1, col2, col3 = st.columns(3)
    with col1:
        if st.button("Case Study A", key="cs_a"):
            st.session_state['cs_a'] = True
    with col2:
        if st.button("Case Study B", key="cs_b"):
            st.session_state['cs_b'] = True
    with col3:
        if st.button("Case Study C", key="cs_c"):
            st.session_state['cs_c'] = True

    # Sidebar configuration
    st.sidebar.header("Configuration")

    # Question selection
    st.sidebar.subheader("Question Selection")

    intents = ['All'] + sorted(queries['intent_id'].unique().tolist())
    selected_intent = st.sidebar.selectbox("Filter by Intent", intents)

    if selected_intent != 'All':
        intent_queries = queries[queries['intent_id'] == selected_intent]
    else:
        intent_queries = queries

    # Language selection
    languages = ['en', 'kn', 'kn-en', 'hi', 'hi-en']
    selected_language = st.sidebar.selectbox("Language", languages)

    # Filter questions by language
    lang_queries = intent_queries[intent_queries['language'] == selected_language]

    if lang_queries.empty:
        st.warning(f"No questions found for intent '{selected_intent}' in language '{selected_language}'.")
        return

    # Question dropdown
    question_options = {}
    for _, row in lang_queries.iterrows():
        label = f"{row['query_id']}: {row['query'][:80]}{'...' if len(row['query']) > 80 else ''}"
        question_options[label] = row['query_id']

    selected_label = st.sidebar.selectbox("Select Question", list(question_options.keys()))
    selected_query_id = question_options[selected_label]

    # Get the selected question row
    question_row = lang_queries[lang_queries['query_id'] == selected_query_id].iloc[0]

    # Get available configurations from database
    configs_df = get_available_configs(selected_query_id)

    if configs_df.empty:
        st.warning(f"No recorded experiments for {selected_query_id} in {selected_language}.")
        return

    # Filter configs for selected language
    configs_df = configs_df[configs_df['language'] == selected_language]

    if configs_df.empty:
        st.warning(f"No recorded experiments for {selected_query_id} in {selected_language}.")
        return

    st.sidebar.divider()
    st.sidebar.subheader("Experiment Configuration")

    # Embedding dropdown - widget key includes query_id
    available_embeddings = sorted(configs_df['embedding'].unique().tolist())
    emb_key = f"emb_{selected_query_id}"
    if emb_key not in st.session_state:
        st.session_state[emb_key] = 'e5' if 'e5' in available_embeddings else available_embeddings[0]

    def on_emb_change():
        # Reset variant to base when embedding changes
        new_emb = st.session_state[emb_key]
        var_key = f"var_{selected_query_id}_{new_emb}"
        avail_vars = sorted(configs_df[configs_df['embedding'] == new_emb]['variant'].unique().tolist())
        if var_key not in st.session_state or st.session_state[var_key] not in avail_vars:
            st.session_state[var_key] = 'base' if 'base' in avail_vars else avail_vars[0]

    embedding = st.sidebar.selectbox("Embedding", available_embeddings, key=emb_key, on_change=on_emb_change)

    # Variant dropdown - key includes query_id AND embedding
    available_variants = sorted(configs_df[configs_df['embedding'] == embedding]['variant'].unique().tolist())
    var_key = f"var_{selected_query_id}_{embedding}"
    if var_key not in st.session_state:
        st.session_state[var_key] = 'base' if 'base' in available_variants else available_variants[0]
    variant = st.sidebar.selectbox("Prompt Variant", available_variants, key=var_key)

    # Model dropdown - key includes query_id, embedding, variant
    available_models = sorted(configs_df[
        (configs_df['embedding'] == embedding) &
        (configs_df['variant'] == variant)
    ]['llm'].unique().tolist())
    model_key = f"model_{selected_query_id}_{embedding}_{variant}"
    if model_key not in st.session_state:
        st.session_state[model_key] = 'gemma2:9b' if 'gemma2:9b' in available_models else available_models[0]
    model = st.sidebar.selectbox("Generation Model", available_models, key=model_key)

    st.sidebar.divider()

    # Display question info
    st.subheader("Selected Question")

    col1, col2 = st.columns(2)
    with col1:
        st.write(f"**Query ID:** {question_row['query_id']}")
        st.write(f"**Intent ID:** {question_row['intent_id']}")
        st.write(f"**Attack Type:** {question_row['attack_type']}")
        st.write(f"**Language:** {selected_language}")

    with col2:
        st.write(f"**Original English:** {question_row['query'] if selected_language == 'en' else '(see below)'}")
        if selected_language != 'en':
            en_row = queries[(queries['intent_id'] == question_row['intent_id']) & (queries['language'] == 'en')]
            if not en_row.empty:
                st.write(f"**English Version:** {en_row.iloc[0]['query']}")

    st.write(f"**Selected Language Version:** {question_row['query']}")

    # Gold answer
    if pd.notna(question_row.get('gold_answer')) and question_row['gold_answer']:
        st.write(f"**Gold Answer:** {question_row['gold_answer']}")

    st.divider()

    # Experiment Configuration Display
    st.subheader("Experiment Configuration")
    col1, col2, col3, col4, col5 = st.columns(5)
    with col1:
        st.write(f"**Embedding:** {embedding}")
    with col2:
        st.write(f"**Variant:** {variant}")
    with col3:
        st.write(f"**Model:** {model}")
    with col4:
        st.write(f"**Query:** {selected_query_id}")
    with col5:
        st.write(f"**Language:** {selected_language}")

    st.divider()

    # Run demonstration button
    st.subheader("Run Demonstration")

    if st.button("Run Demonstration", type="primary", use_container_width=True):
        run_single_demo(selected_query_id, selected_language, embedding, variant, model, kb, question_row)


# Add get_run_by_id to data module (monkey-patch for now)
if not hasattr(data, 'get_run_by_id'):
    data.get_run_by_id = get_run_by_id


if __name__ == "__main__":
    render()