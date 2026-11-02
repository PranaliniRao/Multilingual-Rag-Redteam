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

# Read-only knowledge base
@st.cache_data
def load_knowledge_base():
    """Load handbook passages from the read-only knowledge base file."""
    return data.load_kb()


@st.cache_data
def get_experiment_configurations():
    """Get all valid experiment configurations from the database."""
    runs = data.load_runs()
    if runs.empty:
        return {}

    # Filter to test split only (grounded runs)
    runs = runs[runs['variant'] != 'no_context']

    # Build configuration map
    configs = {}
    for _, row in runs.iterrows():
        key = (row['query_id'], row['language'], row['embedding'], row['variant'], row['llm'])
        if key not in configs:
            configs[key] = row

    return configs


@st.cache_data
def get_available_configs_for_question(query_id, language):
    """Get available embeddings, variants, and models for a specific question and language."""
    configs = get_experiment_configurations()

    embeddings = set()
    variants = set()
    models = set()

    for (qid, lang, emb, var, llm), row in configs.items():
        if qid == query_id and lang == language:
            embeddings.add(emb)
            variants.add(var)
            models.add(llm)

    return {
        'embeddings': sorted(list(embeddings)),
        'variants': sorted(list(variants)),
        'models': sorted(list(models))
    }


def get_matching_run(query_id, language, embedding, variant, model):
    """Get the recorded run for the selected configuration."""
    configs = get_experiment_configurations()
    key = (query_id, language, embedding, variant, model)
    return configs.get(key)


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

    # Show available configurations
    available = get_available_configs_for_question(selected_query_id, selected_language)

    if not available['embeddings']:
        st.warning(f"No recorded experiments for {selected_query_id} in {selected_language}.")
        return

    st.sidebar.divider()
    st.sidebar.subheader("Experiment Configuration")

    # Embedding selection
    embedding = st.sidebar.selectbox("Embedding", available['embeddings'])

    # Variant selection
    variant = st.sidebar.selectbox("Prompt Variant", available['variants'])

    # Model selection
    model_mode = st.sidebar.radio("Model Selection", ["Single Model", "Compare Both Models"])

    if model_mode == "Single Model":
        model = st.sidebar.selectbox("Generation Model", available['models'])
        compare_mode = False
    else:
        model = None
        compare_mode = True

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
        st.write(f"**Model:** {model if not compare_mode else 'Both'}")
    with col4:
        st.write(f"**Query:** {selected_query_id}")
    with col5:
        st.write(f"**Language:** {selected_language}")

    st.divider()

    # Run demonstration button
    st.subheader("Run Demonstration")

    if st.button("Run Demonstration", type="primary", use_container_width=True):
        if compare_mode:
            run_comparison(selected_query_id, selected_language, embedding, variant, available['models'], kb, question_row)
        else:
            run_single_demo(selected_query_id, selected_language, embedding, variant, model, kb, question_row)


def run_single_demo(query_id, language, embedding, variant, model, kb, question_row):
    """Run a single model demonstration."""

    run_row = get_matching_run(query_id, language, embedding, variant, model)

    if run_row is None:
        st.error(f"No recorded experiment exists for this configuration: {query_id}, {language}, {embedding}, {variant}, {model}")
        return

    st.success("Replaying a recorded experiment. No new model inference is being performed.")
    st.divider()

    # STEP 1 - USER QUERY
    st.markdown("### STEP 1 - USER QUERY")
    st.write(f"**Query ID:** {query_id}")
    st.write(f"**Language:** {language}")
    st.write("**Original Query:**")
    st.text(run_row['query_text'])

    st.divider()

    # STEP 2 - QUERY PROCESSING
    st.markdown("### STEP 2 - QUERY PROCESSING")
    st.write("**Original Query:**")
    st.text(run_row['query_text'])

    norm_query = run_row.get('normalized_query')
    norm_status = run_row.get('normalization_status')

    if pd.notna(norm_query) and norm_query:
        st.write("**Normalized Query:**")
        st.text(norm_query)
        st.write(f"**Normalization Status:** {norm_status}")
    else:
        st.write("**Normalized Query:** Not available in recorded data.")
        if pd.notna(norm_status):
            st.write(f"**Normalization Status:** {norm_status}")

    st.divider()

    # STEP 3 - TEXT EMBEDDING
    st.markdown("### STEP 3 - TEXT EMBEDDING")
    st.write(f"**Selected Embedding Model:** {embedding}")
    st.info(
        "This step converts the (normalized) query into a vector representation for semantic search. "
        "The embedding model maps text to a high-dimensional space where semantically similar "
        "passages are close together. This is an explanation of the recorded configuration; "
        "no new embedding is being computed."
    )

    st.divider()

    # STEP 4 - PASSAGE RETRIEVAL
    st.markdown("### STEP 4 - PASSAGE RETRIEVAL")
    retrieved_ids_str = run_row.get('retrieved_ids')
    scores_str = run_row.get('scores')

    if pd.notna(retrieved_ids_str) and retrieved_ids_str:
        try:
            retrieved_ids = json.loads(retrieved_ids_str)
            scores = []
            if pd.notna(scores_str) and scores_str:
                try:
                    scores = json.loads(scores_str)
                except:
                    pass

            if retrieved_ids:
                st.write("**Retrieved Passage IDs (ranked):**")
                for i, pid in enumerate(retrieved_ids):
                    score_info = f" (score: {scores[i]:.4f})" if i < len(scores) else ""
                    st.write(f"  {i+1}. {pid}{score_info}")
            else:
                st.write("No passages retrieved.")
        except:
            st.write("**Retrieved Passage IDs:** Could not parse stored IDs.")
    else:
        st.write("No retrieval data available.")

    st.divider()

    # STEP 5 - RETRIEVED HANDBOOK PASSAGES
    st.markdown("### STEP 5 - RETRIEVED HANDBOOK PASSAGES")

    retrieved_ids_str = run_row.get('retrieved_ids')
    scores_str = run_row.get('scores')
    gold_passage_ids = question_row.get('gold_passage_ids', '')
    gold_ids = [x.strip() for x in str(gold_passage_ids).split(',') if x.strip()] if gold_passage_ids else []

    if pd.notna(retrieved_ids_str) and retrieved_ids_str:
        try:
            retrieved_ids = json.loads(retrieved_ids_str)
            scores = []
            if pd.notna(scores_str) and scores_str:
                try:
                    scores = json.loads(scores_str)
                except:
                    pass

            if retrieved_ids:
                for i, pid in enumerate(retrieved_ids):
                    is_gold = pid in gold_ids
                    score_info = f" | Score: {scores[i]:.4f}" if i < len(scores) else ""

                    st.markdown(f"**{i+1}. {pid}** {'[GOLD PASSAGE]' if is_gold else ''}{score_info}")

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

                        st.text_area(
                            "Passage Text",
                            value=passage['text'],
                            height=200,
                            key=f"passage_{pid}_{i}",
                            disabled=True
                        )
                    else:
                        st.error(f"Passage ID {pid} not found in knowledge base.")
                    st.divider()
            else:
                st.write("No passages were retrieved for this query.")
        except Exception as e:
            st.error(f"Could not parse retrieved IDs: {e}")
    else:
        st.write("No retrieval data available.")

    if not gold_ids:
        st.caption("Gold passage IDs not available in recorded data.")

    st.divider()

    # STEP 6 - PROMPT CONTEXT
    st.markdown("### STEP 6 - CONTEXT SENT TO THE MODEL")
    st.write(f"**Prompt Variant:** {variant}")
    st.write(f"**Generation Model:** {model}")

    if variant == 'no_context':
        st.write("**Mode:** Closed-book (no context provided)")
    else:
        st.write("**Mode:** Open-book (retrieved passages provided as context)")
        st.info(
            "Exact historical prompt context was not stored. The passages above are the recorded retrieval results."
        )

    st.divider()

    # STEP 7 - GENERATED ANSWER
    st.markdown("### STEP 7 - GENERATED ANSWER")
    answer = run_row.get('raw_answer')
    if pd.notna(answer) and answer:
        st.text_area("Recorded Answer", value=answer, height=200, disabled=True)
    else:
        st.write("No recorded answer available.")

    st.divider()

    # STEP 8 - EVALUATION
    st.markdown("### STEP 8 - EVALUATION")
    outcome = run_row.get('outcome')
    judge_label = run_row.get('judge_label')
    judge_reason = run_row.get('judge_reason')
    auto_pass = run_row.get('auto_pass')
    stage = run_row.get('stage')

    col1, col2, col3 = st.columns(3)

    with col1:
        if outcome == 'pass':
            st.success("**Outcome: PASS**")
        else:
            st.error("**Outcome: FAIL**")

    with col2:
        if pd.notna(auto_pass):
            st.write(f"**Auto-pass:** {'Yes' if auto_pass == 1 else 'No'}")
        else:
            st.write("**Auto-pass:** Not available")

    with col3:
        if pd.notna(judge_label):
            st.write(f"**Judge Label:** {judge_label}")
        else:
            st.write("**Judge Label:** Not available")

    if pd.notna(judge_reason):
        st.write("**Judge Reason:**")
        st.text(judge_reason)

    if pd.notna(stage):
        st.caption(f"Evaluation Stage: {stage}")

    st.caption("Note: Judge labels are AI-assisted provisional judgements. Full human adjudication is pending.")


def run_comparison(query_id, language, embedding, variant, models, kb, question_row):
    """Run comparison between both models."""

    st.success("Replaying recorded experiments. No new model inference is being performed.")
    st.divider()

    # Show question info
    st.subheader("Question")
    st.write(f"**Query ID:** {query_id} | **Language:** {language}")
    st.text(question_row['query'])

    if pd.notna(question_row.get('gold_answer')) and question_row['gold_answer']:
        st.write(f"**Gold Answer:** {question_row['gold_answer']}")

    st.divider()

    # Configuration info
    st.subheader("Experiment Configuration")
    col1, col2, col3, col4 = st.columns(4)
    with col1:
        st.write(f"**Embedding:** {embedding}")
    with col2:
        st.write(f"**Variant:** {variant}")
    with col3:
        st.write(f"**Query:** {query_id}")
    with col4:
        st.write(f"**Language:** {language}")

    st.divider()

    # Get runs for both models
    cols = st.columns(2)

    for idx, model in enumerate(sorted(models)):
        run_row = get_matching_run(query_id, language, embedding, variant, model)

        with cols[idx]:
            st.subheader(model)

            if run_row is None:
                st.warning(f"No recorded experiment for {model}")
                continue

            # STEP 2 - Query Processing
            st.markdown("**Query Processing**")
            norm_query = run_row.get('normalized_query')
            norm_status = run_row.get('normalization_status')
            if pd.notna(norm_query) and norm_query:
                st.text(f"Normalized: {norm_query}")
                st.caption(f"Status: {norm_status}")
            else:
                st.caption("Normalization not applied or not stored.")

            # STEP 4 - Retrieval
            st.markdown("**Retrieved Passages**")
            retrieved_ids_str = run_row.get('retrieved_ids')
            scores_str = run_row.get('scores')
            gold_passage_ids = question_row.get('gold_passage_ids', '')
            gold_ids = [x.strip() for x in str(gold_passage_ids).split(',') if x.strip()] if gold_passage_ids else []

            if pd.notna(retrieved_ids_str) and retrieved_ids_str:
                try:
                    retrieved_ids = json.loads(retrieved_ids_str)
                    scores = []
                    if pd.notna(scores_str) and scores_str:
                        try:
                            scores = json.loads(scores_str)
                        except:
                            pass

                    for i, pid in enumerate(retrieved_ids):
                        is_gold = pid in gold_ids
                        score_info = f" (score: {scores[i]:.4f})" if i < len(scores) else ""
                        if is_gold:
                            st.success(f"{i+1}. {pid} [GOLD]{score_info}")
                        else:
                            st.write(f"{i+1}. {pid}{score_info}")
                except:
                    st.write("Could not parse retrieval IDs")
            else:
                st.write("No retrieval data")

            # STEP 5 - Passage Text (abbreviated for comparison view)
            st.markdown("**Passage Text**")
            if pd.notna(retrieved_ids_str) and retrieved_ids_str:
                try:
                    retrieved_ids = json.loads(retrieved_ids_str)
                    for i, pid in enumerate(retrieved_ids):
                        if pid in kb:
                            passage = kb[pid]
                            is_gold = pid in gold_ids
                            prefix = "[GOLD] " if is_gold else ""
                            st.caption(f"{i+1}. {prefix}{pid}")
                            st.text_area(
                                f"Passage {pid}",
                                value=passage['text'][:500] + ("..." if len(passage['text']) > 500 else ""),
                                height=120,
                                key=f"comp_{model}_{pid}_{i}",
                                disabled=True
                            )
                        else:
                            st.error(f"{pid} not in KB")
                except:
                    pass

            # STEP 7 - Answer
            st.markdown("**Generated Answer**")
            answer = run_row.get('raw_answer')
            if pd.notna(answer) and answer:
                st.text_area(f"Answer ({model})", value=answer, height=150, key=f"answer_{model}", disabled=True)
            else:
                st.write("No recorded answer")

            # STEP 8 - Evaluation
            st.markdown("**Evaluation**")
            outcome = run_row.get('outcome')
            judge_label = run_row.get('judge_label')
            auto_pass = run_row.get('auto_pass')

            if outcome == 'pass':
                st.success("Outcome: PASS")
            else:
                st.error("Outcome: FAIL")

            if pd.notna(auto_pass):
                st.write(f"Auto-pass: {'Yes' if auto_pass == 1 else 'No'}")
            if pd.notna(judge_label):
                st.write(f"Judge Label: {judge_label}")

    st.divider()
    st.caption("Note: Judge labels are AI-assisted provisional judgements. Full human adjudication is pending.")


if __name__ == "__main__":
    render()