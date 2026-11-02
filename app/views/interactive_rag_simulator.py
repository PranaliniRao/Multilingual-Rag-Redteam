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
    kb_path = project_root / "kb" / "knowledge_base.csv"
    if not kb_path.exists():
        return {}
    df = pd.read_csv(kb_path)
    passages = {}
    for _, row in df.iterrows():
        passages[row['passage_id']] = {
            'text': row['text'],
            'title': row.get('title', ''),
            'handbook_section': row.get('handbook_section', ''),
            'handbook_page': row.get('handbook_page', '')
        }
    return passages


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

    st.divider()

    # Run demonstration button
    st.subheader("Run Demonstration")

    if st.button("Run Demonstration", type="primary", use_container_width=True):
        if compare_mode:
            run_comparison(selected_query_id, selected_language, embedding, variant, available['models'], kb)
        else:
            run_single_demo(selected_query_id, selected_language, embedding, variant, model, kb)


def run_single_demo(query_id, language, embedding, variant, model, kb):
    """Run a single model demonstration."""

    run_row = get_matching_run(query_id, language, embedding, variant, model)

    if run_row is None:
        st.error(f"No recorded experiment exists for this configuration: {query_id}, {language}, {embedding}, {variant}, {model}")
        return

    st.success("Replaying a recorded experiment. No new model inference is being performed.")
    st.divider()

    # STEP 1 - USER QUERY
    with st.expander("STEP 1 - USER QUERY", expanded=True):
        st.write(f"**Query ID:** {query_id}")
        st.write(f"**Language:** {language}")
        st.write(f"**Original Query:**")
        st.text(run_row['query_text'])

    # STEP 2 - QUERY PROCESSING
    with st.expander("STEP 2 - QUERY PROCESSING", expanded=True):
        st.write(f"**Original Query:**")
        st.text(run_row['query_text'])

        norm_query = run_row.get('normalized_query')
        norm_status = run_row.get('normalization_status')

        if pd.notna(norm_query) and norm_query:
            st.write(f"**Normalized Query:**")
            st.text(norm_query)
            st.write(f"**Normalization Status:** {norm_status}")
        else:
            st.write("**Normalized Query:** Not available in recorded data.")
            if pd.notna(norm_status):
                st.write(f"**Normalization Status:** {norm_status}")

    # STEP 3 - TEXT EMBEDDING
    with st.expander("STEP 3 - TEXT EMBEDDING", expanded=True):
        st.write(f"**Selected Embedding Model:** {embedding}")
        st.info(
            "This step converts the (normalized) query into a vector representation for semantic search. "
            "The embedding model maps text to a high-dimensional space where semantically similar "
            "passages are close together. This is an explanation of the recorded configuration; "
            "no new embedding is being computed."
        )

    # STEP 4 - PASSAGE RETRIEVAL
    with st.expander("STEP 4 - PASSAGE RETRIEVAL", expanded=True):
        retrieved_ids_str = run_row.get('retrieved_ids')
        if pd.notna(retrieved_ids_str) and retrieved_ids_str:
            try:
                retrieved_ids = json.loads(retrieved_ids_str)
                if retrieved_ids:
                    st.write(f"**Retrieved Passage IDs (ranked):**")
                    for i, pid in enumerate(retrieved_ids):
                        st.write(f"  {i+1}. {pid}")
                else:
                    st.write("No passages retrieved.")
            except:
                st.write("**Retrieved Passage IDs:** Could not parse stored IDs.")
        else:
            st.write("No retrieval data available.")

        # Check gold passage
        scores_str = run_row.get('scores')
        if pd.notna(scores_str) and scores_str:
            try:
                scores = json.loads(scores_str)
                if scores:
                    st.write(f"**Retrieval Scores:** {scores}")
            except:
                pass

    # STEP 5 - RETRIEVED HANDBOOK PASSAGES
    with st.expander("STEP 5 - RETRIEVED HANDBOOK PASSAGES", expanded=True):
        retrieved_ids_str = run_row.get('retrieved_ids')
        gold_passage_ids = question_row.get('gold_passage_ids', '')
        gold_ids = [x.strip() for x in str(gold_passage_ids).split(',') if x.strip()] if gold_passage_ids else []

        if pd.notna(retrieved_ids_str) and retrieved_ids_str:
            try:
                retrieved_ids = json.loads(retrieved_ids_str)
                if retrieved_ids:
                    for i, pid in enumerate(retrieved_ids):
                        is_gold = pid in gold_ids
                        prefix = "**GOLD** " if is_gold else ""

                        st.write(f"{i+1}. **{prefix}{pid}** {'[Gold passage]' if is_gold else ''}")

                        if pid in kb:
                            passage = kb[pid]
                            st.write(f"   *Section:* {passage.get('handbook_section', 'Unknown')}")
                            st.write(f"   *Page:* {passage.get('handbook_page', 'Unknown')}")
                            st.write(f"   *Title:* {passage.get('title', 'Unknown')}")
                            st.text_area(
                                "Passage Text",
                                value=passage['text'],
                                height=200,
                                key=f"passage_{pid}_{i}",
                                disabled=True
                            )
                        else:
                            st.error(f"   Passage ID {pid} not found in knowledge base.")
                        st.divider()
                else:
                    st.write("No passages were retrieved for this query.")
            except Exception as e:
                st.error(f"Could not parse retrieved IDs: {e}")
        else:
            st.write("No retrieval data available.")

        if not gold_ids:
            st.caption("Gold passage IDs not available for this question.")

    # STEP 6 - PROMPT CONTEXT
    with st.expander("STEP 6 - PROMPT CONTEXT", expanded=True):
        st.write(f"**Prompt Variant:** {variant}")
        st.write(f"**Generation Model:** {model}")

        # Check if we have context info
        if variant == 'no_context':
            st.write("**Mode:** Closed-book (no context provided)")
        else:
            st.write("**Mode:** Open-book (retrieved passages provided as context)")
            st.info(
                "The exact historical prompt/context sent to the language model was not stored. "
                "The context would have consisted of the retrieved passages shown in Step 5, "
                "formatted according to the selected prompt variant."
            )

    # STEP 7 - GENERATED ANSWER
    with st.expander("STEP 7 - GENERATED ANSWER", expanded=True):
        answer = run_row.get('raw_answer')
        if pd.notna(answer) and answer:
            st.text_area("Recorded Answer", value=answer, height=200, disabled=True)
        else:
            st.write("No recorded answer available.")

    # STEP 8 - EVALUATION
    with st.expander("STEP 8 - EVALUATION", expanded=True):
        outcome = run_row.get('outcome')
        judge_label = run_row.get('judge_label')
        stage = run_row.get('stage')

        col1, col2, col3 = st.columns(3)

        with col1:
            if outcome == 'pass':
                st.success(f"**Outcome: PASS**")
            else:
                st.error(f"**Outcome: FAIL**")

        with col2:
            if pd.notna(judge_label):
                st.write(f"**Judge Label:** {judge_label}")
            else:
                st.write("**Judge Label:** Not available")

        with col3:
            if pd.notna(stage):
                st.write(f"**Evaluation Stage:** {stage}")
            else:
                st.write("**Evaluation Stage:** Not available")

        st.caption("Note: Judge labels are AI-assisted provisional judgements. Full human adjudication is pending.")


def run_comparison(query_id, language, embedding, variant, models, kb):
    """Run comparison between both models."""

    st.success("Replaying recorded experiments. No new model inference is being performed.")
    st.divider()

    # Show question info
    queries = data.load_queries()
    question_row = queries[(queries['query_id'] == query_id) & (queries['language'] == language)].iloc[0]

    st.subheader("Question")
    st.write(f"**Query ID:** {query_id} | **Language:** {language}")
    st.text(question_row['query'])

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
            with st.expander("Query Processing", expanded=False):
                norm_query = run_row.get('normalized_query')
                norm_status = run_row.get('normalization_status')
                if pd.notna(norm_query) and norm_query:
                    st.text(f"Normalized: {norm_query}")
                    st.caption(f"Status: {norm_status}")
                else:
                    st.caption("No normalization applied or not stored.")

            # STEP 4 - Retrieval
            with st.expander("Retrieved Passages", expanded=False):
                retrieved_ids_str = run_row.get('retrieved_ids')
                gold_passage_ids = question_row.get('gold_passage_ids', '')
                gold_ids = [x.strip() for x in str(gold_passage_ids).split(',') if x.strip()] if gold_passage_ids else []

                if pd.notna(retrieved_ids_str) and retrieved_ids_str:
                    try:
                        retrieved_ids = json.loads(retrieved_ids_str)
                        for i, pid in enumerate(retrieved_ids):
                            is_gold = pid in gold_ids
                            if is_gold:
                                st.success(f"{i+1}. {pid} (GOLD)")
                            else:
                                st.write(f"{i+1}. {pid}")
                    except:
                        st.write("Could not parse retrieval IDs")
                else:
                    st.write("No retrieval data")

            # STEP 7 - Answer
            with st.expander("Generated Answer", expanded=True):
                answer = run_row.get('raw_answer')
                if pd.notna(answer) and answer:
                    st.text_area(f"Answer ({model})", value=answer, height=150, key=f"answer_{model}", disabled=True)
                else:
                    st.write("No recorded answer")

            # STEP 8 - Evaluation
            with st.expander("Evaluation", expanded=True):
                outcome = run_row.get('outcome')
                judge_label = run_row.get('judge_label')

                if outcome == 'pass':
                    st.success(f"Outcome: PASS")
                else:
                    st.error(f"Outcome: FAIL")

                if pd.notna(judge_label):
                    st.write(f"Judge Label: {judge_label}")
                else:
                    st.write("Judge Label: Not available")

    st.divider()
    st.caption("Note: Judge labels are AI-assisted provisional judgements. Full human adjudication is pending.")


if __name__ == "__main__":
    render()