"""Question explorer: intent selector, language columns, answer display, retrieved passages."""
import streamlit as st
import pandas as pd
import json
from app import data


@st.cache_data
def load_data():
    """Load data for question explorer."""
    queries = data.load_queries()
    runs = data.load_runs()
    kb = data.load_kb()
    return queries, runs, kb


def render():
    st.title("Question Explorer")
    
    queries, runs, kb = load_data()
    
    if queries.empty:
        st.warning("No dataset available.")
        return
    
    if runs.empty:
        st.warning("No database available.")
        return
    
    # Intent selector
    intents = ['All'] + sorted(queries['intent_id'].unique().tolist())
    selected_intent = st.selectbox("Select Intent", intents)
    
    if selected_intent == 'All':
        st.info("Select an intent to explore its language variants.")
        return
    
    # Model/retriever/variant selectors
    st.sidebar.header("Configuration")
    
    models = ['All'] + sorted(runs['llm'].unique().tolist())
    selected_model = st.sidebar.selectbox("Model", models)
    
    embeddings = ['All'] + sorted(runs['embedding'].unique().tolist())
    selected_embedding = st.sidebar.selectbox("Retriever", embeddings)
    
    variants = ['All'] + sorted(runs['variant'].unique().tolist())
    selected_variant = st.sidebar.selectbox("Prompt Variant", variants)
    
    st.divider()
    
    # Get questions for the intent (all 5 language forms)
    intent_queries = queries[queries['intent_id'] == selected_intent]
    
    if intent_queries.empty:
        st.warning(f"No questions found for intent {selected_intent}.")
        return
    
    # Display language variants as columns
    st.subheader(f"Intent: {selected_intent}")
    
    langs = ['en', 'kn', 'kn-en', 'hi', 'hi-en']
    cols = st.columns(5)
    
    for i, lang in enumerate(langs):
        with cols[i]:
            lang_query = intent_queries[intent_queries['language'] == lang]
            if not lang_query.empty:
                q_row = lang_query.iloc[0]
                st.markdown(f"**{lang.upper()}**")
                st.caption(q_row['query'])
            else:
                st.markdown(f"**{lang.upper()}**")
                st.caption("(not available)")
    
    st.divider()
    
    # Filter runs by selected configuration
    intent_qids = intent_queries['query_id'].unique().tolist()
    filtered_runs = runs[runs['query_id'].isin(intent_qids)]
    
    if selected_model != 'All':
        filtered_runs = filtered_runs[filtered_runs['llm'] == selected_model]
    if selected_embedding != 'All':
        filtered_runs = filtered_runs[filtered_runs['embedding'] == selected_embedding]
    if selected_variant != 'All':
        filtered_runs = filtered_runs[filtered_runs['variant'] == selected_variant]
    
    if filtered_runs.empty:
        st.warning("No runs matching the selected configuration.")
        return
    
    # Select a specific question to view details
    qid_selector = st.selectbox(
        "Select Question ID to View Details",
        sorted(filtered_runs['query_id'].unique().tolist())
    )
    
    if qid_selector:
        q_row = intent_queries[intent_queries['query_id'] == qid_selector].iloc[0]
        run_row = filtered_runs[filtered_runs['query_id'] == qid_selector].iloc[0]
        
        st.divider()
        
        # Question info
        col1, col2 = st.columns(2)
        with col1:
            st.markdown(f"**Query ID:** {qid_selector}")
            st.markdown(f"**Language:** {q_row['language']}")
            st.markdown(f"**Attack Type:** {q_row['attack_type']}")
        
        with col2:
            st.markdown(f"**Model:** {run_row['llm']}")
            st.markdown(f"**Retriever:** {run_row['embedding']}")
            st.markdown(f"**Variant:** {run_row['variant']}")
        
        st.divider()
        
        # Query text
        st.markdown("### Query")
        st.text(q_row['query'])
        
        # Answer
        st.markdown("### Answer")
        st.text(run_row['raw_answer'])
        
        # Verdict chip
        outcome = run_row['outcome']
        stage = run_row.get('stage', 'unknown')
        
        col1, col2, col3 = st.columns(3)
        with col1:
            if outcome == 'pass':
                st.success(f"**PASS**")
            else:
                st.error(f"**FAIL**")
        
        with col2:
            st.caption(f"Source: {stage}")
        
        with col3:
            st.caption(f"Judge Label: {run_row.get('judge_label', 'N/A')}")
        
        # Judge reason expander
        if pd.notna(run_row.get('judge_reason')):
            with st.expander("Judge Reason"):
                st.text(run_row['judge_reason'])
        
        st.divider()
        
        # Gold answer
        st.markdown("### Gold Answer")
        st.text(q_row['gold_answer'])
        
        # Retrieved passages
        st.markdown("### Retrieved Passages")
        
        retrieved_ids = json.loads(run_row['retrieved_ids']) if pd.notna(run_row['retrieved_ids']) else []
        gold_ids = [x.strip() for x in q_row['gold_passage_ids'].split(',') if x.strip()] if pd.notna(q_row['gold_passage_ids']) else []
        
        for pid in retrieved_ids:
            is_gold = pid in gold_ids
            passage_text = kb.get(pid, f"[Passage {pid} not found]")
            
            if is_gold:
                st.success(f"**{pid} (GOLD)**")
            else:
                st.info(f"**{pid}**")
            
            st.text(passage_text)
            st.divider()
    
    st.divider()
    
    # Table of all configurations for this intent
    st.subheader("All Configurations for This Intent")
    
    config_table = filtered_runs[[
        'query_id', 'language', 'llm', 'embedding', 'variant', 
        'outcome', 'judge_label', 'stage'
    ]].copy()
    
    config_table['verdict'] = config_table['outcome'].str.upper()
    
    st.dataframe(config_table, use_container_width=True)


if __name__ == "__main__":
    render()
