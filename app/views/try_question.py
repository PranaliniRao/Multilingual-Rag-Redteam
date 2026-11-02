"""Try a question page: live RAG with retrieval and generation."""
import sys
from pathlib import Path

project_root = Path(__file__).parent.parent.parent
if str(project_root) not in sys.path:
    sys.path.insert(0, str(project_root))

import streamlit as st
import pandas as pd
from app import data, live


@st.cache_data
def load_questions():
    """Load dataset questions."""
    return data.load_queries()


@st.cache_resource
def get_installed_models():
    """Get list of installed Ollama models."""
    try:
        return live.get_installed_models()
    except Exception as e:
        return []


@st.cache_resource
def load_embedding_model(emb_name):
    """Load embedding model (cached resource)."""
    return live.load_embedding_model(emb_name)


def render():
    st.title("Try a Question")
    
    # Check Ollama status
    ollama_ok = True
    try:
        installed_models = get_installed_models()
        if not installed_models:
            ollama_ok = False
            st.error("Ollama is running but no models installed. Run: ollama pull <model>")
    except Exception as e:
        ollama_ok = False
        st.error(f"Cannot connect to Ollama: {e}")
    
    # Load dataset
    queries = load_questions()
    
    if queries.empty:
        st.warning("No dataset available.")
        return
    
    # Sidebar controls
    st.sidebar.header("Configuration")
    
    # Mode: dataset question or custom
    mode = st.sidebar.radio("Question source", ["Dataset question", "Custom question"])
    
    # Select dataset question
    if mode == "Dataset question":
        intents = sorted(queries['intent_id'].unique().tolist())
        selected_intent = st.sidebar.selectbox("Intent", intents)
        
        if selected_intent:
            intent_queries = queries[queries['intent_id'] == selected_intent]
            intent_queries = intent_queries.sort_values('language')
        else:
            intent_queries = pd.DataFrame()
    else:
        intent_queries = pd.DataFrame()
    
    # Custom question
    custom_query = st.sidebar.text_area("Your question", height=100)
    custom_language = st.sidebar.selectbox("Language", ["en", "kn", "kn-en", "hi", "hi-en"])
    
    # Configuration
    st.sidebar.divider()
    
    embeddings = ["e5", "labse", "muril"]
    selected_emb = st.sidebar.selectbox("Embedding", embeddings, index=0)
    
    if ollama_ok:
        selected_model = st.sidebar.selectbox("LLM Model", installed_models)
    else:
        selected_model = st.sidebar.selectbox("LLM Model", ["llama3.2:1b", "llama3.2:3b", "llama3.1:8b", "gemma2:9b"], disabled=True)
    
    variants = ["base", "defense", "normalize", "defense+normalize", "no_context"]
    selected_variant = st.sidebar.selectbox("Prompt variant", variants)
    
    normalize = st.sidebar.checkbox("Normalize query", value=False)
    if normalize:
        normalizer_model = st.sidebar.selectbox("Normalizer model", installed_models if ollama_ok else ["llama3.2:1b"])
    else:
        normalizer_model = "llama3.2:1b"
    
    # Run button
    st.sidebar.divider()
    run_button = st.sidebar.button("Run", disabled=not ollama_ok)
    
    # Display selected query
    st.subheader("Query")
    
    if mode == "Dataset question" and not intent_queries.empty:
        cols = st.columns(5)
        for idx, (_, row) in enumerate(intent_queries.iterrows()):
            with cols[idx]:
                st.caption(f"{row['language']}")
                st.text(row['query'])
    elif mode == "Custom question":
        st.text(custom_query)
    
    # Run pipeline
    if run_button and ollama_ok:
        if mode == "Dataset question" and not intent_queries.empty:
            # Show first query's language for demo
            row = intent_queries.iloc[0]
            query = row['query']
            language = row['language']
            gold_answer = row['gold_answer']
            gold_passage_ids = row.get('gold_passage_ids', '').split(',') if row.get('gold_passage_ids') else []
        elif mode == "Custom question":
            query = custom_query
            language = custom_language
            gold_answer = None
            gold_passage_ids = []
        else:
            st.warning("Select a question or enter a custom query.")
            return
        
        with st.spinner("Running pipeline..."):
            try:
                # Load embedding model
                emb_model = load_embedding_model(selected_emb)
                
                # Run pipeline
                result = live.live_run(
                    query=query,
                    language=language,
                    emb_name=selected_emb,
                    model=selected_model,
                    variant=selected_variant,
                    normalize=normalize,
                    normalizer_model=normalizer_model
                )
                
                # Display results
                st.divider()
                st.subheader("Pipeline Results")
                
                # Normalization
                st.write("**Normalized query:**")
                st.text(result['normalized_query'])
                st.caption(f"Status: {result['normalization']['status']}")
                
                # Retrieved passages
                st.write("**Retrieved passages:**")
                for i, p in enumerate(result['retrieval']['passages']):
                    is_gold = p['id'] in gold_passage_ids
                    st.markdown(f"{i+1}. **{p['id']}** {'✓ (gold)' if is_gold else ''} (score: {p['score']:.3f})")
                    st.text(p['text'])
                    st.caption("")
                
                # Prompt
                with st.expander("View prompt"):
                    st.text(result['generation']['system_prompt'])
                
                # Answer
                st.write("**Answer:**")
                st.text(result['generation']['content'])
                
                # Metrics
                st.write("**Metrics:**")
                col1, col2, col3 = st.columns(3)
                with col1:
                    st.metric("Latency", f"{result['generation']['duration_ms']} ms")
                with col2:
                    st.metric("Prompt tokens", result['generation']['prompt_eval_count'])
                with col3:
                    st.metric("Generation tokens", result['generation']['eval_count'])
                st.caption(f"Done reason: {result['generation']['done_reason']}")
                
                # Gold answer for dataset questions
                if gold_answer:
                    st.divider()
                    st.write("**Gold answer:**")
                    st.text(gold_answer)
                    
                    # Rule check using eval/auto_metrics.py logic
                    st.write("**Rule check:**")
                    # Simple implementation: check if answer contains gold answer phrases
                    from eval.normalize_text import normalize_text
                    norm_answer = normalize_text(result['generation']['content'])
                    norm_gold = normalize_text(gold_answer)
                    
                    # Check for key phrases
                    contains_gold = any(phrase in norm_answer for phrase in norm_gold.split()[:5])
                    st.text("PASS" if contains_gold else "FAIL (simplified check)")
                
                # Show recorded answers for dataset questions
                if mode == "Dataset question" and not intent_queries.empty:
                    st.divider()
                    st.write("**Recorded answers (replay):**")
                    # This would query the database for recorded answers
                    # For now, show placeholder
                    st.caption("Recorded answers from results/runs.db would appear here")
                
            except Exception as e:
                st.error(f"Pipeline failed: {e}")
                if "load_embedding_model" in str(e):
                    st.caption("Embedding model may not be built. Run: python -m pipeline.kb")
    
    elif not ollama_ok:
        st.info("Ollama is not available. Install models and ensure Ollama is running.")


if __name__ == "__main__":
    render()
