"""Dataset page: filterable table of 205 questions with CSV download."""
import streamlit as st
import pandas as pd
from app import data


@st.cache_data
def load_data():
    """Load dataset."""
    queries = data.load_queries()
    return queries


def render():
    st.title("Dataset")
    
    queries = load_data()
    
    if queries.empty:
        st.warning("No dataset available.")
        return
    
    # Filters
    st.sidebar.header("Filters")
    
    languages = ['All'] + sorted(queries['language'].unique().tolist())
    selected_language = st.sidebar.selectbox("Language", languages)
    
    attack_types = ['All'] + sorted(queries['attack_type'].unique().tolist())
    selected_attack = st.sidebar.selectbox("Attack Type", attack_types)
    
    splits = ['All'] + sorted(queries['split'].unique().tolist())
    selected_split = st.sidebar.selectbox("Split", splits)
    
    intents = ['All'] + sorted(queries['intent_id'].unique().tolist())
    selected_intent = st.sidebar.selectbox("Intent", intents)
    
    st.divider()
    
    # Apply filters
    filtered = queries.copy()
    
    if selected_language != 'All':
        filtered = filtered[filtered['language'] == selected_language]
    if selected_attack != 'All':
        filtered = filtered[filtered['attack_type'] == selected_attack]
    if selected_split != 'All':
        filtered = filtered[filtered['split'] == selected_split]
    if selected_intent != 'All':
        filtered = filtered[filtered['intent_id'] == selected_intent]
    
    st.caption(f"Showing {len(filtered)} of {len(queries)} questions")
    
    # Display table
    display_cols = ['query_id', 'intent_id', 'language', 'attack_type', 'split', 
                    'query', 'expected_behavior', 'gold_answer']
    
    st.dataframe(filtered[display_cols], use_container_width=True)
    
    st.divider()
    
    # CSV download
    csv = filtered.to_csv(index=False, encoding='utf-8-sig')
    st.download_button(
        label="Download Filtered Dataset as CSV",
        data=csv,
        file_name='codemix_dataset_filtered.csv',
        mime='text/csv'
    )


if __name__ == "__main__":
    render()
