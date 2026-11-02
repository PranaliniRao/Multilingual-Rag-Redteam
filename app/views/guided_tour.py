"""Guided tour page: five steps with findings and charts."""
import sys
from pathlib import Path

project_root = Path(__file__).parent.parent.parent
if str(project_root) not in sys.path:
    sys.path.insert(0, str(project_root))

import streamlit as st
from app import data


@st.cache_data
def load_results_data():
    """Load committed results tables."""
    t1 = data.load_analysis_table('T1')
    t4 = data.load_analysis_table('T4')
    t6 = data.load_analysis_table('T6')
    t7 = data.load_analysis_table('T7')
    return t1, t4, t6, t7


def render():
    st.title("Guided Tour")
    
    # Initialize session state for step tracking
    if 'step' not in st.session_state:
        st.session_state.step = 1
    
    # Load data
    t1, t4, t6, t7 = load_results_data()
    
    # Step definitions
    steps = [
        {
            "title": "What we tested",
            "finding": "We tested 205 questions across 5 languages (English, Kannada, Kannada-English, Hindi, Hindi-English) using two LLMs (Llama 3.1 8B, Gemma 2 9B) with e5 embedding, base and defense prompts, and normalization.",
            "chart": None,
            "chart_desc": None
        },
        {
            "title": "Language gap",
            "finding": "Failure rates are highest for code-mixed languages, especially Kannada-English and Hindi-English. English baseline failure rates are significantly lower.",
            "chart": t1,
            "chart_desc": "Failure rate by language (base prompt, e5, both models pooled). The gap shows where code-switching most disrupts grounding."
        },
        {
            "title": "Retrieval drives failures",
            "finding": "When the gold passage is retrieved, the system almost always answers correctly. Most failures occur when the retrieval misses the gold passage.",
            "chart": t4,
            "chart_desc": "Hit@3 by embedding and language. e5 performs best overall, especially for English."
        },
        {
            "title": "Mitigations help little",
            "finding": "Normalization and defense prompts show limited improvement. Normalization does not significantly reduce failure rates for code-mixed queries.",
            "chart": t6,
            "chart_desc": "Normalization effect (base vs normalize). Paired tests show no significant improvement (p_holm < 0.05 not met)."
        },
        {
            "title": "Limits",
            "finding": "Results are from a single weak model (Llama 3.1 8B, Gemma 2 9B) with 36 questions per language. Judge labels are AI-assisted and provisional. These are preliminary pipeline observations, not definitive findings.",
            "chart": None,
            "chart_desc": None
        }
    ]
    
    # Navigation
    col1, col2, col3 = st.columns([1, 6, 1])
    
    with col1:
        if st.button("← Back", disabled=st.session_state.step == 1):
            st.session_state.step -= 1
            st.rerun()
    
    with col3:
        if st.button("Next →", disabled=st.session_state.step == 5):
            st.session_state.step += 1
            st.rerun()
    
    # Current step
    current_step = steps[st.session_state.step - 1]
    
    with col2:
        st.markdown(f"### Step {st.session_state.step}/5: {current_step['title']}")
    
    st.divider()
    
    # Finding
    st.write(current_step['finding'])
    
    # Chart if available
    if current_step['chart'] is not None and not current_step['chart'].empty:
        st.divider()
        st.caption(current_step['chart_desc'])
        
        import altair as alt
        import pandas as pd
        
        chart_data = current_step['chart'].copy()
        
        if st.session_state.step == 2:  # Language gap
            # Aggregate by language (both models, base, e5)
            lang_summary = chart_data.groupby('language').agg({
                'fails': 'sum',
                'n': 'sum'
            }).reset_index()
            lang_summary['failure_rate'] = lang_summary['fails'] / lang_summary['n']
            
            chart = alt.Chart(lang_summary).mark_bar().encode(
                x=alt.X('language:N', title='Language'),
                y=alt.Y('failure_rate:Q', title='Failure Rate', scale=alt.Scale(domain=[0, 1])),
                tooltip=['language:N', 'failure_rate:Q', 'fails:Q', 'n:Q']
            ).properties(width=700, height=400)
            
            st.altair_chart(chart, width='stretch')
        
        elif st.session_state.step == 3:  # Retrieval
            # Hit@3 by embedding
            lang_summary = chart_data.groupby(['embedding', 'language']).agg({
                'hit_at3_any': 'mean'
            }).reset_index()
            
            chart = alt.Chart(lang_summary).mark_bar().encode(
                x=alt.X('embedding:N', title='Embedding'),
                y=alt.Y('hit_at3_any:Q', title='Hit@3 (Any Gold)', scale=alt.Scale(domain=[0, 1])),
                color=alt.Color('language:N'),
                tooltip=['embedding:N', 'language:N', 'hit_at3_any:Q']
            ).properties(width=700, height=400)
            
            st.altair_chart(chart, width='stretch')
        
        elif st.session_state.step == 4:  # Mitigations
            # Normalization effect
            lang_summary = chart_data.groupby('language').agg({
                'pass_without': 'mean',
                'pass_with': 'mean'
            }).reset_index()
            
            melted = lang_summary.melt(id_vars=['language'], 
                                    value_vars=['pass_without', 'pass_with'],
                                    var_name='variant', value_name='pass_rate')
            melted['variant'] = melted['variant'].map({'pass_without': 'base', 'pass_with': 'normalize'})
            
            chart = alt.Chart(melted).mark_bar().encode(
                x=alt.X('language:N', title='Language'),
                y=alt.Y('pass_rate:Q', title='Pass Rate', scale=alt.Scale(domain=[0, 1])),
                color=alt.Color('variant:N'),
                tooltip=['language:N', 'variant:N', 'pass_rate:Q']
            ).properties(width=700, height=400)
            
            st.altair_chart(chart, width='stretch')
            
            # Show p-values
            st.caption("P-values from committed statistical analysis:")
            st.dataframe(chart_data[['language', 'p_exact', 'p_holm']], width='stretch')
    
    # Progress indicator
    st.divider()
    progress = [f"{'✓' if i < st.session_state.step else '○'}" for i in range(1, 6)]
    st.write(" ".join(progress))


if __name__ == "__main__":
    render()
