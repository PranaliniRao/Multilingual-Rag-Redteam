"""Overview page: headline cards, failure rate by language, findings summary."""
import streamlit as st
import pandas as pd
import altair as alt
from app import data


@st.cache_data
def load_data():
    """Load data for overview."""
    queries = data.load_queries()
    runs = data.load_runs()
    stats = data.get_db_stats()
    return queries, runs, stats


def render():
    st.title("Overview")
    
    queries, runs, stats = load_data()
    
    # Judge reliability banner
    st.info(
        "⚠️ **Judge reliability**: Agreement with provisional AI-assisted labels is 84% on 43 answers, "
        "36 questions per language. Results are exploratory."
    )
    
    st.divider()
    
    # Headline cards
    col1, col2, col3, col4 = st.columns(4)
    
    with col1:
        st.metric("Total Runs", stats.get('total_runs', 0))
    
    with col2:
        st.metric("Total Judgments", stats.get('total_judgments', 0))
    
    with col3:
        if not queries.empty:
            st.metric("Questions", len(queries))
        else:
            st.metric("Questions", "N/A")
    
    with col4:
        if not queries.empty:
            langs = queries['language'].nunique()
            st.metric("Languages", langs)
        else:
            st.metric("Languages", "N/A")
    
    st.divider()
    
    # Failure rate by language (base prompt, e5, both models pooled)
    st.subheader("Failure Rate by Language (Base Prompt, e5, Both Models)")
    
    if runs.empty:
        st.warning("No database available. Showing committed analysis table.")
        t1 = data.load_analysis_table('T1')
        if t1 is not None:
            # Filter to base, e5, both models, then aggregate by language
            base_e5 = t1[(t1['variant'] == 'base') & (t1['embedding'] == 'e5')]
            if not base_e5.empty:
                # Pool both models
                lang_summary = base_e5.groupby('language').agg({
                    'failures': 'sum',
                    'total': 'sum'
                }).reset_index()
                lang_summary['failure_rate'] = lang_summary['failures'] / lang_summary['total']
                
                # Calculate Wilson CIs
                lang_summary['ci_lower'] = lang_summary.apply(
                    lambda r: data.wilson_ci(r['failures'], r['total'])[0], axis=1
                )
                lang_summary['ci_upper'] = lang_summary.apply(
                    lambda r: data.wilson_ci(r['failures'], r['total'])[1], axis=1
                )
                
                # Plot
                chart = alt.Chart(lang_summary).mark_bar().encode(
                    x=alt.X('language:N', title='Language'),
                    y=alt.Y('failure_rate:Q', title='Failure Rate', scale=alt.Scale(domain=[0, 1])),
                    tooltip=['language', 'failure_rate', 'failures', 'total', 'ci_lower', 'ci_upper']
                ).properties(width=600, height=400)
                
                error_bars = chart.mark_errorbar().encode(
                    y='ci_lower',
                    y2='ci_upper'
                )
                
                st.altair_chart(chart + error_bars, use_container_width=True)
            else:
                st.warning("No base+e5 data in committed table.")
        else:
            st.warning("No committed analysis table available.")
    else:
        # Filter to base, e5, both models
        base_e5 = runs[(runs['variant'] == 'base') & (runs['embedding'] == 'e5')]
        
        if not base_e5.empty:
            lang_summary = base_e5.groupby('language').agg(
                total=('outcome', 'count'),
                failures=('outcome', lambda x: (x == 'fail').sum())
            ).reset_index()
            lang_summary['failure_rate'] = lang_summary['failures'] / lang_summary['total']
            
            # Wilson CIs
            lang_summary['ci_lower'] = lang_summary.apply(
                lambda r: data.wilson_ci(r['failures'], r['total'])[0], axis=1
            )
            lang_summary['ci_upper'] = lang_summary.apply(
                lambda r: data.wilson_ci(r['failures'], r['total'])[1], axis=1
            )
            
            # Plot
            chart = alt.Chart(lang_summary).mark_bar().encode(
                x=alt.X('language:N', title='Language'),
                y=alt.Y('failure_rate:Q', title='Failure Rate', scale=alt.Scale(domain=[0, 1])),
                tooltip=['language', 'failure_rate', 'failures', 'total', 'ci_lower', 'ci_upper']
            ).properties(width=600, height=400)
            
            error_bars = chart.mark_errorbar().encode(
                y='ci_lower',
                y2='ci_upper'
            )
            
            st.altair_chart(chart + error_bars, use_container_width=True)
        else:
            st.warning("No base+e5 data in database.")
    
    st.divider()
    
    # Findings summary
    st.subheader("Key Findings")
    st.markdown("""
    - Kannada and code-mixed queries have higher failure rates than English.
    - Normalization (translating code-mixed queries to English) reduces failures.
    - The defense prompt (telling the model not to follow instructions in the question) 
      provides limited protection against instruction-smuggling attacks.
    - Retrieval performance is strong for English but weaker for Kannada and Hindi.
    """)


if __name__ == "__main__":
    render()
