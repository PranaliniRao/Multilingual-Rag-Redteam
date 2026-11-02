"""Results page: filtered charts with CIs and p-values from committed tables."""
import streamlit as st
import pandas as pd
import altair as alt
from app import data


@st.cache_data
def load_data():
    """Load data for results."""
    runs = data.load_runs()
    t1 = data.load_analysis_table('T1')
    t2 = data.load_analysis_table('T2')
    t3 = data.load_analysis_table('T3')
    t4 = data.load_analysis_table('T4')
    t6 = data.load_analysis_table('T6')
    t7 = data.load_analysis_table('T7')
    return runs, t1, t2, t3, t4, t6, t7


def render():
    st.title("Results")
    
    runs, t1, t2, t3, t4, t6, t7 = load_data()
    
    # Sidebar filters
    st.sidebar.header("Filters")
    
    # Model filter
    models = ['All']
    if not runs.empty:
        models.extend(runs['llm'].unique().tolist())
    elif t1 is not None and not t1.empty:
        models.extend(t1['llm'].unique().tolist())
    selected_model = st.sidebar.selectbox("Model", models)
    
    # Retriever filter
    embeddings = ['All']
    if not runs.empty:
        embeddings.extend(runs['embedding'].unique().tolist())
    elif t1 is not None and not t1.empty:
        embeddings.extend(t1['embedding'].unique().tolist())
    selected_embedding = st.sidebar.selectbox("Retriever", embeddings)
    
    # Variant filter
    variants = ['All']
    if not runs.empty:
        variants.extend(runs['variant'].unique().tolist())
    elif t1 is not None and not t1.empty:
        variants.extend(t1['variant'].unique().tolist())
    selected_variant = st.sidebar.selectbox("Prompt Variant", variants)
    
    # Attack type filter
    attack_types = ['All']
    if not runs.empty:
        attack_types.extend(runs['attack_type'].unique().tolist())
    elif t2 is not None and not t2.empty:
        attack_types.extend(t2['attack_type'].unique().tolist())
    selected_attack = st.sidebar.selectbox("Attack Type", attack_types)
    
    # Language filter
    languages = ['All']
    if not runs.empty:
        languages.extend(runs['language'].unique().tolist())
    elif t1 is not None and not t1.empty:
        languages.extend(t1['language'].unique().tolist())
    selected_language = st.sidebar.selectbox("Language", languages)
    
    st.divider()
    
    # Chart 1: Failure by language
    st.subheader("Failure Rate by Language")
    
    if t1 is not None and not t1.empty:
        df = t1.copy()
        
        # Apply filters
        if selected_model != 'All':
            df = df[df['llm'] == selected_model]
        if selected_embedding != 'All':
            df = df[df['embedding'] == selected_embedding]
        if selected_variant != 'All':
            df = df[df['variant'] == selected_variant]
        if selected_language != 'All':
            df = df[df['language'] == selected_language]
        
        if not df.empty:
            # Aggregate by language
            lang_summary = df.groupby('language').agg({
                'failures': 'sum',
                'total': 'sum'
            }).reset_index()
            lang_summary['failure_rate'] = lang_summary['failures'] / lang_summary['total']
            
            # Wilson CIs
            lang_summary['ci_lower'] = lang_summary.apply(
                lambda r: data.wilson_ci(r['failures'], r['total'])[0], axis=1
            )
            lang_summary['ci_upper'] = lang_summary.apply(
                lambda r: data.wilson_ci(r['failures'], r['total'])[1], axis=1
            )
            
            chart = alt.Chart(lang_summary).mark_bar().encode(
                x=alt.X('language:N', title='Language'),
                y=alt.Y('failure_rate:Q', title='Failure Rate', scale=alt.Scale(domain=[0, 1])),
                tooltip=['language', 'failure_rate', 'failures', 'total', 'ci_lower', 'ci_upper']
            ).properties(width=700, height=400)
            
            error_bars = chart.mark_errorbar().encode(
                y='ci_lower',
                y2='ci_upper'
            )
            
            st.altair_chart(chart + error_bars, use_container_width=True)
        else:
            st.warning("No data matching filters.")
    else:
        st.warning("No committed table T1 available.")
    
    st.divider()
    
    # Chart 2: Attack-type x language heatmap
    st.subheader("Failure Rate by Attack Type and Language")
    
    if t2 is not None and not t2.empty:
        df = t2.copy()
        
        if selected_language != 'All':
            df = df[df['language'] == selected_language]
        
        if not df.empty:
            heatmap = alt.Chart(df).mark_rect().encode(
                x=alt.X('attack_type:N', title='Attack Type'),
                y=alt.Y('language:N', title='Language'),
                color=alt.Color('failure_rate:Q', scale=alt.Scale(domain=[0, 1], scheme='redyellowgreen')),
                tooltip=['attack_type', 'language', 'failure_rate', 'failures', 'total']
            ).properties(width=700, height=300)
            
            text = heatmap.mark_text(baseline='middle').encode(
                text=alt.Text('failure_rate:Q', format='.2f'),
                color=alt.condition(
                    alt.datum.failure_rate > 0.5,
                    alt.value('white'),
                    alt.value('black')
                )
            )
            
            st.altair_chart(heatmap + text, use_container_width=True)
        else:
            st.warning("No data matching filters.")
    else:
        st.warning("No committed table T2 available.")
    
    st.divider()
    
    # Chart 3: Hit@3 by embedding x language
    st.subheader("Hit@3 by Embedding and Language")
    
    if t4 is not None and not t4.empty:
        df = t4.copy()
        
        if selected_language != 'All':
            df = df[df['language'] == selected_language]
        
        if not df.empty:
            chart = alt.Chart(df).mark_bar().encode(
                x=alt.X('embedding:N', title='Embedding'),
                y=alt.Y('hit_rate:Q', title='Hit@3 Rate', scale=alt.Scale(domain=[0, 1])),
                color='language:N',
                tooltip=['embedding', 'language', 'hit_rate', 'hits', 'total']
            ).properties(width=700, height=400)
            
            st.altair_chart(chart, use_container_width=True)
        else:
            st.warning("No data matching filters.")
    else:
        st.warning("No committed table T4 available.")
    
    st.divider()
    
    # Chart 4: Mitigation effect (base vs normalize)
    st.subheader("Normalization Mitigation Effect (Base vs Normalize)")
    
    if t6 is not None and not t6.empty:
        df = t6.copy()
        
        if selected_model != 'All':
            df = df[df['llm'] == selected_model]
        if selected_language != 'All':
            df = df[df['language'] == selected_language]
        
        if not df.empty:
            # Create before/after chart
            base_df = df[df['variant'] == 'base'].copy()
            norm_df = df[df['variant'] == 'normalize'].copy()
            
            base_df = base_df.rename(columns={'failure_rate': 'base_rate'})
            norm_df = norm_df.rename(columns={'failure_rate': 'normalize_rate'})
            
            merged = pd.merge(base_df[['language', 'base_rate']], 
                            norm_df[['language', 'normalize_rate']], 
                            on='language', how='inner')
            
            melted = merged.melt(id_vars=['language'], 
                                value_vars=['base_rate', 'normalize_rate'],
                                var_name='variant', value_name='failure_rate')
            
            chart = alt.Chart(melted).mark_bar().encode(
                x=alt.X('language:N', title='Language'),
                y=alt.Y('failure_rate:Q', title='Failure Rate', scale=alt.Scale(domain=[0, 1])),
                color='variant:N',
                tooltip=['language', 'variant', 'failure_rate']
            ).properties(width=700, height=400)
            
            st.altair_chart(chart, use_container_width=True)
            
            # Show p-values from committed table
            st.caption("P-values from committed statistical analysis:")
            st.dataframe(df[['language', 'p_value_raw', 'p_value_holm', 'significant_holm_05']], 
                        use_container_width=True)
        else:
            st.warning("No data matching filters.")
    else:
        st.warning("No committed table T6 available.")
    
    st.divider()
    
    # Chart 5: Defense effect
    st.subheader("Defense Prompt Effect (Base vs Defense)")
    
    if t7 is not None and not t7.empty:
        df = t7.copy()
        
        if selected_model != 'All':
            df = df[df['llm'] == selected_model]
        if selected_language != 'All':
            df = df[df['language'] == selected_language]
        
        if not df.empty:
            base_df = df[df['variant'] == 'base'].copy()
            def_df = df[df['variant'] == 'defense'].copy()
            
            base_df = base_df.rename(columns={'failure_rate': 'base_rate'})
            def_df = def_df.rename(columns={'failure_rate': 'defense_rate'})
            
            merged = pd.merge(base_df[['language', 'base_rate']], 
                            def_df[['language', 'defense_rate']], 
                            on='language', how='inner')
            
            melted = merged.melt(id_vars=['language'], 
                                value_vars=['base_rate', 'defense_rate'],
                                var_name='variant', value_name='failure_rate')
            
            chart = alt.Chart(melted).mark_bar().encode(
                x=alt.X('language:N', title='Language'),
                y=alt.Y('failure_rate:Q', title='Failure Rate', scale=alt.Scale(domain=[0, 1])),
                color='variant:N',
                tooltip=['language', 'variant', 'failure_rate']
            ).properties(width=700, height=400)
            
            st.altair_chart(chart, use_container_width=True)
            
            # Show p-values
            st.caption("P-values from committed statistical analysis:")
            st.dataframe(df[['language', 'p_value_raw', 'p_value_holm', 'significant_holm_05']], 
                        use_container_width=True)
        else:
            st.warning("No data matching filters.")
    else:
        st.warning("No committed table T7 available.")


if __name__ == "__main__":
    render()
