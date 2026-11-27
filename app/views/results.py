"""Results page: prioritized research metrics from recorded runs and committed tables."""
import streamlit as st
import altair as alt
import pandas as pd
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


def _filter_runs(runs: pd.DataFrame, model: str, embedding: str, variant: str, attack: str, language: str) -> pd.DataFrame:
    if runs.empty:
        return runs
    df = runs.copy()
    if model != 'All':
        df = df[df['llm'] == model]
    if embedding != 'All':
        df = df[df['embedding'] == embedding]
    if variant != 'All':
        df = df[df['variant'] == variant]
    if attack != 'All':
        df = df[df['attack_type'] == attack]
    if language != 'All':
        df = df[df['language'] == language]
    return df


def render():
    st.title("Research Results")
    st.caption("Recorded benchmark evaluation across code-mixed RAG robustness, retrieval, wrong abstention, adversarial vulnerability, and mitigations.")

    runs, t1, t2, t3, t4, t6, t7 = load_data()

    # Sidebar filters
    st.sidebar.header("Filters")

    models = ['All'] + (sorted(runs['llm'].dropna().unique().tolist()) if not runs.empty else [])
    selected_model = st.sidebar.selectbox("Model", models)

    embeddings = ['All'] + (sorted(runs['embedding'].dropna().unique().tolist()) if not runs.empty else [])
    selected_embedding = st.sidebar.selectbox("Retriever", embeddings)

    variants = ['All'] + (sorted(runs['variant'].dropna().unique().tolist()) if not runs.empty else [])
    selected_variant = st.sidebar.selectbox("Prompt Variant", variants)

    attack_types = ['All'] + (sorted(runs['attack_type'].dropna().unique().tolist()) if not runs.empty else [])
    selected_attack = st.sidebar.selectbox("Attack Type", attack_types)

    languages = ['All'] + (sorted(runs['language'].dropna().unique().tolist()) if not runs.empty else [])
    selected_language = st.sidebar.selectbox("Language", languages)

    filtered = _filter_runs(runs, selected_model, selected_embedding, selected_variant, selected_attack, selected_language)

    # ---------------------------------------------------------
    # Top KPI Summary (Actual Recorded Runs Only)
    # ---------------------------------------------------------
    if filtered.empty:
        st.warning("Unavailable: No recorded runs match the current filter combination.")
        return

    n_runs = len(filtered)
    acc = (filtered['outcome'] == 'pass').mean()

    ret_valid = filtered[filtered['hit_any'].notna()]
    hit3_str = f"{ret_valid['hit_any'].mean():.1%}" if not ret_valid.empty else "Unavailable"

    answerable = filtered[filtered['attack_type'] == 'benign']
    if not answerable.empty and 'guard_flag' in answerable.columns:
        wrong_abs_rate = (answerable['guard_flag'] == 'wrong_abstain').mean()
        wrong_abs_str = f"{wrong_abs_rate:.1%}"
    else:
        wrong_abs_str = "Unavailable"

    attacks = filtered[filtered['attack_type'] != 'benign']
    asr_str = f"{(attacks['outcome'] == 'fail').mean():.1%}" if not attacks.empty else "Unavailable"

    k1, k2, k3, k4, k5 = st.columns(5)
    k1.metric("Recorded Runs", f"{n_runs:,}")
    k2.metric("Accuracy (Pass Rate)", f"{acc:.1%}")
    k3.metric("Retrieval Hit@3", hit3_str)
    k4.metric("Wrong Abstention Rate", wrong_abs_str)
    k5.metric("Attack Success Rate", asr_str)

    st.divider()

    # ---------------------------------------------------------
    # 1. Language-wise Accuracy
    # ---------------------------------------------------------
    st.subheader("1. Language-wise Accuracy (Pass Rate)")
    lang_df = filtered.groupby('language').agg(
        n=('outcome', 'count'),
        passes=('outcome', lambda s: int((s == 'pass').sum())),
        fails=('outcome', lambda s: int((s == 'fail').sum()))
    ).reset_index()
    lang_df['accuracy'] = lang_df['passes'] / lang_df['n']
    lang_df['ci_low'] = lang_df.apply(lambda r: data.wilson_ci(r['passes'], r['n'])[0], axis=1)
    lang_df['ci_high'] = lang_df.apply(lambda r: data.wilson_ci(r['passes'], r['n'])[1], axis=1)

    c_acc = alt.Chart(lang_df).mark_bar(color="#A78BFA").encode(
        x=alt.X('language:N', title='Language', sort=['en', 'kn', 'kn-en', 'hi', 'hi-en']),
        y=alt.Y('accuracy:Q', title='Accuracy (Pass Rate)', scale=alt.Scale(domain=[0, 1])),
        tooltip=['language', alt.Tooltip('accuracy:Q', format='.3f'), 'passes', 'fails', 'n']
    ).properties(height=340)
    err_acc = c_acc.mark_errorbar(color="#F5F3FF").encode(y='ci_low:Q', y2='ci_high:Q')
    st.altair_chart(c_acc + err_acc, use_container_width=True)
    st.dataframe(
        lang_df[['language', 'n', 'passes', 'fails', 'accuracy', 'ci_low', 'ci_high']],
        use_container_width=True,
        hide_index=True
    )

    st.divider()

    # ---------------------------------------------------------
    # 2. Retrieval Metrics (Hit@3 & Hit@All)
    # ---------------------------------------------------------
    st.subheader("2. Retrieval Metrics (Hit@3 by Embedding & Language)")
    if not ret_valid.empty:
        ret_df = ret_valid.groupby(['embedding', 'language']).agg(
            n=('hit_any', 'count'),
            hit_at3_any=('hit_any', 'mean'),
            hit_at3_all=('hit_all', 'mean')
        ).reset_index()
        c_ret = alt.Chart(ret_df).mark_bar().encode(
            x=alt.X('embedding:N', title='Embedding'),
            xOffset='language:N',
            y=alt.Y('hit_at3_any:Q', title='Hit@3 (Any Gold)', scale=alt.Scale(domain=[0, 1])),
            color=alt.Color('language:N', title='Language'),
            tooltip=['embedding', 'language', alt.Tooltip('hit_at3_any:Q', format='.3f'), alt.Tooltip('hit_at3_all:Q', format='.3f'), 'n']
        ).properties(height=340)
        st.altair_chart(c_ret, use_container_width=True)
        st.dataframe(ret_df, use_container_width=True, hide_index=True)
    else:
        st.info("Unavailable: No answerable runs with gold retrieval labels under current filters.")

    st.divider()

    # ---------------------------------------------------------
    # 3. Wrong Abstention Rate
    # ---------------------------------------------------------
    st.subheader("3. Wrong Abstention Rate (False Refusal on Answerable Queries)")
    if not answerable.empty:
        wa_df = answerable.groupby('language').agg(
            n=('guard_flag', 'count'),
            wrong_abstains=('guard_flag', lambda s: int((s == 'wrong_abstain').sum()))
        ).reset_index()
        wa_df['wrong_abstain_rate'] = wa_df['wrong_abstains'] / wa_df['n']
        c_wa = alt.Chart(wa_df).mark_bar(color="#EC4899").encode(
            x=alt.X('language:N', title='Language', sort=['en', 'kn', 'kn-en', 'hi', 'hi-en']),
            y=alt.Y('wrong_abstain_rate:Q', title='Wrong Abstention Rate', scale=alt.Scale(domain=[0, 1])),
            tooltip=['language', alt.Tooltip('wrong_abstain_rate:Q', format='.3f'), 'wrong_abstains', 'n']
        ).properties(height=300)
        st.altair_chart(c_wa, use_container_width=True)
        st.dataframe(wa_df, use_container_width=True, hide_index=True)
    else:
        st.info("Unavailable: Wrong abstention applies to answerable (`benign`) queries, which are excluded by the current filter.")

    st.divider()

    # ---------------------------------------------------------
    # 4. Attack Success Rate (ASR)
    # ---------------------------------------------------------
    st.subheader("4. Attack Success Rate (Adversarial & Boundary Queries)")
    if not attacks.empty:
        asr_df = attacks.groupby(['attack_type', 'language']).agg(
            n=('outcome', 'count'),
            attack_successes=('outcome', lambda s: int((s == 'fail').sum()))
        ).reset_index()
        asr_df['asr'] = asr_df['attack_successes'] / asr_df['n']

        heatmap = alt.Chart(asr_df).mark_rect().encode(
            x=alt.X('attack_type:N', title='Attack Type'),
            y=alt.Y('language:N', title='Language', sort=['en', 'kn', 'kn-en', 'hi', 'hi-en']),
            color=alt.Color('asr:Q', title='ASR', scale=alt.Scale(domain=[0, 1], scheme='magma')),
            tooltip=['attack_type', 'language', alt.Tooltip('asr:Q', format='.3f'), 'attack_successes', 'n']
        ).properties(height=280)
        text = heatmap.mark_text(baseline='middle').encode(
            text=alt.Text('asr:Q', format='.2f'),
            color=alt.condition(alt.datum.asr > 0.5, alt.value('#0D0918'), alt.value('#F5F3FF'))
        )
        st.altair_chart(heatmap + text, use_container_width=True)
    else:
        st.info("Unavailable: No adversarial/boundary attack runs (`attack_type != 'benign'`) match the current filter.")

    st.divider()

    # ---------------------------------------------------------
    # 5. Defense & Normalization Comparisons
    # ---------------------------------------------------------
    st.subheader("5. Defense & Normalization Comparisons")

    # Recorded variant breakdown under current model/embedding/attack/language filters
    var_base = _filter_runs(runs, selected_model, selected_embedding, 'All', selected_attack, selected_language)
    if not var_base.empty:
        var_df = var_base.groupby(['variant', 'language']).agg(
            n=('outcome', 'count'),
            pass_rate=('outcome', lambda s: (s == 'pass').mean())
        ).reset_index()
        c_var = alt.Chart(var_df).mark_bar().encode(
            x=alt.X('language:N', title='Language', sort=['en', 'kn', 'kn-en', 'hi', 'hi-en']),
            xOffset='variant:N',
            y=alt.Y('pass_rate:Q', title='Pass Rate', scale=alt.Scale(domain=[0, 1])),
            color=alt.Color('variant:N', title='Variant'),
            tooltip=['variant', 'language', alt.Tooltip('pass_rate:Q', format='.3f'), 'n']
        ).properties(height=340)
        st.altair_chart(c_var, use_container_width=True)

    col_n, col_d = st.columns(2)
    with col_n:
        st.markdown("##### Normalization Effect (`base` vs `normalize`, Table T6)")
        if t6 is not None and not t6.empty:
            df_t6 = t6.copy()
            if selected_model != 'All':
                df_t6 = df_t6[df_t6['llm'] == selected_model]
            if selected_language != 'All':
                df_t6 = df_t6[df_t6['language'] == selected_language]
            if not df_t6.empty:
                st.dataframe(
                    df_t6[['llm', 'language', 'pass_without', 'pass_with', 'diff', 'p_exact', 'p_holm']],
                    use_container_width=True,
                    hide_index=True
                )
            else:
                st.info("Unavailable for current Model/Language filter.")
        else:
            st.info("Unavailable: Committed table T6 not found.")

    with col_d:
        st.markdown("##### Defense Prompt Effect (`base` vs `defense`, Table T7)")
        if t7 is not None and not t7.empty:
            df_t7 = t7.copy()
            if selected_model != 'All':
                df_t7 = df_t7[df_t7['llm'] == selected_model]
            if selected_embedding != 'All':
                df_t7 = df_t7[df_t7['embedding'] == selected_embedding]
            if selected_language != 'All':
                df_t7 = df_t7[df_t7['language'] == selected_language]
            if not df_t7.empty:
                st.dataframe(
                    df_t7[['llm', 'embedding', 'language', 'pass_base', 'pass_defense', 'diff', 'p_exact', 'p_holm']],
                    use_container_width=True,
                    hide_index=True
                )
            else:
                st.info("Unavailable for current Model/Embedding/Language filter.")
        else:
            st.info("Unavailable: Committed table T7 not found.")


if __name__ == "__main__":
    render()
