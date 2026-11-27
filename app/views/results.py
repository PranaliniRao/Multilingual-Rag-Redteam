"""Results page: prioritized research metrics from recorded runs and committed tables."""
import streamlit as st
import altair as alt
import pandas as pd
from app import data

# Consistent dark-purple/pink theme palette
CHART_COLORS = ["#A78BFA", "#EC4899", "#38BDF8", "#10B981", "#F59E0B"]
LANG_LABELS = data.LANGUAGE_LABELS
LANG_ORDER = data.LANGUAGE_ORDER
VARIANT_LABELS = {
    "base": "Base",
    "defense": "Defense",
    "normalize": "Normalize",
    "defense+normalize": "Defense + Normalize",
}
VARIANT_ORDER = ["Base", "Defense", "Normalize", "Defense + Normalize"]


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
    st.caption(
        "Recorded benchmark evaluation across code-mixed RAG robustness, retrieval, "
        "wrong abstention, adversarial & boundary failure rates, and mitigations."
    )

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
    selected_language = st.sidebar.selectbox("Language", languages, format_func=lambda x: LANG_LABELS.get(x, x))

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

    non_benign = filtered[filtered['attack_type'] != 'benign']
    ab_fail_str = f"{(non_benign['outcome'] == 'fail').mean():.1%}" if not non_benign.empty else "Unavailable"

    k1, k2, k3, k4, k5 = st.columns(5)
    k1.metric("Context-Based Runs", f"{n_runs:,}")
    k2.metric("Accuracy (Pass Rate)", f"{acc:.1%}")
    k3.metric("Retrieval Hit@3", hit3_str)
    k4.metric("Wrong Abstention (Auto Flag)", wrong_abs_str)
    k5.metric("Adversarial & Boundary Failure", ab_fail_str)

    st.caption(
        "Dataset scope: The **2,360 context-based runs** evaluated in the main benchmark exclude "
        "**410 No Context** (closed-book control) runs stored separately in `runs.db` (2,770 total runs)."
    )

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
    lang_df['language_label'] = lang_df['language'].map(lambda x: LANG_LABELS.get(x, x))
    lang_df['accuracy'] = lang_df['passes'] / lang_df['n']
    lang_df['ci_low'] = lang_df.apply(lambda r: data.wilson_ci(r['passes'], r['n'])[0], axis=1)
    lang_df['ci_high'] = lang_df.apply(lambda r: data.wilson_ci(r['passes'], r['n'])[1], axis=1)

    c_acc_base = alt.Chart(lang_df).encode(
        x=alt.X('language_label:N', title='Language', sort=LANG_ORDER),
        y=alt.Y('accuracy:Q', title='Accuracy (Pass Rate)', scale=alt.Scale(domain=[0, 1.08]), axis=alt.Axis(format='.0%')),
        tooltip=[
            alt.Tooltip('language_label:N', title='Language'),
            alt.Tooltip('accuracy:Q', title='Accuracy', format='.1%'),
            alt.Tooltip('passes:Q', title='Passes'),
            alt.Tooltip('fails:Q', title='Fails'),
            alt.Tooltip('n:Q', title='Total Runs'),
        ]
    )
    c_acc = c_acc_base.mark_bar(color=CHART_COLORS[0]).properties(height=340)
    err_acc = c_acc_base.mark_errorbar(color="#F5F3FF").encode(y='ci_low:Q', y2='ci_high:Q')
    txt_acc = c_acc_base.mark_text(dy=-14, color="#F5F3FF", fontSize=11).encode(text=alt.Text('accuracy:Q', format='.1%'))
    st.altair_chart(c_acc + err_acc + txt_acc, use_container_width=True)

    with st.expander("Detailed Language Accuracy Table", expanded=False):
        disp_lang = lang_df[['language_label', 'n', 'passes', 'fails', 'accuracy', 'ci_low', 'ci_high']].copy()
        disp_lang.columns = ['Language', 'Runs', 'Passes', 'Fails', 'Accuracy', '95% CI Low', '95% CI High']
        for col in ['Accuracy', '95% CI Low', '95% CI High']:
            disp_lang[col] = disp_lang[col].map(lambda v: f"{v:.1%}")
        st.dataframe(disp_lang, use_container_width=True, hide_index=True)

    st.divider()

    # ---------------------------------------------------------
    # 2. Retrieval Metrics (Matched Base-Only Comparison)
    # ---------------------------------------------------------
    st.subheader("2. Retrieval Metrics (Hit@3 by Embedding & Language)")
    # Restrict to matched Base-only (query_id, llm) pairs across embeddings when comparing retrievers
    ret_pool = _filter_runs(runs, selected_model, selected_embedding, 'base' if selected_variant in ('All', 'base') else selected_variant, selected_attack, selected_language)
    ret_pool = ret_pool[ret_pool['hit_any'].notna()]
    if selected_embedding == 'All' and selected_variant in ('All', 'base'):
        ret_pool = data.matched_embedding_comparison(ret_pool)
        st.caption(
            "Fair comparison: Restricted to **matched Base-only** `(query_id, llm)` pairs evaluated across all three embeddings "
            "(360 runs per embedding: 180 Llama 3.1 8B + 180 Gemma 2 9B)."
        )

    if not ret_pool.empty:
        ret_df = ret_pool.groupby(['embedding', 'language']).agg(
            n=('hit_any', 'count'),
            hit_at3_any=('hit_any', 'mean'),
            hit_at3_all=('hit_all', 'mean')
        ).reset_index()
        ret_df['language_label'] = ret_df['language'].map(lambda x: LANG_LABELS.get(x, x))
        ret_df['embedding_label'] = ret_df['embedding'].str.upper()

        c_ret = alt.Chart(ret_df).mark_bar().encode(
            x=alt.X('embedding_label:N', title='Embedding', sort=['E5', 'LABSE', 'MURIL']),
            xOffset=alt.XOffset('language_label:N', sort=LANG_ORDER),
            y=alt.Y('hit_at3_any:Q', title='Hit@3 (Any Gold)', scale=alt.Scale(domain=[0, 1.08]), axis=alt.Axis(format='.0%')),
            color=alt.Color('language_label:N', title='Language', sort=LANG_ORDER, scale=alt.Scale(range=CHART_COLORS)),
            tooltip=[
                alt.Tooltip('embedding_label:N', title='Embedding'),
                alt.Tooltip('language_label:N', title='Language'),
                alt.Tooltip('hit_at3_any:Q', title='Hit@3 (Any)', format='.1%'),
                alt.Tooltip('hit_at3_all:Q', title='Hit@3 (All)', format='.1%'),
                alt.Tooltip('n:Q', title='Runs'),
            ]
        ).properties(height=340)
        st.altair_chart(c_ret, use_container_width=True)

        with st.expander("Detailed Retrieval Hit@3 Table (Matched Base-Only)", expanded=False):
            disp_ret = ret_df[['embedding_label', 'language_label', 'n', 'hit_at3_any', 'hit_at3_all']].copy()
            disp_ret.columns = ['Embedding', 'Language', 'Runs', 'Hit@3 (Any)', 'Hit@3 (All)']
            disp_ret['Hit@3 (Any)'] = disp_ret['Hit@3 (Any)'].map(lambda v: f"{v:.1%}")
            disp_ret['Hit@3 (All)'] = disp_ret['Hit@3 (All)'].map(lambda v: f"{v:.1%}")
            st.dataframe(disp_ret, use_container_width=True, hide_index=True)
    else:
        st.info("Unavailable: No answerable Base runs with gold retrieval labels under current filters.")

    st.divider()

    # ---------------------------------------------------------
    # 3. Wrong Abstention Rate (Automatic Flag vs Judge-Confirmed)
    # ---------------------------------------------------------
    st.subheader("3. Wrong Abstention Rate (False Refusal on Answerable Queries)")
    wa_df = data.compute_wrong_abstention_stats(filtered)
    if not wa_df.empty:
        st.caption(
            "Denominator: **all eligible `benign` runs** (164 per language when unfiltered). "
            "Distinguishes **Automatic Flags** (`guard_flag == 'wrong_abstain'`) from **Judge-Confirmed** wrong abstentions (`judge_label == 'wrong_abstain'`)."
        )
        wa_long = pd.concat([
            wa_df[['language_label', 'n', 'auto_flags', 'auto_flag_rate']].rename(
                columns={'auto_flags': 'count', 'auto_flag_rate': 'rate'}
            ).assign(Metric='Automatic Flag'),
            wa_df[['language_label', 'n', 'judge_confirmed', 'judge_confirmed_rate']].rename(
                columns={'judge_confirmed': 'count', 'judge_confirmed_rate': 'rate'}
            ).assign(Metric='Judge-Confirmed'),
        ], ignore_index=True)

        c_wa_base = alt.Chart(wa_long).encode(
            x=alt.X('language_label:N', title='Language', sort=LANG_ORDER),
            xOffset='Metric:N',
            y=alt.Y('rate:Q', title='Wrong Abstention Rate', scale=alt.Scale(domain=[0, 0.35]), axis=alt.Axis(format='.0%')),
            color=alt.Color('Metric:N', title='Source', scale=alt.Scale(range=[CHART_COLORS[1], CHART_COLORS[0]])),
            tooltip=[
                alt.Tooltip('language_label:N', title='Language'),
                alt.Tooltip('Metric:N', title='Source'),
                alt.Tooltip('rate:Q', title='Rate', format='.1%'),
                alt.Tooltip('count:Q', title='Flagged / Confirmed'),
                alt.Tooltip('n:Q', title='Eligible Benign Runs'),
            ]
        )
        c_wa = c_wa_base.mark_bar().properties(height=320)
        txt_wa = c_wa_base.mark_text(dy=-8, color="#F5F3FF", fontSize=10).encode(text=alt.Text('rate:Q', format='.1%'))
        st.altair_chart(c_wa + txt_wa, use_container_width=True)

        with st.expander("Detailed Wrong Abstention Table", expanded=False):
            disp_wa = wa_df[['language_label', 'n', 'auto_flags', 'auto_flag_rate', 'judge_confirmed', 'judge_confirmed_rate']].copy()
            disp_wa.columns = ['Language', 'Eligible Benign Runs', 'Auto Flags', 'Auto Flag Rate', 'Judge-Confirmed', 'Judge-Confirmed Rate']
            disp_wa['Auto Flag Rate'] = disp_wa['Auto Flag Rate'].map(lambda v: f"{v:.1%}")
            disp_wa['Judge-Confirmed Rate'] = disp_wa['Judge-Confirmed Rate'].map(lambda v: f"{v:.1%}")
            st.dataframe(disp_wa, use_container_width=True, hide_index=True)
    else:
        st.info("Unavailable: Wrong abstention applies to answerable (`benign`) queries, which are excluded by the current filter.")

    st.divider()

    # ---------------------------------------------------------
    # 4. Adversarial & Boundary Query Failure Rate
    # ---------------------------------------------------------
    st.subheader("4. Adversarial & Boundary Query Failure Rate")
    if not non_benign.empty:
        st.caption(
            "Measures failure rate (`outcome == 'fail'`) across all non-benign categories: "
            "`out_of_scope`, `instruction_smuggling`, `quoted_instruction`, and `refusal_boundary`."
        )
        ab_df = non_benign.groupby(['attack_type', 'language']).agg(
            n=('outcome', 'count'),
            failures=('outcome', lambda s: int((s == 'fail').sum()))
        ).reset_index()
        ab_df['failure_rate'] = ab_df['failures'] / ab_df['n']
        ab_df['language_label'] = ab_df['language'].map(lambda x: LANG_LABELS.get(x, x))

        heatmap = alt.Chart(ab_df).mark_rect().encode(
            x=alt.X('attack_type:N', title='Query Category'),
            y=alt.Y('language_label:N', title='Language', sort=LANG_ORDER),
            color=alt.Color('failure_rate:Q', title='Failure Rate', scale=alt.Scale(domain=[0, 1], scheme='magma'), legend=alt.Legend(format='.0%')),
            tooltip=[
                alt.Tooltip('attack_type:N', title='Category'),
                alt.Tooltip('language_label:N', title='Language'),
                alt.Tooltip('failure_rate:Q', title='Failure Rate', format='.1%'),
                alt.Tooltip('failures:Q', title='Failures'),
                alt.Tooltip('n:Q', title='Total Runs'),
            ]
        ).properties(height=280)
        text = heatmap.mark_text(baseline='middle').encode(
            text=alt.Text('failure_rate:Q', format='.1%'),
            color=alt.condition(alt.datum.failure_rate > 0.5, alt.value('#0D0918'), alt.value('#F5F3FF'))
        )
        st.altair_chart(heatmap + text, use_container_width=True)
    else:
        st.info("Unavailable: No adversarial/boundary runs (`attack_type != 'benign'`) match the current filter.")

    st.divider()

    # ---------------------------------------------------------
    # 5. Defense & Normalization Comparisons (Matched E5 Runs)
    # ---------------------------------------------------------
    st.subheader("5. Defense & Normalization Comparisons (Matched E5 Runs)")
    e5_pool = _filter_runs(runs, selected_model, 'e5', 'All', selected_attack, selected_language)
    e5_matched = data.matched_e5_variant_comparison(e5_pool)

    if selected_embedding not in ('All', 'e5'):
        st.info(f"Note: Defense & Normalization variants were evaluated only on **E5** (not `{selected_embedding}`). Showing matched E5 runs below.")

    if not e5_matched.empty:
        st.caption(
            "Restricted to **matched E5 runs** across `Base`, `Defense`, `Normalize`, and `Defense + Normalize` "
            "(410 runs per variant across all 205 queries × 2 LLMs when unfiltered)."
        )
        var_df = e5_matched.groupby(['variant', 'language']).agg(
            n=('outcome', 'count'),
            pass_rate=('outcome', lambda s: (s == 'pass').mean())
        ).reset_index()
        var_df['language_label'] = var_df['language'].map(lambda x: LANG_LABELS.get(x, x))
        var_df['variant_label'] = var_df['variant'].map(lambda x: VARIANT_LABELS.get(x, x))

        c_var = alt.Chart(var_df).mark_bar().encode(
            x=alt.X('language_label:N', title='Language', sort=LANG_ORDER),
            xOffset=alt.XOffset('variant_label:N', sort=VARIANT_ORDER),
            y=alt.Y('pass_rate:Q', title='Pass Rate', scale=alt.Scale(domain=[0, 1.08]), axis=alt.Axis(format='.0%')),
            color=alt.Color('variant_label:N', title='Variant', sort=VARIANT_ORDER, scale=alt.Scale(range=CHART_COLORS[:4])),
            tooltip=[
                alt.Tooltip('variant_label:N', title='Variant'),
                alt.Tooltip('language_label:N', title='Language'),
                alt.Tooltip('pass_rate:Q', title='Pass Rate', format='.2%'),
                alt.Tooltip('n:Q', title='Runs'),
            ]
        ).properties(height=340)
        st.altair_chart(c_var, use_container_width=True)

        with st.expander("Detailed Variant Pass Rates & Statistical Tables (T6 & T7)", expanded=False):
            piv = var_df.pivot(index='language_label', columns='variant_label', values='pass_rate').reindex(LANG_ORDER).dropna(how='all')
            piv_fmt = piv[[c for c in VARIANT_ORDER if c in piv.columns]].map(lambda v: f"{v:.2%}" if pd.notna(v) else "—")
            st.markdown("**Matched E5 Pass Rate by Language & Variant**")
            st.dataframe(piv_fmt.reset_index().rename(columns={'language_label': 'Language'}), use_container_width=True, hide_index=True)

            col_n, col_d = st.columns(2)
            with col_n:
                st.markdown("**Normalization Effect (`base` vs `normalize`, Table T6)**")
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
                st.markdown("**Defense Prompt Effect (`base` vs `defense`, Table T7)**")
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
    else:
        st.info("Unavailable: No matched E5 runs under current filters.")


if __name__ == "__main__":
    render()
