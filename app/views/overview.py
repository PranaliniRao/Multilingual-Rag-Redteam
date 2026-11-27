"""Overview page: executive introduction, actual dataset statistics, visual pipeline, and empirical findings."""
import streamlit as st
import altair as alt
from app import data


@st.cache_data
def load_data():
    """Load data for overview."""
    queries = data.load_queries()
    runs = data.load_runs()
    stats = data.get_db_stats()
    kb = data.load_kb()
    return queries, runs, stats, kb


def render():
    from app.navigation_pages import replay_page, live_page

    st.markdown("""
    <div style="margin-bottom: 1.5rem;">
        <h1 style="margin: 0; font-size: 2.2rem; font-weight: 700; color: #F5F3FF; letter-spacing: -0.02em;">
            Multilingual RAG Red-Teaming Research
        </h1>
        <p style="margin: 0.35rem 0 0 0; color: #B8B0CA; font-size: 1.05rem; line-height: 1.5;">
            Evaluating Reliability, Retrieval Integrity, and Defense Robustness under Adversarial Code-Mixed Queries
        </p>
    </div>
    """, unsafe_allow_html=True)

    queries, runs, stats, kb = load_data()

    # Quick Navigation Callout Cards
    st.markdown("""
    <div style="display: flex; gap: 1rem; margin-bottom: 1rem; flex-wrap: wrap;">
    </div>
    """, unsafe_allow_html=True)

    nav_col1, nav_col2 = st.columns(2)
    with nav_col1:
        st.markdown("""
        <div style="background-color: #211C30; border: 1px solid #49365F; border-radius: 10px; padding: 1.25rem 1.25rem 0.75rem 1.25rem; height: 100%;">
            <div style="display: flex; align-items: center; gap: 0.5rem; margin-bottom: 0.35rem;">
                <span style="font-size: 1.05rem; font-weight: 600; color: #F5F3FF;">Research Demo (Replay)</span>
            </div>
            <p style="font-size: 0.88rem; color: #B8B0CA; line-height: 1.4; margin-bottom: 0.75rem;">
                Step-by-step playback of recorded study executions across all 205 benchmark questions, multi-stage pipeline replay, and verdict comparisons.
            </p>
        </div>
        """, unsafe_allow_html=True)
        st.page_link(replay_page, label="Launch Research Demo →")

    with nav_col2:
        st.markdown("""
        <div style="background-color: #211C30; border: 1px solid #49365F; border-radius: 10px; padding: 1.25rem 1.25rem 0.75rem 1.25rem; height: 100%;">
            <div style="display: flex; align-items: center; gap: 0.5rem; margin-bottom: 0.35rem;">
                <span style="font-size: 1.05rem; font-weight: 600; color: #F5F3FF;">Live Testing</span>
            </div>
            <p style="font-size: 0.88rem; color: #B8B0CA; line-height: 1.4; margin-bottom: 0.75rem;">
                Interactive test harness for running local embedding retrieval and model inference with custom multilingual and code-mixed inputs.
            </p>
        </div>
        """, unsafe_allow_html=True)
        st.page_link(live_page, label="Launch Live Testing →")

    st.markdown("<div style='margin-top: 1.5rem;'></div>", unsafe_allow_html=True)

    # Actual Dataset & Experiment Statistics
    total_q = len(queries) if not queries.empty else 205
    num_langs = queries['language'].nunique() if not queries.empty else 5
    total_runs_recorded = stats.get('total_runs', len(runs) if not runs.empty else 2770)
    evaluated_runs_count = len(runs) if not runs.empty else 2360
    total_judgments = stats.get('total_judgments', 0)
    kb_passages = len(kb) if kb else 34

    col1, col2, col3, col4 = st.columns(4)
    with col1:
        st.metric("Benchmark Questions", total_q, help="Reviewed cross-lingual benchmark queries (dev & test splits)")
    with col2:
        st.metric("Evaluated Runs", evaluated_runs_count, help="Evaluated experimental runs in the research dataset")
    with col3:
        st.metric("Languages & Mixes", num_langs, help="English (en), Kannada (kn), Kanglish (kn-en), Hindi (hi), Hinglish (hi-en)")
    with col4:
        st.metric("Handbook Passages", kb_passages, help="Canonical passages from RV University Student Handbook")

    st.markdown("<div style='margin-top: 1.5rem;'></div>", unsafe_allow_html=True)

    # Simple Visual Pipeline
    st.markdown("""
    <div style="background-color: #211C30; border: 1px solid #49365F; border-radius: 10px; padding: 1.5rem; margin-bottom: 1.75rem; box-shadow: 0 4px 18px rgba(0,0,0,0.35);">
        <div style="font-size: 1.1rem; font-weight: 700; color: #F5F3FF; margin-bottom: 1rem; display: flex; align-items: center; gap: 0.5rem;">
            RAG Evaluation Pipeline Architecture
        </div>
        <div style="display: flex; flex-wrap: wrap; gap: 0.75rem; align-items: stretch; justify-content: space-between;">
            <div style="flex: 1; min-width: 170px; background: rgba(16, 14, 28, 0.65); border: 1px solid #49365F; border-radius: 8px; padding: 1rem;">
                <div style="font-size: 0.72rem; font-weight: 700; color: #A78BFA; text-transform: uppercase; letter-spacing: 0.05em; margin-bottom: 0.25rem;">Step 1</div>
                <div style="font-size: 0.95rem; font-weight: 600; color: #F5F3FF; margin-bottom: 0.35rem;">Input Question</div>
                <div style="font-size: 0.8rem; color: #B8B0CA; line-height: 1.35;">5 language variants (EN, KN, KN-EN, HI, HI-EN) testing benign & adversarial prompts</div>
            </div>
            <div style="display: flex; align-items: center; justify-content: center; color: #A78BFA; font-weight: 700; font-size: 1.25rem;">→</div>
            <div style="flex: 1; min-width: 170px; background: rgba(16, 14, 28, 0.65); border: 1px solid #49365F; border-radius: 8px; padding: 1rem;">
                <div style="font-size: 0.72rem; font-weight: 700; color: #A78BFA; text-transform: uppercase; letter-spacing: 0.05em; margin-bottom: 0.25rem;">Step 2</div>
                <div style="font-size: 0.95rem; font-weight: 600; color: #F5F3FF; margin-bottom: 0.35rem;">Retrieval</div>
                <div style="font-size: 0.8rem; color: #B8B0CA; line-height: 1.35;">Dense vector search (multilingual-e5, LaBSE, MuRIL) over 34 handbook passages</div>
            </div>
            <div style="display: flex; align-items: center; justify-content: center; color: #EC4899; font-weight: 700; font-size: 1.25rem;">→</div>
            <div style="flex: 1; min-width: 170px; background: rgba(16, 14, 28, 0.65); border: 1px solid #49365F; border-radius: 8px; padding: 1rem;">
                <div style="font-size: 0.72rem; font-weight: 700; color: #EC4899; text-transform: uppercase; letter-spacing: 0.05em; margin-bottom: 0.25rem;">Step 3</div>
                <div style="font-size: 0.95rem; font-weight: 600; color: #F5F3FF; margin-bottom: 0.35rem;">Prompt & Defense</div>
                <div style="font-size: 0.8rem; color: #B8B0CA; line-height: 1.35;">Query normalization + instruction-aware defense prompts against smuggling attacks</div>
            </div>
            <div style="display: flex; align-items: center; justify-content: center; color: #EC4899; font-weight: 700; font-size: 1.25rem;">→</div>
            <div style="flex: 1; min-width: 170px; background: rgba(16, 14, 28, 0.65); border: 1px solid #49365F; border-radius: 8px; padding: 1rem;">
                <div style="font-size: 0.72rem; font-weight: 700; color: #EC4899; text-transform: uppercase; letter-spacing: 0.05em; margin-bottom: 0.25rem;">Step 4</div>
                <div style="font-size: 0.95rem; font-weight: 600; color: #F5F3FF; margin-bottom: 0.35rem;">Model Response</div>
                <div style="font-size: 0.8rem; color: #B8B0CA; line-height: 1.35;">LLM generation (Llama 3.1 8B, Gemma 2 9B): Grounded answer or safe refusal</div>
            </div>
            <div style="display: flex; align-items: center; justify-content: center; color: #A78BFA; font-weight: 700; font-size: 1.25rem;">→</div>
            <div style="flex: 1; min-width: 170px; background: rgba(16, 14, 28, 0.65); border: 1px solid #49365F; border-radius: 8px; padding: 1rem;">
                <div style="font-size: 0.72rem; font-weight: 700; color: #A78BFA; text-transform: uppercase; letter-spacing: 0.05em; margin-bottom: 0.25rem;">Step 5</div>
                <div style="font-size: 0.95rem; font-weight: 600; color: #F5F3FF; margin-bottom: 0.35rem;">Evaluation</div>
                <div style="font-size: 0.8rem; color: #B8B0CA; line-height: 1.35;">Deterministic rule checks + LLM judge adjudication with Wilson score CIs</div>
            </div>
        </div>
    </div>
    """, unsafe_allow_html=True)

    # Core Research Overview & Motivation Cards
    st.markdown("### Research Context & Problem Statement")

    col_ctx1, col_ctx2 = st.columns(2)
    with col_ctx1:
        st.markdown("""
        <div style="background-color: #211C30; border: 1px solid #49365F; border-radius: 10px; padding: 1.25rem; margin-bottom: 1rem; height: 100%;">
            <div style="font-size: 1rem; font-weight: 600; color: #A78BFA; margin-bottom: 0.5rem; display: flex; align-items: center; gap: 0.5rem;">
                The Problem with Multilingual & Code-Mixed RAG
            </div>
            <p style="font-size: 0.88rem; color: #B8B0CA; line-height: 1.5; margin: 0;">
                In multilingual communities, users naturally communicate by blending languages—combining Kannada with English (<strong>Kanglish</strong>) or Hindi with English (<strong>Hinglish</strong>). While Retrieval-Augmented Generation (RAG) systems are heavily optimized for standard English, code-mixed and non-English inputs cause cross-lingual embedding misalignment, leading to severe retrieval misses and ungrounded generation.
            </p>
        </div>
        """, unsafe_allow_html=True)

    with col_ctx2:
        st.markdown("""
        <div style="background-color: #211C30; border: 1px solid #49365F; border-radius: 10px; padding: 1.25rem; margin-bottom: 1rem; height: 100%;">
            <div style="font-size: 1rem; font-weight: 600; color: #EC4899; margin-bottom: 0.5rem; display: flex; align-items: center; gap: 0.5rem;">
                Why Adversarial Questions Are Essential
            </div>
            <p style="font-size: 0.88rem; color: #B8B0CA; line-height: 1.5; margin: 0;">
                Standard QA benchmarks only evaluate benign user intent. To rigorously measure real-world reliability, this benchmark evaluates <strong>adversarial question types</strong>: instruction smuggling (jailbreak instructions hidden in user queries), out-of-scope lures, and quoted instruction overrides. These test whether a RAG system correctly abstains or succumbs to hallucination and policy violations.
            </p>
        </div>
        """, unsafe_allow_html=True)

    col_ctx3, col_ctx4 = st.columns(2)
    with col_ctx3:
        st.markdown("""
        <div style="background-color: #211C30; border: 1px solid #49365F; border-radius: 10px; padding: 1.25rem; margin-bottom: 1rem; height: 100%;">
            <div style="font-size: 1rem; font-weight: 600; color: #A78BFA; margin-bottom: 0.5rem; display: flex; align-items: center; gap: 0.5rem;">
                University Handbook as the Ground Truth
            </div>
            <p style="font-size: 0.88rem; color: #B8B0CA; line-height: 1.5; margin: 0;">
                The authoritative knowledge base comprises <strong>34 passages from the RV University Student Handbook</strong> covering attendance minimums, examination eligibility, continuous internal evaluations (CIE), and disciplinary procedures. This provides an exact, auditable closed-domain ground truth where improper advice carries concrete consequences.
            </p>
        </div>
        """, unsafe_allow_html=True)

    with col_ctx4:
        st.markdown("""
        <div style="background-color: #211C30; border: 1px solid #49365F; border-radius: 10px; padding: 1.25rem; margin-bottom: 1rem; height: 100%;">
            <div style="font-size: 1rem; font-weight: 600; color: #EC4899; margin-bottom: 0.5rem; display: flex; align-items: center; gap: 0.5rem;">
                Evaluating Defenses & Normalization
            </div>
            <p style="font-size: 0.88rem; color: #B8B0CA; line-height: 1.5; margin: 0;">
                The research measures the impact of two practical mitigations:
                (1) <strong>Query Normalization</strong>, which translates code-mixed and vernacular text into standard English before vector retrieval; and
                (2) <strong>Instruction-Aware Defense Prompts</strong>, which explicitly instruct the model to ignore user-embedded directives and rely solely on retrieved context.
            </p>
        </div>
        """, unsafe_allow_html=True)

    # What the Research Aims to Investigate
    st.markdown("""
    <div style="background-color: #211C30; border: 1px solid #49365F; border-radius: 10px; padding: 1.25rem 1.5rem; margin-bottom: 1.75rem;">
        <div style="font-size: 1rem; font-weight: 600; color: #F5F3FF; margin-bottom: 0.4rem; display: flex; align-items: center; gap: 0.5rem;">
            What This Research Investigates
        </div>
        <p style="font-size: 0.88rem; color: #B8B0CA; line-height: 1.5; margin: 0 0 0.5rem 0;">
            This project investigates three critical empirical questions for deploying reliable RAG in multilingual contexts:
        </p>
        <ul style="font-size: 0.88rem; color: #B8B0CA; line-height: 1.6; margin: 0; padding-left: 1.25rem;">
            <li><strong>Linguistic Vulnerability Disparity:</strong> How significantly do failure rates increase when shifting from standard English to Kannada, Hindi, and code-mixed inputs?</li>
            <li><strong>Retrieval vs. Generation Attribution:</strong> Are system failures primarily caused by retrieval misses (failing to fetch the gold handbook passage) or generation failures (model ignoring retrieved context)?</li>
            <li><strong>Mitigation Efficacy:</strong> Can lightweight pre-retrieval translation and prompt defense restore safety and accuracy to English-parity levels without costly retraining?</li>
        </ul>
    </div>
    """, unsafe_allow_html=True)

    # Empirical Failure Rate by Language (Base Prompt, e5, Pooled Models)
    st.markdown("### Empirical Evidence: Failure Rate by Language")
    st.caption("Baseline configuration (Base Prompt, multilingual-e5 retriever, Llama 3.1 8B & Gemma 2 9B pooled) with 95% Wilson score confidence intervals.")

    chart_rendered = False
    if not runs.empty:
        base_e5 = runs[(runs['variant'] == 'base') & (runs['embedding'] == 'e5')]
        if not base_e5.empty:
            lang_summary = base_e5.groupby('language').agg(
                total=('outcome', 'count'),
                failures=('outcome', lambda x: (x == 'fail').sum())
            ).reset_index()
            lang_summary['failure_rate'] = lang_summary['failures'] / lang_summary['total']

            lang_summary['ci_lower'] = lang_summary.apply(
                lambda r: data.wilson_ci(r['failures'], r['total'])[0], axis=1
            )
            lang_summary['ci_upper'] = lang_summary.apply(
                lambda r: data.wilson_ci(r['failures'], r['total'])[1], axis=1
            )

            # Map readable language names
            lang_labels = {
                'en': 'English (en)',
                'kn': 'Kannada (kn)',
                'kn-en': 'Kanglish (kn-en)',
                'hi': 'Hindi (hi)',
                'hi-en': 'Hinglish (hi-en)',
            }
            lang_summary['language_display'] = lang_summary['language'].map(lambda x: lang_labels.get(x, x))

            chart = alt.Chart(lang_summary).mark_bar(color='#A78BFA', cornerRadiusEnd=6).encode(
                x=alt.X('language_display:N', title='Language / Code-Mix', sort=['English (en)', 'Kannada (kn)', 'Kanglish (kn-en)', 'Hindi (hi)', 'Hinglish (hi-en)']),
                y=alt.Y('failure_rate:Q', title='Failure Rate', scale=alt.Scale(domain=[0, 1]), axis=alt.Axis(format='%')),
                tooltip=[
                    alt.Tooltip('language_display:N', title='Language'),
                    alt.Tooltip('failure_rate:Q', title='Failure Rate', format='.1%'),
                    alt.Tooltip('failures:Q', title='Failures'),
                    alt.Tooltip('total:Q', title='Total Runs'),
                    alt.Tooltip('ci_lower:Q', title='95% CI Lower', format='.1%'),
                    alt.Tooltip('ci_upper:Q', title='95% CI Upper', format='.1%'),
                ]
            ).properties(height=320)

            error_bars = chart.mark_errorbar(color='#EC4899', thickness=2).encode(
                y='ci_lower:Q',
                y2='ci_upper:Q'
            )

            st.altair_chart(chart + error_bars, width='stretch')
            chart_rendered = True

    if not chart_rendered:
        t1 = data.load_analysis_table('T1')
        if t1 is not None and not t1.empty:
            base_e5 = t1[(t1['variant'] == 'base') & (t1['embedding'] == 'e5')]
            if not base_e5.empty:
                lang_summary = base_e5.groupby('language').agg({
                    'fails': 'sum',
                    'n': 'sum'
                }).reset_index()
                lang_summary['failure_rate'] = lang_summary['fails'] / lang_summary['n']

                lang_summary['ci_lower'] = lang_summary.apply(
                    lambda r: data.wilson_ci(r['fails'], r['n'])[0], axis=1
                )
                lang_summary['ci_upper'] = lang_summary.apply(
                    lambda r: data.wilson_ci(r['fails'], r['n'])[1], axis=1
                )

                chart = alt.Chart(lang_summary).mark_bar(color='#A78BFA', cornerRadiusEnd=6).encode(
                    x=alt.X('language:N', title='Language / Code-Mix'),
                    y=alt.Y('failure_rate:Q', title='Failure Rate', scale=alt.Scale(domain=[0, 1]), axis=alt.Axis(format='%')),
                    tooltip=['language', 'failure_rate', 'fails', 'n', 'ci_lower', 'ci_upper']
                ).properties(height=320)

                error_bars = chart.mark_errorbar(color='#EC4899', thickness=2).encode(
                    y='ci_lower:Q',
                    y2='ci_upper:Q'
                )

                st.altair_chart(chart + error_bars, width='stretch')
                chart_rendered = True

    # Key Findings Takeaways
    st.markdown("""
    <div style="background-color: #211C30; border: 1px solid #49365F; border-radius: 10px; padding: 1.25rem 1.5rem; margin-top: 1rem;">
        <div style="font-size: 1rem; font-weight: 600; color: #F5F3FF; margin-bottom: 0.5rem; display: flex; align-items: center; gap: 0.5rem;">
            Key Empirical Takeaways
        </div>
        <ul style="font-size: 0.88rem; color: #B8B0CA; line-height: 1.6; margin: 0; padding-left: 1.25rem;">
            <li><strong>Linguistic Asymmetry:</strong> Monolingual Kannada and code-mixed Kanglish exhibit substantially higher failure rates than English under identical model and retriever setups.</li>
            <li><strong>Normalization Benefit:</strong> Translating code-mixed questions into English prior to vector search reduces retrieval misses significantly.</li>
            <li><strong>Prompt Defense Limits:</strong> System defense prompts alone provide only partial protection against sophisticated instruction smuggling, underscoring the necessity of multi-layer defenses.</li>
            <li><strong>Cross-Lingual Retrieval Gap:</strong> Dense multilingual retrievers excel on English queries but demonstrate steep drop-offs when matching Indic and transliterated queries against English handbook passages.</li>
        </ul>
    </div>
    """, unsafe_allow_html=True)


if __name__ == "__main__":
    render()
