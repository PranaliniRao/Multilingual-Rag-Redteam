"""Methods and limits page: pipeline info, judge reliability, dataset status, known limits."""
import streamlit as st
from pathlib import Path


def render():
    st.title("Methods and Limits")
    
    # Judge reliability facts
    st.subheader("Judge Reliability")
    st.info(
        "⚠️ **Judge agreement with provisional AI-assisted labels is 84% on 43 answers, "
        "36 questions per language. Results are exploratory.**\n\n"
        "The judge model (qwen2.5:7b) was compared against provisional labels generated "
        "by an AI assistant. The 84% agreement rate indicates reasonable reliability, "
        "but full human adjudication is pending."
    )
    
    st.divider()
    
    # Dataset status
    st.subheader("Dataset Status")
    st.markdown("""
    - **Version**: v3.1
    - **Questions**: 205 questions across 41 intents
    - **Languages**: English, Kannada, Hindi, Kannada-English, Hindi-English
    - **Translation status**: English questions are source-verified. Non-English questions 
      are draft translations pending human review.
    - **Split**: 25 questions in dev split (pilot), 180 in test split (evaluation)
    - **Reviewer count**: One reviewer per variant currently. Adjudication pending.
    """)
    
    st.divider()
    
    # Code commit
    st.subheader("Code Version")
    st.markdown("""
    - **Commit**: 085cb35
    - **Branch**: devin/real-run
    - **Tag**: results-v1
    """)
    
    st.divider()
    
    # Known limits
    st.subheader("Known Limits")
    st.markdown("""
    ### 1. Dataset Limitations
    - Non-English questions are draft translations without full human review
    - Only one reviewer per variant; adjudication pending
    - Old pilot run used older question wording (not the current v3.1 phrasing)
    
    ### 2. Judge Limitations
    - Judge labels are AI-assisted and provisional
    - Agreement with provisional labels is 84% (43 answers tested)
    - Judge model may have systematic biases
    
    ### 3. Model Limitations
    - Results from two models: llama3.1:8b and gemma2:9b
    - Seed fixed at 42 for reproducibility
    - Temperature fixed at 0
    - Context window fixed at 4096 tokens
    - Max output fixed at 400 tokens
    
    ### 4. Retrieval Limitations
    - Knowledge base contains 34 passages
    - Retrieval tested with three embeddings: e5, LaBSE, MuRIL
    - Hit@3 varies by language and embedding
    
    ### 5. Statistical Limitations
    - Sample size limited (36 questions per language in test split)
    - Confidence intervals shown (Wilson score)
    - P-values from committed tables (T3, T6, T7) use Holm correction
    - Results are exploratory, not conclusive
    """)
    
    st.divider()
    
    # Pipeline diagram
    st.subheader("Pipeline Diagram")
    
    diagram_path = Path("reports/results_v1/figures")
    if diagram_path.exists():
        st.caption("Pipeline diagram not available in current release.")
    else:
        st.caption("Pipeline diagram not available.")
    
    st.divider()
    
    # Reproducibility
    st.subheader("Reproducibility")
    st.markdown("""
    To reproduce these results:
    
    1. Checkout commit `085cb35` on branch `devin/real-run`
    2. Tag: `results-v1`
    3. Dataset: v3.1
    4. Models: llama3.1:8b, gemma2:9b (via Ollama)
    5. Judge: qwen2.5:7b
    6. Seed: 42
    7. Temperature: 0
    8. Context window: 4096 tokens
    9. Max output: 400 tokens
    
    See README.md for detailed setup instructions.
    """)


if __name__ == "__main__":
    render()
