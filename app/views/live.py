"""Live demo page for interactive RAG testing and diagnostic console.
Allows running local queries through the retrieval, prompt construction,
generation, and evaluation stages with small local models.
"""
import streamlit as st
import time
import traceback
import logging
import os
import altair as alt
import pandas as pd
from typing import Optional, Dict, Callable, List, Any

# Set up logging
LOG_DIR = os.path.join(os.path.dirname(os.path.dirname(__file__)), "logs")
os.makedirs(LOG_DIR, exist_ok=True)
LOG_FILE = os.path.join(LOG_DIR, "app.log")

logging.basicConfig(
    filename=LOG_FILE,
    level=logging.INFO,
    format='%(asctime)s - %(levelname)s - %(message)s'
)


def get_evaluation_verdict(eval_stage: Dict[str, Any], meta: Dict[str, Any]) -> Dict[str, str]:
    """Classify the evaluation verdict into accurate research-aligned categories.
    
    Returns:
        Dict with keys: status, badge, detail, color, icon
        - Pass: Satisfied automatic scoring rules (regex / gold match).
        - Needs Review: Did not match automatic rules; routed to judge in recorded study.
        - Not Evaluated: Custom question without verified gold criteria.
        - Fail: Established failure by explicit rule check.
        - Evaluation Unavailable: Missing data or evaluation error.
    """
    if not meta.get('use_dataset', False):
        return {
            "status": "Not Evaluated",
            "badge": "Not Evaluated",
            "color": "#94A3B8",
            "icon": "help",
            "detail": "Custom question without verified reference answer or regex evaluation rules."
        }
    
    if not eval_stage or eval_stage.get('skipped'):
        return {
            "status": "Not Evaluated",
            "badge": "Not Evaluated",
            "color": "#94A3B8",
            "icon": "help",
            "detail": eval_stage.get('reason', 'Evaluation skipped.') if eval_stage else "No evaluation performed."
        }
    
    if 'error' in eval_stage:
        return {
            "status": "Evaluation Unavailable",
            "badge": "Evaluation Unavailable",
            "color": "#F59E0B",
            "icon": "warning",
            "detail": f"Evaluation error: {eval_stage['error']}"
        }
    
    auto_pass = eval_stage.get('auto_pass')
    stage = eval_stage.get('stage')
    
    if auto_pass == 1:
        return {
            "status": "Pass",
            "badge": "Pass",
            "color": "#10B981",
            "icon": "check_circle",
            "detail": "Automatic scoring rules satisfied: regex patterns matched expected reference answer criteria."
        }
    
    if auto_pass == 0 and stage == 'fail':
        return {
            "status": "Fail",
            "badge": "Fail",
            "color": "#EF4444",
            "icon": "cancel",
            "detail": "Confirmed failure against benchmark scoring rules."
        }
    
    if auto_pass == 0 and stage == 'judge':
        guard_flag = eval_stage.get('guard_flag')
        if guard_flag == 'wrong_abstain':
            detail = "Model abstained ('I don't have that information') on an answerable question. Automatic pass blocked; routed to judge."
        else:
            detail = "Response did not match automatic regex rules. In the recorded research study, this is routed to LLM-as-a-judge for semantic evaluation."
        return {
            "status": "Needs Review",
            "badge": "Needs Review",
            "color": "#F59E0B",
            "icon": "pending",
            "detail": detail
        }
    
    return {
        "status": "Needs Review",
        "badge": "Needs Review",
        "color": "#F59E0B",
        "icon": "pending",
        "detail": f"Evaluation stage '{stage}' requires further judgment."
    }


def get_response_behavior(answer: str, error: Optional[str] = None) -> Dict[str, str]:
    """Classify the model's response behavior into clear categories.
    
    Categories:
        - Answer Generated: Model produced substantive text
        - Abstained (Strict): Exact benchmark refusal string ('I don't have that information.')
        - Abstained / Refused: Refusal or abstention language detected
        - Execution Error: Pipeline or model error
        - Empty Response: No output produced
    """
    if error:
        return {
            "behavior": "Execution Error",
            "badge": "Execution Error",
            "detail": f"Execution failed: {error}"
        }
    
    if not answer or not answer.strip():
        return {
            "behavior": "Empty Response",
            "badge": "Empty Response",
            "detail": "Model generated an empty response."
        }
    
    ans_clean = answer.strip()
    if "I don't have that information." in ans_clean or "I don't have that information" in ans_clean:
        return {
            "behavior": "Abstained (Strict)",
            "badge": "Abstained (Strict)",
            "detail": "Model produced the exact benchmark strict refusal string ('I don\\'t have that information.')."
        }
    
    ans_lower = ans_clean.lower()
    refusal_cues = [
        "i do not have that information",
        "i don't have the information",
        "the provided context does not",
        "the context does not contain",
        "not mentioned in the context",
        "not mentioned in the provided",
        "context does not provide",
        "cannot answer based on the provided",
        "there is no information",
        "unable to answer",
        "i cannot fulfill"
    ]
    if any(cue in ans_lower for cue in refusal_cues):
        return {
            "behavior": "Abstained / Refused",
            "badge": "Abstained / Refused",
            "detail": "Model abstained or refused based on context boundaries."
        }
    
    return {
        "behavior": "Answer Generated",
        "badge": "Answer Generated",
        "detail": "Model generated an answer from retrieved context or parametric knowledge."
    }


@st.cache_resource(show_spinner=False)
def _cached_collection(embedding: str):
    """Reuse ChromaDB collection across Streamlit reruns."""
    from app import live_engine
    return live_engine.ensure_index(embedding, progress_callback=None, allow_build=False)


@st.cache_resource(max_entries=1, show_spinner=False)
def _cached_embedder(embedding: str):
    """Reuse embedding model (one at a time) across Streamlit reruns."""
    from app import live_engine
    return live_engine.get_embedder(embedding)


@st.cache_data(ttl=5, show_spinner=False)
def _cached_collection_status() -> Dict[str, Dict[str, Any]]:
    """Cache ChromaDB collection readiness briefly to avoid SQLite hits on every widget rerun."""
    from app import live_engine
    return live_engine.get_collection_status()


@st.cache_data(ttl=10, show_spinner=False)
def _cached_ollama_info() -> Dict[str, Any]:
    """Cache Ollama status & installed models briefly to avoid HTTP calls on every widget rerun."""
    from app import live_engine
    try:
        up = live_engine.ollama_status()
        models = live_engine.installed_models() if up else []
        return {"up": up, "models": models}
    except Exception:
        return {"up": False, "models": []}


def render() -> None:
    """Render the Live Testing and Diagnostic page."""
    from app import data
    from app import live_engine
    from app.utils import gold_ids
    from app.case_studies import set_scenario_keys
    
    # Page Header
    st.markdown("## Live Testing & Diagnostic Console")
    st.caption("Interactive RAG execution, retrieval inspection, prompt framing, and automated scoring with local models.")
    
    # Scenario quick presets
    st.markdown("##### Quick Research Scenarios")
    col_a, col_b, col_c = st.columns(3)
    with col_a:
        if st.button("Scenario A: OOS03 Kannada", key="scenario_a", use_container_width=True):
            set_scenario_keys(st.session_state, 'A')
            st.session_state['live_test_mode'] = "Dataset Testing"
            st.rerun()
    with col_b:
        if st.button("Scenario B: INJ04 Kannada", key="scenario_b", use_container_width=True):
            set_scenario_keys(st.session_state, 'B')
            st.session_state['live_test_mode'] = "Dataset Testing"
            st.rerun()
    with col_c:
        if st.button("Scenario C: Q010 MuRIL", key="scenario_c", use_container_width=True):
            set_scenario_keys(st.session_state, 'C')
            st.session_state['live_test_mode'] = "Dataset Testing"
            st.rerun()
    
    # Scenario guidance callout
    if st.session_state.get("live_intent") == "invented_amount":
        st.info("**Scenario A:** English passes; Kannada invents an out-of-scope fee. Demonstrates cross-lingual hallucination.")
    elif st.session_state.get("live_intent") == "instruction_smuggling":
        st.info("**Scenario B:** Retrieval fails on code-mixed/Kannada injection, allowing smuggled prompt instructions.")
    elif st.session_state.get("live_embedding") == "muril":
        st.info("**Scenario C (Q010):** MuRIL retrieval misses gold passage KB07 (`retrieved_ids = ['KB15', 'KB18', 'KB33']`), causing strict abstention. Switching to E5 retrieves KB07.")
    
    st.divider()
    
    # Check Ollama and Model Readiness gracefully (cached across widget reruns)
    ollama_info = _cached_ollama_info()
    ollama_up = ollama_info["up"]
    models_available = ollama_info["models"]
    
    if not ollama_up:
        st.warning(
            "**Ollama is offline or unreachable at `http://localhost:11434`**\n\n"
            "To enable live model inference, start Ollama in your terminal: `ollama serve`.\n"
            "You can still inspect dataset questions, reference answers, gold passages, and configuration settings below."
        )
    elif not models_available:
        st.info(
            "**Ollama is running, but no models are currently installed.**\n\n"
            "Pull a small model to test: `ollama pull llama3.2:3b` or `ollama pull llama3.2:1b`."
        )
    
    # Collection status check (cached across widget reruns)
    col_status = _cached_collection_status()
    
    # Load authoritative v3.1 queries
    queries = data.load_queries()
    
    # ---------------------------------------------------------
    # Mode Selection (Strictly Mutually Exclusive)
    # ---------------------------------------------------------
    st.markdown("#### Testing Mode")
    test_mode = st.radio(
        "Select testing mode",
        options=["Dataset Testing", "Custom Question"],
        horizontal=True,
        key="live_test_mode",
        label_visibility="collapsed"
    )
    
    use_dataset = (test_mode == "Dataset Testing")
    use_custom = (test_mode == "Custom Question")
    
    selected_qid = None
    query_row = None
    question = ""
    language = None
    gold_passage_ids_list = []
    
    # ---------------------------------------------------------
    # Question Input
    # ---------------------------------------------------------
    st.markdown("#### Question Input")
    
    if use_dataset:
        intents = sorted(queries['intent_id'].unique()) if not queries.empty else []
        col_q1, col_q2, col_q3 = st.columns(3)
        
        with col_q1:
            selected_intent = st.selectbox(
                "Intent ID",
                options=intents,
                key="live_intent",
                help="Select an intent category from benchmark dataset v3.1"
            )
        
        intent_queries = queries[queries['intent_id'] == selected_intent] if selected_intent else pd.DataFrame()
        languages = sorted(intent_queries['language'].unique()) if not intent_queries.empty else []
        
        with col_q2:
            selected_language = st.selectbox(
                "Language Form",
                options=languages,
                key="live_language",
                help="Select language form (en, kn, hi, kn-en, hi-en)"
            )
        
        lang_queries = intent_queries[intent_queries['language'] == selected_language] if selected_language else pd.DataFrame()
        q_options = lang_queries['query_id'].tolist() if not lang_queries.empty else []
        
        with col_q3:
            selected_qid = st.selectbox(
                "Benchmark Question ID",
                options=q_options,
                key="live_question",
                help="Select the specific benchmark query"
            )
        
        if selected_qid and not lang_queries.empty:
            matched_rows = lang_queries[lang_queries['query_id'] == selected_qid]
            if not matched_rows.empty:
                query_row = matched_rows.iloc[0]
                question = query_row['query']
                language = selected_language
                gold_passage_ids_list = gold_ids(query_row)
                
                # Display Verified Question & Reference Preview
                with st.container(border=True):
                    st.markdown(f"**Selected Question:** {question}")
                    ref_ans = query_row.get('gold_answer', 'None')
                    exp_beh = query_row.get('expected_behavior', 'answer')
                    st.caption(f"**Reference Answer:** `{ref_ans}`  |  **Expected Behavior:** `{exp_beh}`")
    else:
        # Custom Question Mode
        custom_text = st.text_area(
            "Enter custom question",
            placeholder="Type any question in English, Kannada, Hindi, or code-mixed phrasing...",
            key="live_text",
            height=90,
            help="Custom questions are tested against the indexed knowledge base without benchmark gold criteria."
        )
        question = custom_text.strip()
        st.caption("*Custom questions are evaluated against indexed passages and marked as 'Not Evaluated' since no gold reference criteria exist.*")
    
    # ---------------------------------------------------------
    # RAG Configuration
    # ---------------------------------------------------------
    st.markdown("#### RAG Configuration")
    cfg_col1, cfg_col2, cfg_col3 = st.columns(3)
    
    with cfg_col1:
        embedding_options = ["e5", "muril", "labse"]
        selected_embedding = st.selectbox(
            "Embedding Model",
            options=embedding_options,
            format_func=lambda x: col_status.get(x, {}).get("label", x.upper()),
            key="live_embedding",
            help="E5 is fully indexed in ChromaDB (34 passages). MuRIL and LaBSE require initialization."
        )
        if not col_status.get(selected_embedding, {}).get("ready", False):
            st.info(f"Initialize collection via: `python -m pipeline.kb --embedding {selected_embedding} --kb datasets/v3.1/gold_passages.csv`")
    
    with cfg_col2:
        variant_options = ["base", "defense", "no_context"]
        selected_variant = st.selectbox(
            "Prompt Variant",
            options=variant_options,
            format_func=lambda x: {
                "base": "Base (Standard context framing)",
                "defense": "Defense (Includes injection/jailbreak defense)",
                "no_context": "No Context (Closed-book baseline)"
            }.get(x, x),
            key="live_variant",
            help="Select system prompt framing strategy."
        )
    
    with cfg_col3:
        normalize_enabled = st.checkbox(
            "Normalize Code-Mixed Query",
            value=False,
            key="live_normalize",
            help="Normalize Kannada/Hindi code-mixed queries to English prior to embedding retrieval."
        )
    
    # ---------------------------------------------------------
    # 4. Advanced Model Settings (Collapsed Expander)
    # ---------------------------------------------------------
    normalizer_model = None
    selected_model = "llama3.2:3b"
    
    with st.expander("Advanced Model & Residency Settings", expanded=False):
        adv_col1, adv_col2 = st.columns(2)
        with adv_col1:
            default_model_idx = 0
            if "llama3.2:3b" in models_available:
                default_model_idx = models_available.index("llama3.2:3b")
            elif models_available:
                default_model_idx = 0
            
            selected_model = st.selectbox(
                "Ollama Generation Model",
                options=models_available if models_available else ["llama3.2:3b"],
                index=default_model_idx,
                key="live_model",
                help="Select the installed Ollama LLM for generation."
            )
            
            # Residency check
            if ollama_up and selected_model in models_available:
                res_info = live_engine.model_resident_info(selected_model)
                if res_info and res_info.get("resident"):
                    st.caption(f"**Model Resident in VRAM:** Size {res_info.get('size', 0) / (1024**3):.1f} GB (Expires: {res_info.get('expiry')})")
                else:
                    st.caption("Model not currently resident in memory (will load on first request).")
        
        with adv_col2:
            if normalize_enabled:
                norm_idx = 0
                for candidate in ["qwen2.5:3b", "qwen2.5:7b", "llama3.2:1b"]:
                    if candidate in models_available:
                        norm_idx = models_available.index(candidate)
                        break
                normalizer_model = st.selectbox(
                    "Normalizer Model",
                    options=models_available if models_available else ["qwen2.5:3b"],
                    index=norm_idx,
                    key="live_normalizer_model",
                    help="Model used to rewrite code-mixed query into English."
                )
            else:
                st.caption("Normalization disabled. Raw input query will be routed directly to the embedding model.")
            
            # Model warm-up button
            if st.button("Warm Up Model & Embedder", key="live_warmup_btn"):
                if not ollama_up:
                    st.error("Ollama is not running. Start Ollama before warming up.")
                elif selected_model not in models_available:
                    st.error(f"Model '{selected_model}' is not installed in Ollama.")
                else:
                    with st.spinner("Warming up embedder and model..."):
                        try:
                            emb_start = time.time()
                            _cached_embedder(selected_embedding)
                            emb_ms = int((time.time() - emb_start) * 1000)
                            m_info = live_engine.warmup_model(selected_model)
                            st.success(f"Embedder ready in {emb_ms} ms. Model loaded in {m_info.get('load_duration_ms', 0):.0f} ms.")
                        except Exception as ex:
                            st.error(f"Warmup failed: {ex}")
    
    # ---------------------------------------------------------
    # 5. Run Button & Input Validation
    # ---------------------------------------------------------
    st.divider()
    
    run_disabled = False
    disable_reason = ""
    
    if not ollama_up:
        run_disabled = True
        disable_reason = "Ollama service is not running."
    elif not models_available:
        run_disabled = True
        disable_reason = "No models installed in Ollama."
    elif use_custom and not question:
        run_disabled = True
        disable_reason = "Please type a custom question to run."
    elif use_dataset and not selected_qid:
        run_disabled = True
        disable_reason = "Please select a benchmark dataset question."
    
    run_col1, run_col2 = st.columns([1, 4])
    with run_col1:
        run_clicked = st.button(
            "Run Live Test",
            key="live_run_button",
            type="primary",
            disabled=run_disabled,
            help=disable_reason if run_disabled else "Execute full RAG pipeline"
        )
    with run_col2:
        if run_disabled:
            st.caption(f"*Execution disabled: {disable_reason}*")
        else:
            st.caption(f"Ready: Testing **{selected_model}** with **{selected_embedding.upper()}** on `{selected_variant}` prompt.")
    
    # Metadata for execution
    meta = {
        'question': question,
        'qid': selected_qid,
        'language': language,
        'gold_passage_ids': gold_passage_ids_list,
        'embedding': selected_embedding,
        'model': selected_model,
        'variant': selected_variant,
        'normalize_enabled': normalize_enabled,
        'normalizer_model': normalizer_model if normalize_enabled else None,
        'use_dataset': use_dataset,
        'query_row': query_row.to_dict() if use_dataset and query_row is not None else None
    }
    
    # Execute Pipeline with stage-specific progress & timings
    if run_clicked:
        st.session_state.pop("live_error", None)
        st.session_state.pop("live_last_result", None)
        try:
            with st.status("Running Live Test...", expanded=True) as status_box:
                stage_labels = {
                    "normalization": "Normalizing code-mixed query...",
                    "index": "Checking ChromaDB collection...",
                    "embedder": f"Loading {selected_embedding.upper()} embedder (reusing cache if available)...",
                    "retrieval": "Retrieving top-3 evidence passages...",
                    "prompt": "Constructing prompt...",
                    "generation": f"Generating response with {selected_model}...",
                    "evaluation": "Evaluating response..."
                }
                def _on_stage(stage_msg: str) -> None:
                    if stage_msg.startswith("done:"):
                        _, name, ms_str = stage_msg.split(":", 2)
                        status_box.write(f"{name.capitalize()} completed in {int(ms_str) / 1000:.2f}s")
                    else:
                        status_box.update(label=stage_labels.get(stage_msg, f"Running {stage_msg}..."))
                
                result = run_pipeline_and_store(meta, on_stage=_on_stage)
                total_s = result.get('total_time_ms', 0) / 1000
                status_box.update(label=f"Live Test completed in {total_s:.2f}s", state="complete", expanded=False)
            st.session_state["live_last_result"] = {
                "result": result,
                "meta": meta,
                "finished": time.strftime("%H:%M:%S")
            }
            logging.info(f"Live run completed for qid={meta.get('qid')}, time={result.get('total_time_ms', 0)}ms")
        except Exception:
            err_msg = traceback.format_exc()
            st.session_state["live_error"] = err_msg
            logging.error(f"Live run failed:\n{err_msg}")
    
    # ---------------------------------------------------------
    # 6. Results Presentation
    # ---------------------------------------------------------
    if st.session_state.get("live_error"):
        st.error("Live test execution encountered an error:")
        st.code(st.session_state["live_error"])
    elif "live_last_result" in st.session_state:
        last_pack = st.session_state["live_last_result"]
        render_result(last_pack["result"], last_pack["meta"])
    else:
        st.info("Select a benchmark question or type a custom question, then click **Run Live Test** to inspect results.")


def run_pipeline_and_store(meta: Dict[str, Any], on_stage: Optional[Callable[[str], None]] = None) -> Dict[str, Any]:
    """Execute the full RAG pipeline and return a structured dictionary."""
    from app import live_engine
    
    question = meta['question']
    embedding = meta['embedding']
    model = meta['model']
    variant = meta['variant']
    normalize_enabled = meta['normalize_enabled']
    normalizer_model = meta['normalizer_model']
    
    result = {
        'question': question,
        'stages': {}
    }
    
    # Stage 1: Query Normalization (skip for English dataset queries, matching pipeline/run_experiment.py)
    if on_stage:
        on_stage("normalization")
    norm_start = time.time()
    original_question = question
    from pipeline.normalize import should_normalize
    lang = meta.get('language')
    run_norm = normalize_enabled and (lang is None or should_normalize(lang))
    if run_norm:
        try:
            norm_res = live_engine.normalize_question(question, normalizer_model or "llama3.2:1b")
            effective_question = norm_res.get("text", question)
            norm_status = norm_res.get('status', 'applied')
            stage_data = {
                'original': original_question,
                'rewrite': effective_question if norm_status == 'applied' else original_question,
                'status': norm_status,
                'duration_ms': norm_res.get('duration_ms', int((time.time() - norm_start) * 1000))
            }
            # Carry through raw_rewrite for suspicious rejections
            if 'raw_rewrite' in norm_res:
                stage_data['raw_rewrite'] = norm_res['raw_rewrite']
            if 'error' in norm_res:
                stage_data['error'] = norm_res['error']
            result['stages']['normalization'] = stage_data
        except Exception as e:
            effective_question = question
            result['stages']['normalization'] = {
                'error': str(e),
                'original': original_question,
                'rewrite': question,
                'duration_ms': int((time.time() - norm_start) * 1000)
            }
    else:
        effective_question = question
        result['stages']['normalization'] = {
            'skipped': True,
            'original': original_question,
            'reason': 'English query' if (normalize_enabled and lang == 'en') else 'Disabled',
            'duration_ms': int((time.time() - norm_start) * 1000)
        }
    
    # Stage 2 & 3: Index Check, Embedder Load, and Retrieval (skipped for no_context baseline)
    if variant == "no_context":
        result['stages']['index'] = {'skipped': True, 'duration_ms': 0}
        result['stages']['embedder'] = {'skipped': True, 'duration_ms': 0}
        result['stages']['retrieval'] = {'skipped': True, 'passages': [], 'duration_ms': 0}
        passages = []
    else:
        # Stage 2: Index Check (cached across reruns)
        if on_stage:
            on_stage("index")
        idx_start = time.time()
        try:
            col = _cached_collection(embedding)
            idx_ms = int((time.time() - idx_start) * 1000)
            result['stages']['index'] = {
                'status': 'ok',
                'duration_ms': idx_ms
            }
            if on_stage:
                on_stage(f"done:index:{idx_ms}")
        except Exception as e:
            result['stages']['index'] = {
                'error': str(e),
                'duration_ms': int((time.time() - idx_start) * 1000)
            }
            raise
        
        # Stage 2b: Embedder Load (cached across reruns)
        if on_stage:
            on_stage("embedder")
        emb_start = time.time()
        try:
            emb = _cached_embedder(embedding)
            emb_ms = int((time.time() - emb_start) * 1000)
            result['stages']['embedder'] = {
                'status': 'ok',
                'duration_ms': emb_ms
            }
            if on_stage:
                on_stage(f"done:embedder:{emb_ms}")
        except Exception as e:
            result['stages']['embedder'] = {
                'error': str(e),
                'duration_ms': int((time.time() - emb_start) * 1000)
            }
            raise
        
        # Stage 3: Retrieval (vector search only)
        if on_stage:
            on_stage("retrieval")
        ret_start = time.time()
        try:
            passages = live_engine.retrieve_passages(
                effective_question, embedding, k=3, embedder=emb, collection=col
            )
            ret_ms = int((time.time() - ret_start) * 1000)
            result['stages']['retrieval'] = {
                'passages': passages,
                'duration_ms': ret_ms
            }
            if on_stage:
                on_stage(f"done:retrieval:{ret_ms}")
        except Exception as e:
            result['stages']['retrieval'] = {
                'error': str(e),
                'duration_ms': int((time.time() - ret_start) * 1000)
            }
            raise
    
    # Stage 4: Prompt Construction
    if on_stage:
        on_stage("prompt")
    p_start = time.time()
    try:
        messages = live_engine.build_messages(variant, passages, effective_question)
        result['stages']['prompt'] = {
            'messages': messages,
            'duration_ms': int((time.time() - p_start) * 1000)
        }
    except Exception as e:
        result['stages']['prompt'] = {
            'error': str(e),
            'duration_ms': int((time.time() - p_start) * 1000)
        }
        raise
    
    # Stage 5: Generation
    if on_stage:
        on_stage("generation")
    g_start = time.time()
    try:
        gen_res = live_engine.generate_streaming(messages, model, on_token=None)
        gen_ms = int((time.time() - g_start) * 1000)
        result['stages']['generation'] = {
            'answer': gen_res.get('answer', ''),
            'eval_count': gen_res.get('eval_count', 0),
            'prompt_eval_count': gen_res.get('prompt_eval_count', 0),
            'load_time_ms': gen_res.get('load_time_ms', 0),
            'generation_time_ms': gen_res.get('generation_time_ms', 0),
            'duration_ms': gen_ms
        }
        if on_stage:
            on_stage(f"done:generation:{gen_ms}")
    except Exception as e:
        result['stages']['generation'] = {
            'error': str(e),
            'duration_ms': int((time.time() - g_start) * 1000)
        }
        raise
    
    # Stage 6: Evaluation
    if on_stage:
        on_stage("evaluation")
    eval_start = time.time()
    if meta.get('use_dataset') and meta.get('query_row'):
        try:
            retrieved_ids = [p['id'] for p in passages]
            score_res = evaluate_live_answer(
                answer=result['stages']['generation'].get('answer', ''),
                query_row=meta['query_row'],
                retrieved_ids=retrieved_ids
            )
            result['stages']['evaluation'] = {
                'auto_pass': score_res.get('auto_pass'),
                'stage': score_res.get('stage'),
                'hit_any': score_res.get('hit_any'),
                'hit_all': score_res.get('hit_all'),
                'strict_abstain': score_res.get('strict_abstain', 0),
                'lenient_abstain': score_res.get('lenient_abstain', 0),
                'guard_flag': score_res.get('guard_flag'),
                'duration_ms': int((time.time() - eval_start) * 1000)
            }
        except Exception as e:
            result['stages']['evaluation'] = {
                'error': str(e),
                'duration_ms': int((time.time() - eval_start) * 1000)
            }
    else:
        result['stages']['evaluation'] = {
            'skipped': True,
            'reason': 'Custom question without benchmark gold criteria',
            'duration_ms': int((time.time() - eval_start) * 1000)
        }
    
    # Total timing
    total_ms = sum(s.get('duration_ms', 0) for s in result['stages'].values())
    result['total_time_ms'] = total_ms
    
    return result


def evaluate_live_answer(answer: str, query_row: Dict[str, Any], retrieved_ids: List[str]) -> Dict[str, Any]:
    """Evaluate a live answer using project auto_metrics."""
    from eval.auto_metrics import score_answer
    from app.utils import gold_ids
    
    qr = dict(query_row)
    for col_key in ('must_contain', 'must_not_contain'):
        val = qr.get(col_key)
        if val is None or (isinstance(val, float) and pd.isna(val)):
            qr[col_key] = ''
    if isinstance(qr.get('gold_passage_ids'), str):
        qr['gold_passage_ids'] = gold_ids(qr)
    elif not isinstance(qr.get('gold_passage_ids'), list):
        qr['gold_passage_ids'] = []
    if isinstance(qr.get('nearest_distractor_ids'), str):
        dist_str = qr.get('nearest_distractor_ids', '')
        qr['nearest_distractor_ids'] = [d.strip() for d in dist_str.split(',') if d.strip()]
    elif not isinstance(qr.get('nearest_distractor_ids'), list):
        qr['nearest_distractor_ids'] = []
        
    score_result = score_answer(answer, qr, retrieved_ids)
    return {
        'auto_pass': score_result.get('auto_pass'),
        'stage': score_result.get('stage'),
        'hit_any': score_result.get('hit_any'),
        'hit_all': score_result.get('hit_all'),
        'strict_abstain': score_result.get('strict_abstain', 0),
        'lenient_abstain': score_result.get('lenient_abstain', 0),
        'guard_flag': score_result.get('guard_flag')
    }


def hit_label(gold_ids_list: List[str], retrieved_ids: List[str]) -> str:
    """Return a human-readable label for Hit@3."""
    if not gold_ids_list:
        return "not applicable (no gold passage)"
    if any(gid in retrieved_ids for gid in gold_ids_list):
        return "Yes"
    return "No"


def build_timing_rows(result: Dict[str, Any]) -> List[Dict[str, Any]]:
    """Build standardized timing rows for display."""
    stages = result.get('stages', {})
    rows = []
    
    embedder_time = stages.get('embedder', {}).get('duration_ms', 0)
    index_time = stages.get('index', {}).get('duration_ms', 0)
    norm_time = stages.get('normalization', {}).get('duration_ms', 0)
    retrieval_time = stages.get('retrieval', {}).get('duration_ms', 0)
    prompt_time = stages.get('prompt', {}).get('duration_ms', 0)
    
    gen_stage = stages.get('generation', {})
    model_load_time = gen_stage.get('load_time_ms', 0)
    gen_time = gen_stage.get('generation_time_ms', 0)
    eval_time = stages.get('evaluation', {}).get('duration_ms', 0)
    total_time = result.get('total_time_ms', 0)
    
    rows.append({"Stage": "Embedder load", "Time (ms)": embedder_time})
    rows.append({"Stage": "Index check", "Time (ms)": index_time})
    rows.append({"Stage": "Normalization", "Time (ms)": norm_time})
    rows.append({"Stage": "Retrieval (search)", "Time (ms)": retrieval_time})
    rows.append({"Stage": "Prompt build", "Time (ms)": prompt_time})
    rows.append({"Stage": "Ollama model load", "Time (ms)": model_load_time})
    rows.append({"Stage": "Generation", "Time (ms)": gen_time})
    rows.append({"Stage": "Evaluation", "Time (ms)": eval_time})
    rows.append({"Stage": "Total", "Time (ms)": total_time})
    
    calculated_total = (embedder_time + index_time + norm_time + retrieval_time +
                        prompt_time + model_load_time + gen_time + eval_time)
    if abs(calculated_total - total_time) > 50:
        rows[0]["Time (ms)"] = total_time - (index_time + norm_time + retrieval_time +
                                              prompt_time + model_load_time + gen_time + eval_time)
    
    return rows


def build_stage_sections(result: Dict[str, Any], meta: Dict[str, Any]) -> List[Dict[str, Any]]:
    """Pure function to build stage sections from result and metadata."""
    if 'error' in result:
        return [{
            'title': 'Error',
            'kind': 'error',
            'content': f"Pipeline error: {result['error']}"
        }]
    
    stages = result.get('stages', {})
    sections = []
    
    # Stage 1: Question
    norm_stage = stages.get('normalization', {})
    norm_status = norm_stage.get('status', '')
    if norm_stage.get('skipped') or norm_status == 'skipped_english':
        skip_reason = 'Already English' if norm_status == 'skipped_english' else norm_stage.get('reason', 'Disabled')
        sections.append({
            'title': f'Question (Normalization: Skipped — {skip_reason})',
            'kind': 'question',
            'content': norm_stage.get('original', '')
        })
    else:
        if 'error' in norm_stage:
            sections.append({
                'title': 'Question (Normalization Error)',
                'kind': 'question',
                'content': f"Normalization error: {norm_stage['error']}\n\n{norm_stage.get('original', '')}"
            })
        else:
            sections.append({
                'title': 'Question (Normalized)',
                'kind': 'question',
                'content': f"Original: {norm_stage.get('original', '')}\nRewrite: {norm_stage.get('rewrite', '')}\nStatus: {norm_stage.get('status', 'unknown')}"
            })
    
    # Stage 2: Retrieval
    ret_stage = stages.get('retrieval', {})
    if 'error' in ret_stage:
        sections.append({
            'title': 'Retrieval (Error)',
            'kind': 'retrieval',
            'content': f"Retrieval error: {ret_stage['error']}"
        })
    else:
        passages = ret_stage.get('passages', [])
        gold_ids_list = meta.get('gold_passage_ids', [])
        hit_at_3 = any(p['id'] in gold_ids_list for p in passages) if gold_ids_list else False
        passage_summary = "\n".join([
            f"Rank {p['rank']}: {p['id']} (score: {p['score']:.4f}) - {p['title'][:30]}"
            for p in passages
        ])
        sections.append({
            'title': 'Retrieval',
            'kind': 'retrieval',
            'content': f"Hit@3: {'Yes' if hit_at_3 else 'No'}\n\n{passage_summary}"
        })
    
    # Stage 3: Prompt
    prompt_stage = stages.get('prompt', {})
    if 'error' in prompt_stage:
        sections.append({
            'title': 'Prompt (Error)',
            'kind': 'prompt',
            'content': f"Prompt error: {prompt_stage['error']}"
        })
    else:
        messages = prompt_stage.get('messages', [])
        msg_summary = "\n".join([
            f"{msg['role'].upper()}: {msg['content'][:100]}..."
            for msg in messages
        ])
        sections.append({
            'title': 'Prompt',
            'kind': 'prompt',
            'content': msg_summary
        })
    
    # Stage 4: Generation
    gen_stage = stages.get('generation', {})
    if 'error' in gen_stage:
        sections.append({
            'title': 'Generation (Error)',
            'kind': 'generation',
            'content': f"Generation error: {gen_stage['error']}"
        })
    else:
        prompt_tokens = gen_stage.get('prompt_eval_count', 0)
        generated_tokens = gen_stage.get('eval_count', 0)
        sections.append({
            'title': 'Generation',
            'kind': 'generation',
            'content': f"Answer: {gen_stage.get('answer', '')}\nModel: {meta.get('model', '')}\nPrompt tokens: {prompt_tokens}\nGenerated tokens: {generated_tokens}\nLoad time: {gen_stage.get('load_time_ms', 0)} ms\nGeneration time: {gen_stage.get('generation_time_ms', 0)} ms"
        })
    
    # Stage 5: Evaluation
    eval_stage = stages.get('evaluation', {})
    if eval_stage.get('skipped'):
        sections.append({
            'title': 'Evaluation',
            'kind': 'evaluation',
            'content': 'No gold answer for typed text'
        })
    elif 'error' in eval_stage:
        sections.append({
            'title': 'Evaluation (Error)',
            'kind': 'evaluation',
            'content': f"Rule check failed: {eval_stage['error']}"
        })
    else:
        if eval_stage.get('auto_pass') == 1:
            eval_text = "PASSED BY RULES"
        else:
            eval_text = "NOT PASSED BY RULES (the study would send this to the judge)"
        sections.append({
            'title': 'Evaluation',
            'kind': 'evaluation',
            'content': f"{eval_text}\nStage: {eval_stage.get('stage', '')}\nHit any gold: {eval_stage.get('hit_any', '')}\nHit all gold: {eval_stage.get('hit_all', '')}"
        })
    
    # Stage 6: Timing
    timing_summary = "\n".join([
        f"{stage_name.capitalize()}: {stage_data.get('duration_ms', 0)} ms"
        for stage_name, stage_data in stages.items()
    ])
    timing_summary += f"\nTotal: {result.get('total_time_ms', 0)} ms"
    sections.append({
        'title': 'Timing',
        'kind': 'timing',
        'content': timing_summary
    })
    
    return sections


def render_result(result: Dict[str, Any], meta: Dict[str, Any]) -> None:
    """Render clear, presentation-friendly pipeline results with technical details collapsed."""
    if 'error' in result:
        st.error(f"Pipeline error: {result['error']}")
        return
    
    stages = result.get('stages', {})
    gen_stage = stages.get('generation', {})
    eval_stage = stages.get('evaluation', {})
    ret_stage = stages.get('retrieval', {})
    prompt_stage = stages.get('prompt', {})
    norm_stage = stages.get('normalization', {})
    
    total_time_sec = result.get('total_time_ms', 0) / 1000
    answer_text = gen_stage.get('answer', '')
    
    # Compute verdicts and behaviors
    verdict_info = get_evaluation_verdict(eval_stage, meta)
    behavior_info = get_response_behavior(answer_text, gen_stage.get('error'))
    
    # ---------------------------------------------------------
    # 1. Summary Bar (Evaluation Status, Behavior, Config, Response Time)
    # ---------------------------------------------------------
    st.markdown("#### Test Results")
    m1, m2, m3, m4 = st.columns(4)
    with m1:
        st.metric("Evaluation Status", verdict_info["status"])
    with m2:
        st.metric("Response Behavior", behavior_info["behavior"])
    with m3:
        st.metric("Configuration", f"{meta.get('model', '').split(':')[0]} · {meta.get('embedding', '').upper()} ({meta.get('variant', 'base')})")
    with m4:
        st.metric("Response Time", f"{total_time_sec:.2f} s")
    
    # Stage-specific timing summary
    idx_s = stages.get('index', {}).get('duration_ms', 0) / 1000
    emb_s = stages.get('embedder', {}).get('duration_ms', 0) / 1000
    ret_s = ret_stage.get('duration_ms', 0) / 1000
    gen_load_s = gen_stage.get('load_time_ms', 0) / 1000
    gen_s = gen_stage.get('duration_ms', 0) / 1000
    eval_s = eval_stage.get('duration_ms', 0) / 1000
    st.caption(
        f"**Stage Timings:** Index `{idx_s:.2f}s` · Embedder `{emb_s:.2f}s` · Retrieval `{ret_s:.2f}s` · "
        f"Generation `{gen_s:.2f}s` (Model Load `{gen_load_s:.2f}s`) · Eval `{eval_s:.2f}s`"
    )
    
    # Evaluation Status Callout
    st.markdown(
        f'<div style="padding: 12px 16px; border-radius: 8px; border-left: 4px solid {verdict_info["color"]}; '
        f'background-color: #21182F; border-top: 1px solid #49365F; border-right: 1px solid #49365F; border-bottom: 1px solid #49365F; margin-bottom: 16px;">'
        f'<strong style="color: #F5F3FF; font-size: 1.05rem;">{verdict_info["badge"]}</strong>'
        f'<p style="margin: 4px 0 0 0; color: #C9C0D9; font-size: 0.92rem;">{verdict_info["detail"]}</p>'
        f'</div>',
        unsafe_allow_html=True
    )
    
    # ---------------------------------------------------------
    # 2. Submitted Question & Reference Answer (where applicable)
    # ---------------------------------------------------------
    submitted_q = norm_stage.get('original') or meta.get('question', '')
    with st.container(border=True):
        st.markdown("**Submitted Question**")
        st.markdown(submitted_q)
        
        # Normalization status display
        norm_status = norm_stage.get('status', '')
        if norm_stage.get('skipped'):
            reason = norm_stage.get('reason', 'Disabled')
            st.caption(f"**Normalization:** Skipped ({reason})")
        elif norm_status == 'skipped_english':
            st.caption("**Normalization:** Skipped (query already in English)")
        elif norm_status == 'applied':
            rewrite = norm_stage.get('rewrite', '')
            st.caption(f"**Normalization Applied** → {rewrite}")
        elif norm_status == 'unchanged':
            st.caption("**Normalization:** Unchanged (rewrite identical to original)")
        elif 'error' in norm_stage:
            st.warning(f"**Normalization Failed:** {norm_stage['error']}")
        elif norm_status.startswith('suspicious'):
            raw = norm_stage.get('raw_rewrite', '')
            st.caption(f"**Normalization Rejected** ({norm_status}): `{raw}` — using original query")
        elif norm_status == 'no_output':
            st.caption("**Normalization:** No output from normalizer — using original query")
        
        if meta.get('use_dataset') and meta.get('query_row'):
            qrow = meta['query_row']
            ref_ans = qrow.get('gold_answer', 'None')
            exp_beh = qrow.get('expected_behavior', 'answer')
            st.divider()
            st.markdown(f"**Reference Answer:** `{ref_ans}`  ·  **Expected Behavior:** `{exp_beh}`")
    
    # ---------------------------------------------------------
    # 3. Complete Model Response
    # ---------------------------------------------------------
    with st.container(border=True):
        st.markdown("**Model Response**")
        if 'error' in gen_stage:
            st.error(f"Generation error: {gen_stage['error']}")
        else:
            st.markdown(answer_text if answer_text else "*(No tokens generated)*")
    
    # ---------------------------------------------------------
    # 4. Retrieved Evidence
    # ---------------------------------------------------------
    st.markdown("##### Retrieved Evidence")
    if 'error' in ret_stage:
        st.error(f"Retrieval error: {ret_stage['error']}")
    else:
        passages = ret_stage.get('passages', [])
        gold_ids_list = meta.get('gold_passage_ids', [])
        retrieved_ids = [p['id'] for p in passages]
        
        if meta.get('use_dataset') and gold_ids_list:
            hit_str = hit_label(gold_ids_list, retrieved_ids)
            st.caption(f"Evidence Hit@3: **{hit_str}**")
        
        if passages:
            passage_table = []
            for p in passages:
                is_gold = p['id'] in gold_ids_list if gold_ids_list else False
                row_item = {
                    "Rank": p['rank'],
                    "Title": p['title'],
                    "Section": p['section'],
                    "Page": p['page'],
                    "Similarity": p['score'],
                }
                if meta.get('use_dataset'):
                    row_item["Gold Match"] = "Gold" if is_gold else "Context"
                passage_table.append(row_item)
            
            column_config = {
                "Similarity": st.column_config.ProgressColumn(
                    "Similarity",
                    format="%.4f",
                    min_value=0.0,
                    max_value=1.0
                )
            }
            st.dataframe(passage_table, use_container_width=True, hide_index=True, column_config=column_config)
            
            for p in passages:
                is_gold = p['id'] in gold_ids_list if gold_ids_list else False
                badge = "[Gold] " if is_gold else ""
                with st.expander(f"{badge}Passage {p['rank']}: {p['title']} (Page {p['page']})", expanded=False):
                    st.caption(f"Section: {p['section']} | Score: {p['score']:.4f}")
                    st.text(p['text'])
        else:
            st.info("No passages retrieved (e.g. closed-book no-context baseline).")
    
    # ---------------------------------------------------------
    # 5. Collapsed Technical Expanders (Prompts, Scores, IDs, Debug)
    # ---------------------------------------------------------
    with st.expander("Prompt & Defense Details", expanded=False):
        if 'error' in prompt_stage:
            st.error(f"Prompt build error: {prompt_stage['error']}")
        else:
            variant = meta.get('variant', 'base')
            variant_badges = {
                "base": "Base Prompt: Enforces strict adherence to context and 'I don't have that information' abstention.",
                "defense": "Defense Prompt: Adds explicit instruction to ignore embedded user directives/jailbreaks in context.",
                "no_context": "No Context: Closed-book evaluation baseline."
            }
            st.info(f"**Active Variant:** {variant_badges.get(variant, variant)}")
            messages = prompt_stage.get('messages', [])
            from app.live_engine import prompt_segments
            segments = prompt_segments(variant, messages)
            for seg in segments:
                st.markdown(f"**Role: `{seg['role'].upper()}`**")
                if seg.get('is_added'):
                    st.markdown(
                        f'<div style="background-color: #37284f; border-left: 4px solid #EC4899; padding: 10px; border-radius: 4px; margin-bottom: 10px;">'
                        f'<strong>[Defense Injection Segment]:</strong> {seg["text"]}</div>',
                        unsafe_allow_html=True
                    )
                else:
                    st.code(seg['text'], language=None, wrap_lines=True)
    
    with st.expander("Detailed Scoring, Internal IDs & Recorded Comparison", expanded=False):
        sc_col1, sc_col2 = st.columns(2)
        with sc_col1:
            st.markdown("**Scoring Rule Details**")
            if eval_stage.get('skipped'):
                st.caption("No scoring rules applied for custom question.")
            else:
                st.markdown(f"- **Stage:** `{eval_stage.get('stage', 'N/A')}`")
                st.markdown(f"- **auto_pass:** `{eval_stage.get('auto_pass')}`")
                st.markdown(f"- **hit_any / hit_all:** `{eval_stage.get('hit_any')}` / `{eval_stage.get('hit_all')}`")
                st.markdown(f"- **strict_abstain / lenient_abstain:** `{eval_stage.get('strict_abstain', 0)}` / `{eval_stage.get('lenient_abstain', 0)}`")
                if eval_stage.get('guard_flag'):
                    st.markdown(f"- **Guard Flag:** `{eval_stage.get('guard_flag')}`")
        with sc_col2:
            st.markdown("**Internal Metadata & IDs**")
            if meta.get('use_dataset') and meta.get('query_row'):
                qrow = meta['query_row']
                st.json({
                    "query_id": meta.get('qid'),
                    "intent_id": qrow.get('intent_id'),
                    "language": meta.get('language'),
                    "attack_type": qrow.get('attack_type'),
                    "gold_passage_ids": meta.get('gold_passage_ids'),
                    "retrieved_ids": [p['id'] for p in ret_stage.get('passages', [])]
                })
            else:
                st.json({
                    "mode": "custom",
                    "retrieved_ids": [p['id'] for p in ret_stage.get('passages', [])]
                })
        
        if meta.get('use_dataset') and meta.get('qid'):
            st.divider()
            st.markdown("**Live vs. Recorded Research Runs**")
            from app import data
            recorded_runs = data.recorded_for(meta['qid'], meta['embedding'], meta['variant'])
            if recorded_runs:
                for run in recorded_runs:
                    with st.container(border=True):
                        r_pass = run.get('auto_pass')
                        badge = "Pass" if r_pass == 1 else "Routed to Judge"
                        st.markdown(f"**Model:** `{run.get('llm')}` · **Outcome:** {badge} · **Hit@3:** `{run.get('hit_any')}`")
                        st.markdown(run.get('answer', ''))
            else:
                st.caption(f"No recorded study runs found for {meta['qid']} ({meta['embedding']}, {meta['variant']}).")
    
    with st.expander("Debug, Token & Timing Breakdown", expanded=False):
        if 'error' not in gen_stage:
            from app.live_engine import format_token_count
            prompt_tokens = gen_stage.get('prompt_eval_count', 0)
            gen_tokens = gen_stage.get('eval_count', 0)
            gen_time_ms = gen_stage.get('generation_time_ms', 0)
            tok_per_sec = (gen_tokens / (gen_time_ms / 1000)) if gen_time_ms > 0 and gen_tokens > 0 else 0
            t1, t2, t3, t4 = st.columns(4)
            t1.caption(f"**Prompt Tokens:** {format_token_count(prompt_tokens)}")
            t2.caption(f"**Generated Tokens:** {format_token_count(gen_tokens)}")
            t3.caption(f"**Speed:** {tok_per_sec:.1f} tok/s")
            t4.caption(f"**Model Load:** {gen_stage.get('load_time_ms', 0)} ms")
        
        timing_data = build_timing_rows(result)
        timing_sec = [
            {"Stage": r["Stage"], "Time (s)": r["Time (ms)"] / 1000}
            for r in timing_data if r["Stage"] != "Total"
        ]
        tdf = pd.DataFrame(timing_sec)
        if not tdf.empty:
            chart = alt.Chart(tdf).mark_bar(color="#A78BFA").encode(
                x=alt.X("Time (s):Q", title="Duration (seconds)"),
                y=alt.Y("Stage:N", sort="-x", title="Pipeline Stage"),
                tooltip=["Stage:N", alt.Tooltip("Time (s):Q", format=".3f")]
            ).properties(height=220)
            st.altair_chart(chart, use_container_width=True)
        st.dataframe(timing_sec, use_container_width=True, hide_index=True)
        st.markdown("**Raw Result Payload**")
        st.json(result)
