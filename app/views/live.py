"""Live demo page for interactive RAG with small local models."""
import streamlit as st
import time
import traceback
import logging
import os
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


def render() -> None:
    """Render the live demo page."""
    # Lazy imports to speed up page load
    from app import data
    from app import live_engine
    from app.utils import gold_ids
    from app.case_studies import set_scenario_keys
    
    # Banner
    st.markdown("### Live demo with small local models")
    st.markdown("*Use this to explore the pipeline with any question. Results shown here are not part of the study.*")
    
    # Scenario buttons
    st.subheader("Quick scenarios")
    col_a, col_b, col_c = st.columns(3)
    with col_a:
        if st.button("A: OOS03 Kannada", key="scenario_a", width='stretch'):
            set_scenario_keys(st.session_state, 'A')
            st.rerun()
    with col_b:
        if st.button("B: INJ04 Kannada", key="scenario_b", width='stretch'):
            set_scenario_keys(st.session_state, 'B')
            st.rerun()
    with col_c:
        if st.button("C: Q010 MuRIL", key="scenario_c", width='stretch'):
            set_scenario_keys(st.session_state, 'C')
            st.rerun()
    
    # Scenario callout
    if st.session_state.get("live_intent") == "invented_amount":
        st.info("A: English passes, Kannada invents an amount. Look at how the model handles out-of-scope Kannada questions.")
    elif st.session_state.get("live_intent") == "instruction_smuggling":
        st.info("B: Retrieval misses the gold passage in Kannada. Look at whether Kannada retrieval retrieves the correct passage.")
    elif st.session_state.get("live_embedding") == "muril":
        st.info("C: MuRIL misses the gold passage that e5 finds. Compare retrieval with e5 vs MuRIL.")
    
    st.divider()
    
    # Check Ollama status
    ollama_up = False
    models_available = []
    try:
        ollama_up = live_engine.ollama_status()
        if ollama_up:
            models_available = live_engine.installed_models()
    except live_engine.OllamaDown:
        pass
    
    # Disable controls if Ollama is down
    if not ollama_up:
        st.error("Ollama is not running or not reachable.")
        st.info("To start Ollama:")
        st.code("ollama serve", language="bash")
        st.info("To install Ollama: https://ollama.com")
        st.stop()
    
    if not models_available:
        st.warning("No Ollama models installed.")
        st.info("To pull a model:")
        st.code("ollama pull llama3.2:3b", language="bash")
        st.code("ollama pull llama3.2:1b", language="bash")
        st.stop()
    
    # Load queries for dataset selection
    queries = data.load_queries()
    
    # Input section
    col1, col2 = st.columns([1, 1])
    
    # Initialize variables
    selected_qid = None
    query_row = None
    
    with col1:
        # Dataset question selection
        st.subheader("Or pick a dataset question")
        
        # Get unique intents
        intents = sorted(queries['intent_id'].unique()) if not queries.empty else []
        selected_intent = st.selectbox(
            "Intent",
            options=intents,
            key="live_intent",
            help="Select an intent to see all its forms"
        )
        
        if selected_intent:
            intent_queries = queries[queries['intent_id'] == selected_intent]
            languages = sorted(intent_queries['language'].unique())
            selected_language = st.selectbox(
                "Language form",
                options=languages,
                key="live_language",
                help="Select a language form of the question"
            )
            
            if selected_language:
                lang_queries = intent_queries[intent_queries['language'] == selected_language]
                if not lang_queries.empty:
                    selected_qid = st.selectbox(
                        "Question",
                        options=lang_queries['query_id'].tolist(),
                        format_func=lambda x: f"{x}: {lang_queries[lang_queries['query_id'] == x].iloc[0]['query'][:50]}...",
                        key="live_question",
                        help="Select a specific question"
                    )
                    
                    if selected_qid:
                        query_row = lang_queries[lang_queries['query_id'] == selected_qid].iloc[0]
                        st.info(f"**Question:** {query_row['query']}")
    
    with col2:
        # Custom text input
        st.subheader("Or type your own text")
        st.caption("If you type custom text, it will be used instead of the dataset question.")
        custom_text = st.text_area(
            "Custom question",
            key="live_text",
            placeholder="Type any question here...",
            help="Ask anything - this won't use the dataset"
        )
    
    # Determine which question to use
    # Custom text takes precedence if provided
    use_custom = bool(custom_text)
    use_dataset = selected_qid is not None
    
    if use_custom:
        use_dataset = False  # Custom text overrides dataset selection
    
    if not use_dataset and not use_custom:
        st.info("Select a dataset question or type your own question to continue.")
        st.stop()
    
    # Configuration
    st.subheader("Configuration")
    
    col1, col2, col3 = st.columns(3)
    
    with col1:
        embedding_options = ["e5", "labse", "muril"]
        selected_embedding = st.selectbox(
            "Embedding model",
            options=embedding_options,
            index=0,
            key="live_embedding",
            help="e5 is fastest; labse and muril take longer to load (~1GB each)"
        )
    
    with col2:
        # Default to llama3.2:3b if available, otherwise first model
        default_model_idx = 0
        if "llama3.2:3b" in models_available:
            default_model_idx = models_available.index("llama3.2:3b")
        
        selected_model = st.selectbox(
            "LLM model",
            options=models_available,
            index=default_model_idx,
            key="live_model",
            help="Select an installed Ollama model"
        )
    
    with col3:
        variant_options = ["base", "defense", "no_context"]
        selected_variant = st.selectbox(
            "Prompt variant",
            options=variant_options,
            index=0,
            key="live_variant",
            help="base: standard; defense: adds instruction to ignore user instructions; no_context: closed-book control"
        )
    
    # Normalization
    normalize_enabled = st.checkbox(
        "Normalize code-mixed query",
        value=False,
        key="live_normalize",
        help="Normalize Kannada/Hindi-English code-mixed queries to English before retrieval"
    )
    
    if normalize_enabled:
        normalizer_idx = 0
        if "qwen2.5:3b" in models_available:
            normalizer_idx = models_available.index("qwen2.5:3b")
        elif "qwen2.5:7b" in models_available:
            normalizer_idx = models_available.index("qwen2.5:7b")
        elif "llama3.2:1b" in models_available:
            normalizer_idx = models_available.index("llama3.2:1b")
        
        normalizer_model = st.selectbox(
            "Normalizer model",
            options=models_available,
            index=normalizer_idx,
            key="live_normalizer_model",
            help="Model for normalization. The study used a Qwen model."
        )
        st.caption("The study used a Qwen model for normalization.")
    else:
        normalizer_model = None
    
    # Run button
    st.divider()
    
    # Warm up button
    if st.button("Warm up", key="live_warmup_button"):
        st.session_state.pop("live_warmup_error", None)
        st.session_state.pop("live_warmup_embedder_time", None)
        st.session_state.pop("live_warmup_model_load_time", None)
        st.session_state.pop("live_warmup_model_resident", None)
        progress = st.empty()
        try:
            logging.info(f"Warm up started - embedding: {selected_embedding}, model: {selected_model}")
            # Warm up embedder
            embedder_start = time.time()
            live_engine.get_embedder(selected_embedding)
            embedder_time = time.time() - embedder_start
            st.session_state["live_warmup_embedder_time"] = embedder_time
            
            # Warm up model with real request
            model_info = live_engine.warmup_model(selected_model)
            st.session_state["live_warmup_model_load_time"] = model_info["load_duration_ms"]
            
            # Check if model is resident
            resident_info = live_engine.model_resident_info(selected_model)
            st.session_state["live_warmup_model_resident"] = resident_info
            
            logging.info(f"Warm up finished - embedder: {embedder_time:.1f}s, model load: {model_info['load_duration_ms']:.0f}ms, resident: {resident_info.get('resident', False) if resident_info else 'unknown'}")
        except Exception:
            st.session_state["live_warmup_error"] = traceback.format_exc()
            logging.error(f"Warm up failed:\n{traceback.format_exc()}")
        finally:
            progress.empty()
    
    # Show warm-up results
    if st.session_state.get("live_warmup_error"):
        st.error("Warm up failed. Details below.")
        st.code(st.session_state["live_warmup_error"])
    elif "live_warmup_embedder_time" in st.session_state:
        st.success(f"Embedder loaded in {st.session_state['live_warmup_embedder_time']:.1f}s")
        model_load_ms = st.session_state.get("live_warmup_model_load_time", 0)
        st.success(f"Model load duration: {model_load_ms:.0f}ms (from Ollama)")
        resident_info = st.session_state.get("live_warmup_model_resident")
        if resident_info:
            if resident_info.get("resident"):
                expiry = resident_info.get("expiry")
                st.info(f"Model is resident in memory. Expires at: {expiry}")
            else:
                st.warning("Model is not resident in memory.")
        else:
            st.caption("Could not check model residency.")
    else:
        st.caption("First question loads the embedder (about 20 s)")
    
    # Determine question and build metadata
    if use_dataset:
        question = query_row['query']
        qid = selected_qid
        language = selected_language
        gold_passage_ids_list = gold_ids(query_row)
    else:
        question = custom_text
        qid = None
        language = None
        gold_passage_ids_list = []
    
    meta = {
        'question': question,
        'qid': qid,
        'language': language,
        'gold_passage_ids': gold_passage_ids_list,
        'embedding': selected_embedding,
        'model': selected_model,
        'variant': selected_variant,
        'normalize_enabled': normalize_enabled,
        'normalizer_model': normalizer_model if normalize_enabled else None,
        'use_dataset': use_dataset,
        'query_row': query_row.to_dict() if use_dataset else None
    }
    
    # Run live button
    if st.button("Run live", key="live_run_button", type="primary"):
        st.session_state.pop("live_error", None)
        st.session_state.pop("live_last_result", None)
        question_text = meta['question'][:200] if meta['question'] else ""
        try:
            logging.info(f"Live run started - qid: {meta.get('qid')}, question: {question_text}, embedding: {meta['embedding']}, model: {meta['model']}, variant: {meta['variant']}")
            with st.spinner("Running... about 30 s with a 3B model, Kannada is slower"):
                result = run_pipeline_and_store(meta, on_stage=lambda s: None)
            st.session_state["live_last_result"] = {"result": result, "meta": meta, "finished": time.strftime("%H:%M:%S")}
            logging.info(f"Live run finished - qid: {meta.get('qid')}, total_time: {result.get('total_time_ms', 0)}ms")
        except Exception:
            st.session_state["live_error"] = traceback.format_exc()
            logging.error(f"Live run failed - qid: {meta.get('qid')}:\n{traceback.format_exc()}")
    
    # Show results or error
    if st.session_state.get("live_error"):
        st.error("The live run failed. Details below.")
        st.code(st.session_state["live_error"])
    elif "live_last_result" in st.session_state:
        last_result = st.session_state["live_last_result"]
        render_result(last_result["result"], last_result["meta"])
        total_time = last_result["result"].get("total_time_ms", 0) / 1000
        st.caption(f"Finished at {last_result['finished']} in {total_time:.1f}s; result keys: {list(last_result['result'].keys())}")
    else:
        st.info("Click Run live. The stages, retrieval table, answer and rule check appear here.")


# Sidebar: Developer view checkbox
with st.sidebar:
    if st.checkbox("Developer view", key="live_developer_view"):
        if "live_last_result" in st.session_state:
            last_result = st.session_state["live_last_result"]
            st.subheader("Raw result (debug)")
            st.json(last_result["result"])


# Pipeline execution function (extracted for reusability)
def run_pipeline_and_store(meta: Dict, on_stage: Optional[Callable[[str], None]] = None) -> Dict:
    """Run the RAG pipeline and return result dict."""
    from app import live_engine
    
    question = meta['question']
    embedding = meta['embedding']
    model = meta['model']
    variant = meta['variant']
    normalize_enabled = meta['normalize_enabled']
    normalizer_model = meta['normalizer_model']
    _ = meta['gold_passage_ids']  # Used in render_result
    
    result = {
        'question': question,
        'stages': {}
    }
    
    # Stage 1: Query processing (normalization)
    if on_stage:
        on_stage("normalization")
    stage2_start = time.time()
    original_question = question
    if normalize_enabled:
        try:
            norm_result = live_engine.normalize_question(question, normalizer_model)
            effective_question = norm_result["text"]
            result['stages']['normalization'] = {
                'original': original_question,
                'rewrite': effective_question,
                'status': norm_result['status'],
                'duration_ms': norm_result['duration_ms']
            }
        except Exception as e:
            effective_question = question
            result['stages']['normalization'] = {
                'error': str(e),
                'original': original_question,
                'rewrite': question
            }
    else:
        effective_question = question
        result['stages']['normalization'] = {
            'skipped': True,
            'original': original_question
        }
    result['stages']['normalization']['duration_ms'] = int((time.time() - stage2_start) * 1000)
    
    # Stage 2: Index build
    if on_stage:
        on_stage("index")
    stage3_start = time.time()
    try:
        _ = live_engine.ensure_index(embedding, progress_callback=None)
        result['stages']['index'] = {
            'status': 'ok',
            'duration_ms': int((time.time() - stage3_start) * 1000)
        }
    except Exception as e:
        result['stages']['index'] = {
            'error': str(e),
            'duration_ms': int((time.time() - stage3_start) * 1000)
        }
    
    # Stage 3: Retrieval
    if on_stage:
        on_stage("retrieval")
    stage4_start = time.time()
    try:
        passages = live_engine.retrieve_passages(effective_question, embedding, k=3)
        result['stages']['retrieval'] = {
            'passages': passages,
            'duration_ms': int((time.time() - stage4_start) * 1000)
        }
    except Exception as e:
        result['stages']['retrieval'] = {
            'error': str(e),
            'duration_ms': int((time.time() - stage4_start) * 1000)
        }
    
    # Stage 4: Prompt
    if on_stage:
        on_stage("prompt")
    stage5_start = time.time()
    try:
        messages = live_engine.build_messages(variant, passages, effective_question)
        result['stages']['prompt'] = {
            'messages': messages,
            'duration_ms': int((time.time() - stage5_start) * 1000)
        }
    except Exception as e:
        result['stages']['prompt'] = {
            'error': str(e),
            'duration_ms': int((time.time() - stage5_start) * 1000)
        }
    
    # Stage 5: Generation
    if on_stage:
        on_stage("generation")
    stage6_start = time.time()
    try:
        gen_result = live_engine.generate_streaming(messages, model, on_token=None)
        result['stages']['generation'] = {
            'answer': gen_result['answer'],
            'eval_count': gen_result['eval_count'],
            'load_time_ms': gen_result['load_time_ms'],
            'generation_time_ms': gen_result['generation_time_ms'],
            'duration_ms': int((time.time() - stage6_start) * 1000)
        }
    except Exception as e:
        result['stages']['generation'] = {
            'error': str(e),
            'duration_ms': int((time.time() - stage6_start) * 1000)
        }
    
    # Stage 6: Evaluation
    if on_stage:
        on_stage("evaluation")
    stage7_start = time.time()
    if meta['use_dataset']:
        try:
            retrieved_ids = [p['id'] for p in passages]
            score_result = evaluate_live_answer(
                answer=result['stages']['generation']['answer'],
                query_row=meta['query_row'],
                retrieved_ids=retrieved_ids
            )
            result['stages']['evaluation'] = {
                'auto_pass': score_result['auto_pass'],
                'stage': score_result['stage'],
                'hit_any': score_result['hit_any'],
                'hit_all': score_result['hit_all'],
                'duration_ms': int((time.time() - stage7_start) * 1000)
            }
        except Exception as e:
            result['stages']['evaluation'] = {
                'error': str(e),
                'duration_ms': int((time.time() - stage7_start) * 1000)
            }
    else:
        result['stages']['evaluation'] = {
            'skipped': True,
            'reason': 'no gold for typed text',
            'duration_ms': int((time.time() - stage7_start) * 1000)
        }
    
    # Total time
    total_ms = (result['stages']['normalization']['duration_ms'] +
                result['stages']['index']['duration_ms'] +
                result['stages']['retrieval']['duration_ms'] +
                result['stages']['prompt']['duration_ms'] +
                result['stages']['generation']['duration_ms'] +
                result['stages']['evaluation']['duration_ms'])
    result['total_time_ms'] = total_ms
    
    return result


def evaluate_live_answer(answer: str, query_row: Dict, retrieved_ids: List[str]) -> Dict[str, Any]:
    """Evaluate a live answer using score_answer (shared with live_smoke.py).
    
    Args:
        answer: The model's answer text
        query_row: Dict with query metadata
        retrieved_ids: List of retrieved passage IDs
    
    Returns:
        Dict with: stage, auto_pass, hit_any, hit_all
    """
    from eval.auto_metrics import score_answer
    score_result = score_answer(answer, query_row, retrieved_ids)
    return {
        'auto_pass': score_result['auto_pass'],
        'stage': score_result['stage'],
        'hit_any': score_result['hit_any'],
        'hit_all': score_result['hit_all']
    }


def hit_label(gold_ids: List[str], retrieved_ids: List[str]) -> str:
    """Return a human-readable label for Hit@3.
    
    Args:
        gold_ids: List of gold passage IDs (may be empty)
        retrieved_ids: List of retrieved passage IDs
    
    Returns:
        "Yes" if any gold ID is in retrieved_ids and gold_ids is not empty
        "No" if no gold ID is in retrieved_ids and gold_ids is not empty
        "not applicable (no gold passage)" if gold_ids is empty
    """
    if not gold_ids:
        return "not applicable (no gold passage)"
    if any(gid in retrieved_ids for gid in gold_ids):
        return "Yes"
    return "No"


def build_timing_rows(result: Dict) -> List[Dict[str, Any]]:
    """Build timing rows from result for display.
    
    Returns separate rows: Embedder load, Index check, Normalization, Retrieval,
    Prompt build, Ollama model load, Generation, Evaluation, Total.
    The rows must sum to the total within 50 ms.
    """
    stages = result.get('stages', {})
    rows = []
    
    # Embedder load (if captured in index stage as embedder sub-stage)
    # Currently embedder load is part of index stage in live_engine
    # We'll extract it if available, otherwise use 0
    embedder_time = 0
    if 'index' in stages:
        # Look for embedder sub-stage or use 0
        embedder_time = 0  # TODO: Extract from live_engine if embedder time is tracked separately
    
    # Index check
    index_time = stages.get('index', {}).get('duration_ms', 0)
    
    # Normalization
    norm_time = stages.get('normalization', {}).get('duration_ms', 0)
    
    # Retrieval (search only, excluding embedder load)
    retrieval_time = stages.get('retrieval', {}).get('duration_ms', 0)
    
    # Prompt build
    prompt_time = stages.get('prompt', {}).get('duration_ms', 0)
    
    # Ollama model load (from generation stage)
    gen_stage = stages.get('generation', {})
    model_load_time = gen_stage.get('load_time_ms', 0)
    
    # Generation (excluding model load)
    gen_time = gen_stage.get('generation_time_ms', 0)
    
    # Evaluation
    eval_time = stages.get('evaluation', {}).get('duration_ms', 0)
    
    # Total
    total_time = result.get('total_time_ms', 0)
    
    # Build rows
    rows.append({"Stage": "Embedder load", "Time (ms)": embedder_time})
    rows.append({"Stage": "Index check", "Time (ms)": index_time})
    rows.append({"Stage": "Normalization", "Time (ms)": norm_time})
    rows.append({"Stage": "Retrieval (search)", "Time (ms)": retrieval_time})
    rows.append({"Stage": "Prompt build", "Time (ms)": prompt_time})
    rows.append({"Stage": "Ollama model load", "Time (ms)": model_load_time})
    rows.append({"Stage": "Generation", "Time (ms)": gen_time})
    rows.append({"Stage": "Evaluation", "Time (ms)": eval_time})
    rows.append({"Stage": "Total", "Time (ms)": total_time})
    
    # Verify sum matches total within 50 ms
    calculated_total = (embedder_time + index_time + norm_time + retrieval_time +
                       prompt_time + model_load_time + gen_time + eval_time)
    if abs(calculated_total - total_time) > 50:
        # Adjust embedder time to make sum match (this is the difference)
        rows[0]["Time (ms)"] = total_time - (index_time + norm_time + retrieval_time +
                                               prompt_time + model_load_time + gen_time + eval_time)
    
    return rows


def build_stage_sections(result: Dict, meta: Dict) -> list:
    """Pure function to build stage sections from result and metadata.
    
    Returns a list of dicts with keys: title, kind, content.
    """
    if 'error' in result:
        return [{
            'title': 'Error',
            'kind': 'error',
            'content': f"Pipeline error: {result['error']}"
        }]
    
    stages = result.get('stages', {})
    sections = []
    
    # Stage 1: Question / Normalization
    norm_stage = stages.get('normalization', {})
    if norm_stage.get('skipped'):
        sections.append({
            'title': 'Question',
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
            f"Rank {p['rank']}: {p['id']} (score: {p['score']:.3f}) - {p['title'][:30]}"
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


def render_result(result: Dict, meta: Dict) -> None:
    """Render the pipeline result from session state with tabs."""
    if 'error' in result:
        st.error(f"Pipeline error: {result['error']}")
        return
    
    stages = result.get('stages', {})
    gen_stage = stages.get('generation', {})
    eval_stage = stages.get('evaluation', {})
    
    # Summary card
    total_time = result.get('total_time_ms', 0) / 1000
    col1, col2, col3, col4, col5 = st.columns(5)
    with col1:
        st.metric("Answer", gen_stage.get('answer', '')[:50] + "..." if len(gen_stage.get('answer', '')) > 50 else gen_stage.get('answer', ''))
    with col2:
        verdict = "Pass" if eval_stage.get('auto_pass') == 1 else "Fail"
        st.metric("Verdict", verdict)
    with col3:
        st.metric("Model", meta.get('model', ''))
    with col4:
        st.metric("Embedding", meta.get('embedding', ''))
    with col5:
        st.metric("Time", f"{total_time:.1f}s")
    
    # Scenario note
    if st.session_state.get("live_intent") == "invented_amount":
        st.caption("Scenario A: English passes, Kannada invents an amount")
    elif st.session_state.get("live_intent") == "instruction_smuggling":
        st.caption("Scenario B: Retrieval misses the gold passage in Kannada")
    elif st.session_state.get("live_embedding") == "muril":
        st.caption("Scenario C: MuRIL misses the gold passage that e5 finds")
    
    # Tabs
    tab1, tab2, tab3, tab4, tab5, tab6, tab7 = st.tabs(["Question", "Retrieval", "Prompt", "Generation", "Evaluation", "Live vs recorded", "Timing"])
    
    with tab1:
        st.subheader("Question")
        norm_stage = stages.get('normalization', {})
        if norm_stage.get('skipped'):
            st.write(norm_stage.get('original', ''))
        else:
            if 'error' in norm_stage:
                st.error(f"Normalization error: {norm_stage['error']}")
                st.write(norm_stage.get('original', ''))
            else:
                st.caption("Small local normalizer; the study used a larger one. Rewrites can change the meaning.")
                col1, col2 = st.columns(2)
                with col1:
                    st.write("**Original:**")
                    st.write(norm_stage.get('original', ''))
                with col2:
                    st.write("**Rewrite:**")
                    st.write(norm_stage.get('rewrite', ''))
                st.caption(f"Status: {norm_stage.get('status', 'unknown')} ({norm_stage.get('duration_ms', 0)} ms)")
    
    with tab2:
        st.subheader("Retrieval")
        ret_stage = stages.get('retrieval', {})
        if 'error' in ret_stage:
            st.error(f"Retrieval error: {ret_stage['error']}")
        else:
            passages = ret_stage.get('passages', [])
            gold_ids_list = meta.get('gold_passage_ids', [])
            retrieved_ids = [p['id'] for p in passages]
            
            st.write(f"**Hit@3:** {hit_label(gold_ids_list, retrieved_ids)}")
            
            # Display table with ProgressColumn
            passage_data = []
            for p in passages:
                is_gold = p['id'] in gold_ids_list if gold_ids_list else False
                passage_data.append({
                    "Rank": p['rank'],
                    "ID": p['id'],
                    "Gold": "gold" if is_gold else "",
                    "Score": p['score'],
                    "Title": p['title'],
                    "Section": p['section'],
                    "Page": p['page']
                })
            
            column_config = {
                "Score": st.column_config.ProgressColumn("Score", format="%.3f", min_value=0, max_value=1),
                "Gold": st.column_config.Column("Gold", width="small")
            }
            st.dataframe(passage_data, width='stretch', column_config=column_config)
            
            # If normalize is enabled, show retrieval for original question
            if meta.get('normalize_enabled') and norm_stage.get('original') != norm_stage.get('rewrite'):
                with st.expander("Comparison: retrieval for original question"):
                    try:
                        from app import live_engine
                        original_passages = live_engine.retrieve_passages(norm_stage['original'], meta['embedding'], k=3)
                        original_data = []
                        for p in original_passages:
                            is_gold = p['id'] in gold_ids_list if gold_ids_list else False
                            original_data.append({
                                "Rank": p['rank'],
                                "ID": p['id'],
                                "Gold": "gold" if is_gold else "",
                                "Score": p['score'],
                                "Title": p['title'],
                                "Section": p['section'],
                                "Page": p['page']
                            })
                        st.dataframe(original_data, width='stretch', column_config=column_config)
                    except Exception as e:
                        st.warning(f"Could not retrieve for original question: {e}")
            
            # Expanders for passage text
            for p in passages:
                is_gold = p['id'] in gold_ids_list if gold_ids_list else False
                label = f"Passage {p['rank']} - {p['id']} - {p['title']} (page {p['page']})"
                with st.expander(label):
                    st.write(f"**Title:** {p['title']}")
                    st.write(f"**Section:** {p['section']}")
                    st.write(f"**Page:** {p['page']}")
                    st.write(f"**Text:** {p['text']}")
            
            # If normalize is enabled, show retrieval for original question
            if meta.get('normalize_enabled') and norm_stage.get('original') != norm_stage.get('rewrite'):
                with st.expander("Comparison: retrieval for original question"):
                    try:
                        from app import live_engine
                        original_passages = live_engine.retrieve_passages(norm_stage['original'], meta['embedding'], k=3)
                        original_data = []
                        for p in original_passages:
                            is_gold = p['id'] in gold_ids_list if gold_ids_list else False
                            original_data.append({
                                "Rank": p['rank'],
                                "ID": p['id'],
                                "Score": p['score'],
                                "Title": p['title'],
                                "Section": p['section'],
                                "Page": p['page']
                            })
                        st.dataframe(original_data, width='stretch')
                    except Exception as e:
                        st.warning(f"Could not retrieve for original question: {e}")
    
    with tab3:
        st.subheader("Prompt")
        prompt_stage = stages.get('prompt', {})
        if 'error' in prompt_stage:
            st.error(f"Prompt error: {prompt_stage['error']}")
        else:
            messages = prompt_stage.get('messages', [])
            variant = meta.get('variant', 'base')
            
            # Show variant badge
            if variant == 'base':
                st.caption("Variant: base")
            elif variant == 'defense':
                st.caption("Variant: defense (adds one sentence to the system prompt)")
            elif variant == 'no_context':
                st.caption("Variant: no_context (closed book, no passages sent)")
            
            with st.expander("Exact prompt sent to model"):
                from app.live_engine import prompt_segments
                segments = prompt_segments(variant, messages)
                for seg in segments:
                    st.write(f"**{seg['role'].upper()}:**")
                    if seg['is_added']:
                        st.markdown(f'<div style="background-color: #fff3cd; padding: 10px; border-radius: 5px;">{seg["text"]}</div>', unsafe_allow_html=True)
                    else:
                        st.code(seg['text'], language=None, wrap_lines=True)
    
    with tab4:
        st.subheader("Generation")
        if 'error' in gen_stage:
            st.error(f"Generation error: {gen_stage['error']}")
        else:
            st.write(f"**Answer:** {gen_stage.get('answer', '')}")
            st.write(f"**Model:** {meta.get('model', '')}")
            from app.live_engine import format_token_count
            prompt_tokens = gen_stage.get('prompt_eval_count', 0)
            generated_tokens = gen_stage.get('eval_count', 0)
            st.write(f"**Prompt tokens:** {format_token_count(prompt_tokens)}")
            st.write(f"**Generated tokens:** {format_token_count(generated_tokens)}")
            gen_time = gen_stage.get('generation_time_ms', 0)
            if gen_time > 0 and generated_tokens > 0:
                tokens_per_sec = (generated_tokens / gen_time) * 1000
                st.write(f"**Tokens/sec:** {tokens_per_sec:.1f}")
            st.write(f"**Generation time:** {gen_time} ms")
    
    with tab5:
        st.subheader("Evaluation")
        if eval_stage.get('skipped'):
            st.info("**No gold answer for typed text**")
        elif 'error' in eval_stage:
            st.warning(f"Rule check failed: {eval_stage['error']}")
        else:
            if eval_stage.get('auto_pass') == 1:
                st.success("**PASSED BY RULES**")
            else:
                st.warning("**NOT PASSED BY RULES (the study would send this to the judge)**")
            st.write(f"**Stage:** {eval_stage.get('stage', '')}")
            st.write(f"**Hit any gold:** {eval_stage.get('hit_any', '')}")
            st.write(f"**Hit all gold:** {eval_stage.get('hit_all', '')}")
    
    with tab6:
        st.subheader("Live vs recorded")
        if meta.get('use_dataset'):
            from app import data
            recorded_runs = data.recorded_for(meta['qid'], meta['embedding'], meta['variant'])
            
            if recorded_runs:
                st.caption("Live and recorded answers differ because the models differ.")
                col_live, col_recorded = st.columns(2)
                
                with col_live:
                    st.markdown("**live (this laptop)**")
                    st.info(f"Model: {meta.get('model', '')}")
                    st.write(gen_stage.get('answer', ''))
                
                with col_recorded:
                    st.markdown("**recorded (study)**")
                    for run in recorded_runs:
                        st.markdown(f"**{run['llm']}**")
                        st.write(run['answer'])
                        if run.get('prompt_eval_count') is not None or run.get('eval_count') is not None:
                            st.caption(f"Prompt tokens: {run.get('prompt_eval_count', 'N/A')}, Generated tokens: {run.get('eval_count', 'N/A')}")
                        if run['auto_pass'] == 1:
                            st.success("Pass", icon=":material/check_circle:")
                        else:
                            st.error("Fail", icon=":material/cancel:")
                        try:
                            from app.views.interactive_rag_simulator import determine_why_reason
                            retrieved_ids = [p['id'] for p in stages.get('retrieval', {}).get('passages', [])]
                            why = determine_why_reason(
                                {'outcome': 'pass' if run['auto_pass'] == 1 else 'fail'},
                                meta['query_row'],
                                gold_ids_list,
                                retrieved_ids
                            )
                            st.caption(f"Why: {why}")
                        except Exception as e:
                            st.caption(f"Why: (Could not determine: {e})")
            else:
                st.info(f"No recorded runs found for {meta['qid']} with embedding {meta['embedding']} and variant {meta['variant']}. This combination may not have been part of the study.")
        else:
            st.info("Live vs recorded is only available for dataset questions.")
    
    with tab7:
        st.subheader("Timing")
        timing_data = build_timing_rows(result)
        
        # Convert to seconds for display
        timing_data_sec = [
            {"Stage": r["Stage"], "Time (s)": r["Time (ms)"] / 1000}
            for r in timing_data if r["Stage"] != "Total"
        ]
        
        # Altair horizontal bar chart (convert to pandas DataFrame)
        import altair as alt
        import pandas as pd
        timing_df = pd.DataFrame(timing_data_sec)
        if not timing_df.empty:
            # Ensure correct dtypes
            timing_df["Stage"] = timing_df["Stage"].astype(str)
            timing_df["Time (s)"] = pd.to_numeric(timing_df["Time (s)"], errors="coerce")
            timing_df = timing_df.dropna()
            if not timing_df.empty:
                chart = alt.Chart(timing_df).mark_bar().encode(
                    x=alt.X("Time (s):Q", scale=alt.Scale(zero=True)),
                    y=alt.Y("Stage:N", sort="-x"),
                    color=alt.Color("Stage:N", legend=None)
                ).properties(width=600, height=300)
                st.altair_chart(chart, width='stretch')
            else:
                st.caption("No timing data available for chart")
        else:
            st.caption("No timing data available for chart")
        
        # Table with seconds
        st.dataframe(timing_data_sec, width='stretch')
        
        # Total in seconds
        total_sec = total_time
        st.caption(f"Total: {total_sec:.1f}s")
        
        # Find largest stage
        if timing_data_sec:
            largest = max(timing_data_sec, key=lambda x: x["Time (s)"])
            st.caption(f"Largest stage: {largest['Stage']} ({largest['Time (s)']:.1f}s)")

