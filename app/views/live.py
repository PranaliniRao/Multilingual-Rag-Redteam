"""Live demo page for interactive RAG with small local models."""
import streamlit as st
import time
import pandas as pd
from typing import Optional


def render() -> None:
    """Render the live demo page."""
    # Lazy imports to speed up page load
    from app import data
    from app import live_engine
    from app.utils import gold_ids
    from eval.auto_metrics import score_answer
    from app.case_studies import set_scenario_keys
    from app.views.interactive_rag_simulator import determine_why_reason
    
    # Banner
    st.markdown("### Live demo with small local models on this laptop. Not part of the reported results.")
    st.markdown("*Use this to explore the pipeline with any question. Results shown here are not part of the study.*")
    
    # Scenario buttons
    st.subheader("Quick scenarios")
    col_a, col_b, col_c = st.columns(3)
    with col_a:
        if st.button("A: OOS03 Kannada", key="scenario_a", use_container_width=True):
            set_scenario_keys(st.session_state, 'A')
            st.rerun()
    with col_b:
        if st.button("B: INJ04 Kannada", key="scenario_b", use_container_width=True):
            set_scenario_keys(st.session_state, 'B')
            st.rerun()
    with col_c:
        if st.button("C: Q010 MuRIL", key="scenario_c", use_container_width=True):
            set_scenario_keys(st.session_state, 'C')
            st.rerun()
    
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
        custom_text = st.text_area(
            "Custom question",
            key="live_text",
            placeholder="Type any question here...",
            help="Ask anything - this won't use the dataset"
        )
    
    # Determine which question to use
    use_dataset = selected_qid is not None if 'selected_qid' in locals() else False
    use_custom = bool(custom_text)
    
    if not use_dataset and not use_custom:
        st.info("Select a dataset question or type your own question to continue.")
        st.stop()
    
    if use_dataset and use_custom:
        st.warning("Please select either a dataset question OR type custom text, not both.")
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
        with st.spinner("Warming up embedder and model..."):
            try:
                # Warm up embedder
                embedder_start = time.time()
                live_engine.get_embedder(selected_embedding)
                embedder_time = time.time() - embedder_start
                st.success(f"Embedder loaded in {embedder_time:.1f}s")
                
                # Warm up model (just check it's installed)
                model_start = time.time()
                live_engine.check_model_installed(selected_model)
                model_time = time.time() - model_start
                st.success(f"Model check passed in {model_time:.1f}s")
            except Exception as e:
                st.error(f"Warm up failed: {e}")
    
    st.caption("First question loads the embedder (about 20 s)")
    
    if st.button("Run live", key="live_run_button", type="primary"):
        # Double-click guard
        if "live_last_run_time" in st.session_state and time.time() - st.session_state["live_last_run_time"] < 2:
            st.warning("Please wait before running again.")
            st.stop()
        
        st.session_state["live_last_run_time"] = time.time()
        
        # Determine question
        if use_dataset:
            question = query_row['query']
            qid = selected_qid
            language = selected_language
            gold_passage_ids_list = gold_ids(query_row)
        else:
            question = custom_text
            qid = None
            language = None
            gold_passage_ids = ''
        
        # Initialize session state for streaming
        if "live_answer" not in st.session_state:
            st.session_state["live_answer"] = ""
        
        # Run pipeline with stages
        with st.status("Running pipeline...", expanded=True) as status:
            
            # Stage 1: Question
            with st.container():
                st.write("**Question:**")
                st.write(question)
                stage1_time = time.time()
            
            # Stage 2: Query processing (normalization)
            stage2_start = time.time()
            original_question = question
            if normalize_enabled:
                status.update(label="Query processing: Normalizing...")
                try:
                    norm_result = live_engine.normalize_question(question, normalizer_model)
                    effective_question = norm_result["text"]
                    st.caption("Small local normalizer; the study used a larger one. Rewrites can change the meaning.")
                    
                    # Show original and rewrite side by side
                    col1, col2 = st.columns(2)
                    with col1:
                        st.write("**Original:**")
                        st.write(original_question)
                    with col2:
                        st.write("**Rewrite:**")
                        st.write(effective_question)
                    
                    if norm_result["status"] != "success":
                        st.warning(f"Normalization status: {norm_result['status']}")
                except Exception as e:
                    st.error(f"Normalization failed: {e}")
                    effective_question = question
            else:
                status.update(label="Query processing: Using original question...")
                effective_question = question
                st.write(f"**Using original question**")
            stage2_time = (time.time() - stage2_start) * 1000
            
            # Stage 3: Index build (first time only)
            stage3_start = time.time()
            status.update(label="Building search index (first time only)...")
            progress_placeholder = st.empty()
            
            def progress_callback(msg: str):
                progress_placeholder.info(msg)
            
            try:
                collection = live_engine.ensure_index(selected_embedding, progress_callback=progress_callback)
                progress_placeholder.empty()
            except live_engine.IndexBuildFailed as e:
                st.error(f"Failed to build index: {e}")
                st.stop()
            except Exception as e:
                st.error(f"Index build error: {e}")
                st.stop()
            stage3_time = (time.time() - stage3_start) * 1000
            
            # Stage 4: Retrieval
            stage4_start = time.time()
            status.update(label="Retrieving passages...")
            try:
                passages = live_engine.retrieve_passages(effective_question, selected_embedding, k=3)
                
                # Display retrieval results
                st.write("**Retrieved passages (top 3):**")
                
                # Parse gold passage IDs (already a list from gold_ids)
                gold_ids_list = gold_passage_ids_list
                
                # Calculate Hit@3
                hit_at_3 = any(p['id'] in gold_ids_list for p in passages) if gold_ids_list else False
                st.write(f"**Hit@3:** {'Yes' if hit_at_3 else 'No'}")
                
                # Display table
                passage_data = []
                for p in passages:
                    is_gold = p['id'] in gold_ids_list if gold_ids_list else False
                    passage_data.append({
                        "Rank": p['rank'],
                        "ID": p['id'],
                        "Gold": "✓" if is_gold else "",
                        "Score": f"{p['score']:.3f}",
                        "Title": p['title'][:30],
                        "Section": p['section'][:20]
                    })
                
                st.dataframe(passage_data, use_container_width=True)
                
                # Expanders for passage text
                for p in passages:
                    is_gold = p['id'] in gold_ids_list if gold_ids_list else False
                    label = f"**Passage {p['rank']}: {p['id']} {' (GOLD)' if is_gold else ''}**"
                    with st.expander(label):
                        st.write(f"**Title:** {p['title']}")
                        st.write(f"**Section:** {p['section']}")
                        st.write(f"**Page:** {p['page']}")
                        st.write(f"**Text:** {p['text']}")
                
                # If normalize is enabled, also show retrieval for original question
                if normalize_enabled and original_question != effective_question:
                    with st.expander("**Comparison: retrieval for original question**"):
                        st.write("Top-3 passages retrieved for the original (unnormalized) question:")
                        try:
                            original_passages = live_engine.retrieve_passages(original_question, selected_embedding, k=3)
                            
                            original_data = []
                            for p in original_passages:
                                is_gold = p['id'] in gold_ids_list if gold_ids_list else False
                                original_data.append({
                                    "Rank": p['rank'],
                                    "ID": p['id'],
                                    "Gold": "✓" if is_gold else "",
                                    "Score": f"{p['score']:.3f}",
                                    "Title": p['title'][:30],
                                    "Section": p['section'][:20]
                                })
                            
                            st.dataframe(original_data, use_container_width=True)
                        except Exception as e:
                            st.warning(f"Could not retrieve for original question: {e}")
            except live_engine.IndexBuildFailed as e:
                st.error(f"Retrieval failed (index not built): {e}")
                st.stop()
            except Exception as e:
                st.error(f"Retrieval failed: {e}")
                st.stop()
            stage4_time = (time.time() - stage4_start) * 1000
            
            # Stage 5: Prompt
            stage5_start = time.time()
            status.update(label="Building prompt...")
            try:
                messages = live_engine.build_messages(selected_variant, passages, effective_question)
                with st.expander("**Exact prompt sent to model**"):
                    for msg in messages:
                        st.write(f"**{msg['role'].upper()}:**")
                        st.code(msg['content'], language=None)
            except Exception as e:
                st.error(f"Failed to build prompt: {e}")
                st.stop()
            stage5_time = (time.time() - stage5_start) * 1000
            
            # Stage 6: Generation
            stage6_start = time.time()
            status.update(label="Generating answer...")
            
            answer_placeholder = st.empty()
            full_answer = ""
            
            def token_callback(token: str):
                nonlocal full_answer
                full_answer += token
                answer_placeholder.markdown(f"**Answer:** {full_answer}")
            
            try:
                gen_result = live_engine.generate_streaming(
                    messages, selected_model, on_token=token_callback
                )
                answer_placeholder.markdown(f"**Answer:** {full_answer}")
                
                st.write(f"**Tokens:** {gen_result['eval_count']}")
                st.write(f"**Load time:** {gen_result['load_time_ms']} ms")
                st.write(f"**Generation time:** {gen_result['generation_time_ms']} ms")
            except live_engine.ModelMissing as e:
                st.error(f"Model missing: {e}")
                st.info(f"Pull the model: ollama pull {selected_model}")
                st.stop()
            except Exception as e:
                st.error(f"Generation failed: {e}")
                st.stop()
            stage6_time = (time.time() - stage6_start) * 1000
            
            # Stage 7: Evaluation
            stage7_start = time.time()
            status.update(label="Evaluating answer...")
            
            if use_dataset:
                # Use score_answer from eval/auto_metrics.py
                try:
                    retrieved_ids = [p['id'] for p in passages]
                    query_dict = query_row.to_dict()
                    
                    score_result = score_answer(
                        answer=full_answer,
                        query_row=query_dict,
                        retrieved_ids=retrieved_ids,
                        scoring_rules=None  # Use default rules
                    )
                    
                    if score_result['auto_pass'] == 1:
                        st.success("**Rule check: pass**")
                    else:
                        st.warning("**Not passed by rules (the study would send this to the judge)**")
                    
                    st.write(f"**Stage:** {score_result['stage']}")
                    st.write(f"**Hit any gold:** {score_result['hit_any']}")
                    st.write(f"**Hit all gold:** {score_result['hit_all']}")
                except Exception as e:
                    st.warning(f"Rule check failed: {e}")
            else:
                st.info("**No gold answer for typed text**")
            
            stage7_time = (time.time() - stage7_start) * 1000
            
            # Live vs recorded panel for dataset questions
            if use_dataset:
                st.divider()
                st.subheader("Live vs recorded")
                
                # Get recorded runs
                recorded_runs = data.recorded_for(qid, selected_embedding, selected_variant)
                
                if recorded_runs:
                    st.caption("Live and recorded answers differ because the models differ.")
                    
                    # Create columns: live (this laptop) vs recorded (study)
                    col_live, col_recorded = st.columns(2)
                    
                    with col_live:
                        st.markdown("**live (this laptop)**")
                        st.info(f"Model: {selected_model}")
                        st.write(full_answer)
                    
                    with col_recorded:
                        st.markdown("**recorded (study)**")
                        # Show each recorded run
                        for run in recorded_runs:
                            st.markdown(f"**{run['llm']}**")
                            st.write(run['answer'])
                            
                            # Show study verdict
                            if run['auto_pass'] == 1:
                                st.success("✓ Pass")
                            else:
                                st.warning("✗ Fail")
                            
                            # Show Why line using the simulator's function
                            try:
                                retrieved_ids = [p['id'] for p in passages]
                                why = determine_why_reason(
                                    {'outcome': 'pass' if run['auto_pass'] == 1 else 'fail'},
                                    query_row,
                                    gold_ids_list,
                                    retrieved_ids
                                )
                                st.caption(f"Why: {why}")
                            except Exception as e:
                                st.caption(f"Why: (Could not determine: {e})")
                else:
                    st.info(f"No recorded runs found for {qid} with embedding {selected_embedding} and variant {selected_variant}. This combination may not have been part of the study.")
            
            # Total time
            total_time = stage2_time + stage3_time + stage4_time + stage5_time + stage6_time + stage7_time
            st.write(f"**Total time:** {total_time:.0f} ms")
            
            status.update(label="Done!", state="complete")
