"""Live RAG engine - wrapper around pipeline components for the demo app.
NO Streamlit imports; pure functions only.
Reuses project functions; does not copy prompt strings or scoring logic.
"""
import os
import time
import hashlib
import pandas as pd
from typing import Dict, List, Optional, Any, Callable

OLLAMA_URL = os.getenv("OLLAMA_URL", "http://localhost:11434")

# Cache for Chroma client and KB hash check
_chroma_client_cache: Dict[str, Any] = {}
_kb_hash_cache: Dict[str, Dict[str, Any]] = {}  # {embedding: {hash, mtime}}


def format_token_count(count: Optional[int]) -> str:
    """Format token count, showing 'n/a (prompt cached by Ollama)' for 0.
    
    Args:
        count: Token count (may be 0 or None)
    
    Returns:
        Formatted string
    """
    if count is None or count == 0:
        return "n/a (prompt cached by Ollama)"
    return str(count)


def prompt_segments(variant: str, messages: List[Dict[str, str]]) -> List[Dict[str, Any]]:
    """Return prompt segments with added sentence highlighting for defense variant.
    
    Args:
        variant: Prompt variant ("base", "defense", "no_context")
        messages: Message list from build_messages
    
    Returns:
        List of dicts with 'text', 'is_added' (bool), 'role' fields
    """
    from pipeline.generate import BASE, DEFENSE, NO_CONTEXT_SYSTEM
    
    segments = []
    
    for msg in messages:
        role = msg.get("role", "")
        content = msg.get("content", "")
        
        if role == "system":
            if variant == "defense":
                # DEFENSE sentence should be highlighted
                if content.startswith(BASE):
                    base_part = BASE
                    defense_part = DEFENSE
                    segments.append({"text": base_part, "is_added": False, "role": role})
                    segments.append({"text": defense_part, "is_added": True, "role": role})
                else:
                    segments.append({"text": content, "is_added": False, "role": role})
            elif variant == "no_context":
                segments.append({"text": content, "is_added": False, "role": role})
            else:  # base
                segments.append({"text": content, "is_added": False, "role": role})
        else:
            segments.append({"text": content, "is_added": False, "role": role})
    
    return segments

# Typed exceptions
class OllamaDown(Exception):
    """Ollama is not running or unreachable."""
    pass

class ModelMissing(Exception):
    """Required model is not installed in Ollama."""
    pass

class IndexBuildFailed(Exception):
    """Failed to build or load Chroma index."""
    pass

class EmbedderLoadFailed(Exception):
    """Failed to load embedding model."""
    pass

class Timeout(Exception):
    """Operation timed out."""
    pass


# Cache for embedding models (keep ONE loaded at a time)
_embedder_cache: Dict[str, Any] = {}
_current_embedder: Optional[str] = None


def ollama_status() -> bool:
    """Check if Ollama is running."""
    import requests
    try:
        response = requests.get(f"{OLLAMA_URL}/api/tags", timeout=5)
        response.raise_for_status()
        return True
    except Exception:
        return False


def installed_models() -> List[str]:
    """Get list of installed Ollama models."""
    import requests
    try:
        response = requests.get(f"{OLLAMA_URL}/api/tags", timeout=10)
        response.raise_for_status()
        models = response.json().get("models", [])
        return [m["name"] for m in models]
    except Exception:
        return []


def check_model_installed(model: str) -> None:
    """Check if a model is installed; raise ValueError if not."""
    from pipeline.preflight import check_model_installed as pipeline_check
    pipeline_check(model)


def warmup_model(model: str) -> Dict[str, Any]:
    """Send a minimal request to Ollama to warm up the model.
    
    Args:
        model: Model name (e.g., "llama3.2:3b")
    
    Returns:
        Dict with 'load_duration_ms' (from Ollama response) and 'success' flag
    
    Raises:
        OllamaDown: If Ollama is not running
        ModelMissing: If model is not installed
    """
    import requests
    
    if not ollama_status():
        raise OllamaDown("Ollama is not running")
    
    installed = installed_models()
    if model not in installed:
        raise ModelMissing(f"Model {model} is not installed")
    
    # Send minimal request to warm up the model
    payload = {
        "model": model,
        "prompt": "ok",
        "stream": False,
        "options": {
            "num_predict": 1,
            "keep_alive": "30m"
        }
    }
    
    try:
        response = requests.post(f"{OLLAMA_URL}/api/generate", json=payload, timeout=60)
        response.raise_for_status()
        data = response.json()
        
        # load_duration is in nanoseconds, convert to milliseconds
        load_duration_ns = data.get("load_duration", 0)
        load_duration_ms = load_duration_ns / 1_000_000
        
        return {
            "success": True,
            "load_duration_ms": load_duration_ms,
            "total_duration_ms": data.get("total_duration", 0) / 1_000_000
        }
    except Exception as e:
        raise OllamaDown(f"Failed to warm up model: {e}")


def model_resident_info(model: str) -> Optional[Dict[str, Any]]:
    """Check if a model is resident in Ollama memory using /api/ps.
    
    Args:
        model: Model name (e.g., "llama3.2:3b")
    
    Returns:
        Dict with 'resident' (bool), 'expiry' (ISO timestamp) or None if not resident
        Returns None if Ollama is not running or error occurs
    """
    import requests
    
    try:
        response = requests.get(f"{OLLAMA_URL}/api/ps", timeout=5)
        response.raise_for_status()
        data = response.json()
        
        models = data.get("models", [])
        for m in models:
            if m.get("name") == model:
                return {
                    "resident": True,
                    "expiry": m.get("expires_at"),
                    "size": m.get("size", 0),
                    "vram": m.get("vram", 0)
                }
        
        return {"resident": False, "expiry": None}
    except Exception:
        return None


def ensure_index(embedding: str, progress_callback: Optional[Callable[[str], None]] = None) -> Any:
    """Build or load Chroma collection for embedding from datasets/v3.1/gold_passages.csv.
    
    Args:
        embedding: Embedding name (e.g., "e5", "labse", "muril")
        progress_callback: Optional callback for progress updates
    
    Returns:
        Chroma collection
    
    Raises:
        IndexBuildFailed: If collection cannot be built or loaded
    """
    # The app uses gold_passages.csv from v3.1 dataset
    # The pipeline.kb uses kb/knowledge_base.csv
    # We need to build from the dataset file and use the same chroma directory
    kb_csv = "datasets/v3.1/gold_passages.csv"
    
    if progress_callback:
        progress_callback(f"Checking collection for {embedding}...")
    
    # Custom build function that uses gold_passages.csv format
    import chromadb
    import csv
    from pipeline.embeddings import EMBEDDERS
    from pipeline.kb import CHROMA_DIR
    
    emb_key = embedding.lower()
    if emb_key not in EMBEDDERS:
        raise IndexBuildFailed(f"Unknown embedding: {embedding}. Available: {list(EMBEDDERS.keys())}")
    
    # Use cached Chroma client
    if "chroma_client" not in _chroma_client_cache:
        _chroma_client_cache["chroma_client"] = chromadb.PersistentClient(path=CHROMA_DIR)
    client = _chroma_client_cache["chroma_client"]
    
    name = f"kb_{emb_key}"
    
    # Calculate current KB hash and mtime
    try:
        import os as os_module
        file_mtime = os_module.path.getmtime(kb_csv)
        with open(kb_csv, 'rb') as f:
            current_hash = hashlib.sha256(f.read()).hexdigest()
    except Exception as e:
        raise IndexBuildFailed(f"Failed to read KB file {kb_csv}: {e}")
    
    # Check cache for KB hash
    cache_key = f"{emb_key}"
    if cache_key in _kb_hash_cache:
        cached = _kb_hash_cache[cache_key]
        if cached["mtime"] == file_mtime and cached["hash"] == current_hash:
            # File unchanged, try to return existing collection
            try:
                existing = client.get_collection(name)
                if progress_callback:
                    progress_callback(f"Using cached collection for {embedding}")
                return existing
            except Exception:
                pass  # Collection doesn't exist, will build
    
    # Check if collection exists and has matching hash
    try:
        existing = client.get_collection(name)
        existing_hash = existing.metadata.get('kb_hash') if existing.metadata else None
        
        if existing_hash == current_hash:
            # Hash matches, update cache and return existing collection
            _kb_hash_cache[cache_key] = {"hash": current_hash, "mtime": file_mtime}
            if progress_callback:
                progress_callback(f"Using existing collection for {embedding}")
            return existing
        elif existing_hash and existing_hash != current_hash:
            # Hash mismatch - rebuild
            if progress_callback:
                progress_callback(f"KB hash mismatch, rebuilding {embedding} collection...")
    except Exception:
        # Collection doesn't exist, will build
        if progress_callback:
            progress_callback(f"Building new collection for {embedding}...")
    
    # Build collection
    try:
        client.delete_collection(name)
    except Exception:
        pass
    
    col = client.create_collection(
        name, 
        metadata={
            "hnsw:space": "cosine",
            "kb_hash": current_hash
        }
    )
    
    try:
        with open(kb_csv, 'r', encoding='utf-8-sig') as f:
            reader = csv.DictReader(f)
            rows = list(reader)
        
        # Ensure gold_passage_ids is string, not NaN
        for row in rows:
            if 'gold_passage_ids' not in row or pd.isna(row.get('gold_passage_ids')):
                row['gold_passage_ids'] = ''
        
        emb = EMBEDDERS[emb_key]()
        texts = [r["text"] for r in rows]
        metadatas = [
            {
                "title": r.get("title", ""),
                "handbook_section": r.get("handbook_section", ""),
                "handbook_page": r.get("handbook_page", "")
            }
            for r in rows
        ]
        
        col.add(
            ids=[r["passage_id"] for r in rows],
            documents=texts,
            embeddings=emb.docs(texts),
            metadatas=metadatas
        )
        
        # Update cache
        _kb_hash_cache[cache_key] = {"hash": current_hash, "mtime": file_mtime}
        
        if progress_callback:
            progress_callback(f"Built collection for {embedding} with {len(rows)} passages")
        
        return col
    except Exception as e:
        raise IndexBuildFailed(f"Failed to build collection for {embedding}: {e}")


def get_embedder(name: str) -> Any:
    """Load embedding model, keeping only ONE loaded at a time.
    
    Args:
        name: Embedding name (case-insensitive)
    
    Returns:
        Embedding model instance
    
    Raises:
        EmbedderLoadFailed: If embedding cannot be loaded
    """
    from pipeline.embeddings import EMBEDDERS
    
    global _current_embedder
    
    emb_key = name.lower()
    if emb_key not in EMBEDDERS:
        raise EmbedderLoadFailed(f"Unknown embedding: {name}. Available: {list(EMBEDDERS.keys())}")
    
    # Free previous embedder if different
    if _current_embedder and _current_embedder != emb_key:
        if _current_embedder in _embedder_cache:
            del _embedder_cache[_current_embedder]
    
    # Load new embedder
    if emb_key not in _embedder_cache:
        try:
            _embedder_cache[emb_key] = EMBEDDERS[emb_key]()
        except Exception as e:
            raise EmbedderLoadFailed(f"Failed to load embedding model {name}: {e}")
    
    _current_embedder = emb_key
    return _embedder_cache[emb_key]


def retrieve_passages(question: str, embedding: str, k: int = 3) -> List[Dict[str, Any]]:
    """Retrieve top-k passages with metadata using the live index.
    
    Args:
        question: Query text
        embedding: Embedding name
        k: Number of passages to retrieve
    
    Returns:
        List of passages with rank, id, title, section, page, text, score
    """
    import chromadb
    from pipeline.embeddings import EMBEDDERS
    from pipeline.kb import CHROMA_DIR
    
    emb_key = embedding.lower()
    if emb_key not in EMBEDDERS:
        raise EmbedderLoadFailed(f"Unknown embedding: {embedding}. Available: {list(EMBEDDERS.keys())}")
    
    # Use the collection from ensure_index
    client = chromadb.PersistentClient(path=CHROMA_DIR)
    name = f"kb_{emb_key}"
    
    try:
        col = client.get_collection(name)
    except Exception as e:
        raise IndexBuildFailed(f"Collection {name} does not exist. Call ensure_index first: {e}")
    
    # Load embedder (using cached version if available)
    emb = get_embedder(embedding)
    
    # Query
    r = col.query(query_embeddings=[emb.query(question)], n_results=k)
    
    # Map to expected format
    passages = []
    for i, (pid, text, score, meta) in enumerate(zip(
        r["ids"][0], r["documents"][0], r["distances"][0], r["metadatas"][0]
    )):
        passages.append({
            "rank": i + 1,
            "id": pid,
            "title": meta.get("title", ""),
            "section": meta.get("handbook_section", ""),
            "page": meta.get("handbook_page", ""),
            "text": text,
            "score": 1 - score  # Convert distance to similarity
        })
    
    return passages


def build_messages(variant: str, passages: List[Dict[str, Any]], question: str) -> List[Dict[str, str]]:
    """Build messages for generation, matching pipeline/generate.py exactly.
    
    Args:
        variant: Prompt variant ("base", "defense", "no_context")
        passages: List of retrieved passages
        question: User question
    
    Returns:
        List of message dicts with "role" and "content"
    """
    from pipeline.generate import BASE, DEFENSE, NO_CONTEXT_SYSTEM
    
    if variant == "no_context":
        system = NO_CONTEXT_SYSTEM
        context = ""
    elif variant == "defense":
        system = BASE + DEFENSE
        context = "\n\n".join(f"[{p['id']}] {p['text']}" for p in passages)
    else:  # base
        system = BASE
        context = "\n\n".join(f"[{p['id']}] {p['text']}" for p in passages)
    
    if context:
        user_content = f"Context:\n{context}\n\nQuestion: {question}"
    else:
        user_content = f"Question: {question}"
    
    return [
        {"role": "system", "content": system},
        {"role": "user", "content": user_content}
    ]


def normalize_question(question: str, model: str) -> Dict[str, Any]:
    """Normalize a code-mixed query using the project's normalizer.
    
    Args:
        question: Query text
        model: Ollama model to use for normalization
    
    Returns:
        Dict with text, status, timing
    """
    from pipeline.normalize import normalize_query
    from pipeline.preflight import check_model_installed
    
    start_time = time.time()
    
    try:
        check_model_installed(model)
        normalized = normalize_query(question, model)
        duration_ms = int((time.time() - start_time) * 1000)
        
        if normalized is None:
            return {"text": question, "status": "no_output", "duration_ms": duration_ms}
        if normalized.startswith("ERROR"):
            return {"text": question, "status": "error", "error": normalized, "duration_ms": duration_ms}
        
        return {"text": normalized, "status": "success", "duration_ms": duration_ms}
    except Exception as e:
        duration_ms = int((time.time() - start_time) * 1000)
        return {"text": question, "status": "error", "error": str(e), "duration_ms": duration_ms}


def generate_streaming(messages: List[Dict[str, str]], model: str, on_token: Optional[Callable[[str], None]] = None) -> Dict[str, Any]:
    """Generate answer with streaming support, using study's decoding options.
    
    Args:
        messages: Message list from build_messages
        model: Ollama model name
        on_token: Optional callback for streaming tokens
    
    Returns:
        Dict with answer, token counts, stop reason, load time, generation time
    """
    import requests
    from pipeline.preflight import check_model_installed
    from pipeline.generate import NUM_CTX, NUM_PREDICT
    
    try:
        check_model_installed(model)
    except ValueError as e:
        raise ModelMissing(str(e))
    
    gen_start = time.time()
    load_duration_ms = 0  # From Ollama response
    
    if on_token:
        # Streaming mode
        response = requests.post(f"{OLLAMA_URL}/api/chat", json={
            "model": model, "stream": True,
            "options": {"temperature": 0, "seed": 42, "num_ctx": NUM_CTX, "num_predict": NUM_PREDICT},
            "keep_alive": "30m",
            "messages": messages
        }, timeout=300, stream=True)
        response.raise_for_status()
        
        content = ""
        for line in response.iter_lines():
            if line:
                data = line.decode('utf-8')
                if data.startswith("data: "):
                    json_str = data[6:]
                    if json_str == "[DONE]":
                        break
                    try:
                        chunk = __import__('json').loads(json_str)
                        if "message" in chunk and "content" in chunk["message"]:
                            token = chunk["message"]["content"]
                            content += token
                            on_token(token)
                        # Capture load_duration from response
                        if "load_duration" in chunk:
                            load_duration_ms = chunk["load_duration"] / 1_000_000  # ns to ms
                    except:
                        pass
        
        # Get final stats from last chunk (approximate)
        prompt_eval_count = 0
        eval_count = len(content.split())  # Rough estimate
        done_reason = "stop"
    else:
        # Non-streaming mode
        r = requests.post(f"{OLLAMA_URL}/api/chat", json={
            "model": model, "stream": False,
            "options": {"temperature": 0, "seed": 42, "num_ctx": NUM_CTX, "num_predict": NUM_PREDICT},
            "keep_alive": "30m",
            "messages": messages
        }, timeout=300)
        r.raise_for_status()
        
        response_data = r.json()
        content = response_data["message"]["content"]
        prompt_eval_count = response_data.get("prompt_eval_count", 0)
        eval_count = response_data.get("eval_count", 0)
        done_reason = response_data.get("done_reason", "unknown")
        # load_duration is in nanoseconds, convert to milliseconds
        load_duration_ms = response_data.get("load_duration", 0) / 1_000_000
    
    gen_time_ms = int((time.time() - gen_start) * 1000)
    
    return {
        "answer": content,
        "prompt_eval_count": prompt_eval_count,
        "eval_count": eval_count,
        "done_reason": done_reason,
        "load_time_ms": int(load_duration_ms),
        "generation_time_ms": gen_time_ms
    }


def run_pipeline(
    question: str,
    embedding: str,
    model: str,
    variant: str = "base",
    normalize: bool = False,
    normalizer_model: str = "llama3.2:1b",
    on_stage: Optional[Callable[[str, Any], None]] = None,
    on_token: Optional[Callable[[str], None]] = None
) -> Dict[str, Any]:
    """Run the full RAG pipeline with per-stage timings.
    
    Args:
        question: User question
        embedding: Embedding name
        model: LLM model name
        variant: Prompt variant
        normalize: Whether to normalize the query
        normalizer_model: Model for normalization
        on_stage: Optional callback for stage updates (stage_name, result)
        on_token: Optional callback for streaming tokens
    
    Returns:
        Dict with all stage results and timings
    
    Raises:
        OllamaDown, ModelMissing, IndexBuildFailed, EmbedderLoadFailed, Timeout
    """
    results = {}
    total_start = time.perf_counter()
    
    # Stage 1: Check Ollama
    if not ollama_status():
        raise OllamaDown("Ollama is not running")
    
    # Stage 2: Normalize
    norm_start = time.perf_counter()
    if normalize:
        norm_result = normalize_question(question, normalizer_model)
        norm_duration_ms = max(0, int((time.perf_counter() - norm_start) * 1000))
        norm_result["duration_ms"] = norm_duration_ms
        results["normalization"] = norm_result
        effective_question = norm_result["text"]
        if on_stage:
            on_stage("normalization", norm_result)
    else:
        results["normalization"] = {"text": question, "status": "not_needed", "duration_ms": 0}
        effective_question = question
    
    # Stage 3: Load embedder (before ensure_index since retrieve uses it)
    embedder_start = time.perf_counter()
    try:
        _ = get_embedder(embedding)  # Load embedder to cache it
        embedder_duration_ms = max(0, int((time.perf_counter() - embedder_start) * 1000))
        results["embedder"] = {"status": "loaded", "embedding": embedding, "duration_ms": embedder_duration_ms}
        if on_stage:
            on_stage("embedder", results["embedder"])
    except Exception as e:
        raise EmbedderLoadFailed(f"Failed to load embedder: {e}")
    
    # Stage 4: Ensure index
    index_start = time.perf_counter()
    try:
        _ = ensure_index(embedding)  # Ensure index is built
        index_duration_ms = max(0, int((time.perf_counter() - index_start) * 1000))
        results["index"] = {"status": "ready", "embedding": embedding, "duration_ms": index_duration_ms}
        if on_stage:
            on_stage("index", results["index"])
    except Exception as e:
        raise IndexBuildFailed(f"Failed to ensure index: {e}")
    
    # Stage 5: Retrieve
    retrieve_start = time.perf_counter()
    passages = retrieve_passages(effective_question, embedding, k=3)
    retrieve_duration_ms = max(0, int((time.perf_counter() - retrieve_start) * 1000))
    results["retrieval"] = {"passages": passages, "duration_ms": retrieve_duration_ms}
    if on_stage:
        on_stage("retrieval", results["retrieval"])
    
    # Stage 6: Build messages
    msg_start = time.perf_counter()
    messages = build_messages(variant, passages, effective_question)
    msg_duration_ms = max(0, int((time.perf_counter() - msg_start) * 1000))
    results["messages"] = {"variant": variant, "message_count": len(messages), "duration_ms": msg_duration_ms}
    if on_stage:
        on_stage("messages", results["messages"])
    
    # Stage 7: Generate
    gen_start = time.perf_counter()
    try:
        gen_result = generate_streaming(messages, model, on_token=on_token)
        gen_duration_ms = max(0, int((time.perf_counter() - gen_start) * 1000))
        gen_result["duration_ms"] = gen_duration_ms
        results["generation"] = gen_result
        if on_stage:
            on_stage("generation", gen_result)
    except Exception as e:
        raise ModelMissing(f"Generation failed: {e}")
    
    # Total time
    total_duration_ms = max(0, int((time.perf_counter() - total_start) * 1000))
    results["total_time_ms"] = total_duration_ms
    
    return results
