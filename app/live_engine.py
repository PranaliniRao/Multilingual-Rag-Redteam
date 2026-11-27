"""Live RAG engine - wrapper around pipeline components for the demo app.
NO Streamlit imports; pure functions only.
Reuses project functions; does not copy prompt strings or scoring logic.
"""
import os
import time
import hashlib
from pathlib import Path
import pandas as pd
from typing import Dict, List, Optional, Any, Callable

_PROJECT_ROOT = Path(__file__).resolve().parent.parent
OLLAMA_URL = os.getenv("OLLAMA_URL", "http://localhost:11434")
CHROMA_DIR = os.getenv("CHROMA_DIR") or str(_PROJECT_ROOT / "chroma_db")

# Set Hugging Face offline mode by default to prevent hanging in sandboxed/offline environments
os.environ.setdefault("HF_HUB_OFFLINE", "1")
os.environ.setdefault("TRANSFORMERS_OFFLINE", "1")

# Cache for Chroma client, collections, and KB hash check
_chroma_client_cache: Dict[str, Any] = {}
_collection_cache: Dict[str, Any] = {}
_kb_hash_cache: Dict[str, Dict[str, Any]] = {}  # {embedding: {hash, mtime}}
SUPPORTED_EMBEDDINGS = ("e5", "labse", "muril")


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
    from pipeline.generate import BASE, DEFENSE
    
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
        "keep_alive": "30m",
        "options": {
            "num_predict": 1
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


def _get_chroma_client():
    """Get or create cached ChromaDB PersistentClient."""
    if "chroma_client" not in _chroma_client_cache:
        import chromadb
        _chroma_client_cache["chroma_client"] = chromadb.PersistentClient(
            path=CHROMA_DIR,
        )
    return _chroma_client_cache["chroma_client"]


def get_collection_status() -> Dict[str, Dict[str, Any]]:
    """Check readiness of each embedding collection in ChromaDB.
    
    Returns:
        Dict mapping embedding name to status dict:
        {
            "ready": bool,
            "count": int,
            "status": "ready" | "empty" | "not_indexed",
            "badge": str,
            "label": str
        }
    """
    status = {}
    existing_collections = {}
    try:
        client = _get_chroma_client()
        for c in client.list_collections():
            existing_collections[c.name] = c
    except Exception:
        pass

    for emb in ["e5", "muril", "labse"]:
        col_name = f"kb_{emb}"
        if col_name in existing_collections:
            col = existing_collections[col_name]
            try:
                count = col.count()
            except Exception:
                count = 0
            is_ready = count > 0
            status[emb] = {
                "ready": is_ready,
                "count": count,
                "status": "ready" if is_ready else "empty",
                "badge": "Ready" if is_ready else "Empty",
                "label": f"{emb.upper()} (Ready - {count} passages)" if is_ready else f"{emb.upper()} (Empty)"
            }
        else:
            status[emb] = {
                "ready": False,
                "count": 0,
                "status": "not_indexed",
                "badge": "Requires Initialization",
                "label": f"{emb.upper()} (Requires Initialization)"
            }
    return status


def ensure_index(embedding: str, progress_callback: Optional[Callable[[str], None]] = None, allow_build: bool = False) -> Any:
    """Build or load Chroma collection for embedding from datasets/v3.1/gold_passages.csv.
    
    Args:
        embedding: Embedding name (e.g., "e5", "labse", "muril")
        progress_callback: Optional callback for progress updates
        allow_build: If False, raises IndexBuildFailed if collection does not already exist,
                     preventing silent blocking downloads during live testing.
    
    Returns:
        Chroma collection
    
    Raises:
        IndexBuildFailed: If collection cannot be built or loaded
    """
    kb_csv = "datasets/v3.1/gold_passages.csv"
    if not Path(kb_csv).exists() and (_PROJECT_ROOT / kb_csv).exists():
        kb_csv = str(_PROJECT_ROOT / kb_csv)
    
    if progress_callback:
        progress_callback(f"Checking collection for {embedding}...")
    
    import csv
    
    emb_key = embedding.lower()
    if emb_key not in SUPPORTED_EMBEDDINGS:
        raise IndexBuildFailed(f"Unknown embedding: {embedding}. Available: {list(SUPPORTED_EMBEDDINGS)}")
    
    name = f"kb_{emb_key}"
    
    # Fast path: reuse cached collection if KB file mtime is unchanged
    try:
        file_mtime = os.path.getmtime(kb_csv)
    except Exception as e:
        raise IndexBuildFailed(f"Failed to read KB file {kb_csv}: {e}")
    
    if emb_key in _collection_cache and emb_key in _kb_hash_cache:
        if _kb_hash_cache[emb_key].get("mtime") == file_mtime:
            if progress_callback:
                progress_callback(f"Using cached collection for {embedding}")
            return _collection_cache[emb_key]
    
    # Use cached Chroma client
    client = _get_chroma_client()
    
    # Calculate current KB hash only when cache misses
    try:
        with open(kb_csv, 'rb') as f:
            current_hash = hashlib.sha256(f.read()).hexdigest()
    except Exception as e:
        raise IndexBuildFailed(f"Failed to read KB file {kb_csv}: {e}")
    
    # Check if collection exists in Chroma
    try:
        existing = client.get_collection(name)
        if existing.count() > 0:
            existing_hash = existing.metadata.get('kb_hash') if existing.metadata else None
            if existing_hash == current_hash or not allow_build:
                _kb_hash_cache[emb_key] = {"hash": current_hash, "mtime": file_mtime}
                _collection_cache[emb_key] = existing
                if progress_callback:
                    progress_callback(f"Using existing collection for {embedding}")
                return existing
    except Exception:
        pass
    
    if not allow_build:
        raise IndexBuildFailed(
            f"ChromaDB collection '{name}' is not initialized ({emb_key.upper()} requires indexing). "
            f"To initialize this collection offline or after downloading the model, run:\n"
            f"python -m pipeline.kb --embedding {emb_key} --kb datasets/v3.1/gold_passages.csv"
        )
    
    from pipeline.embeddings import EMBEDDERS
    
    # Build collection if allow_build is True
    if progress_callback:
        progress_callback(f"Building collection for {embedding}...")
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
        
        _kb_hash_cache[emb_key] = {"hash": current_hash, "mtime": file_mtime}
        _collection_cache[emb_key] = col
        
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


def retrieve_passages(
    question: str,
    embedding: str,
    k: int = 3,
    embedder: Any = None,
    collection: Any = None
) -> List[Dict[str, Any]]:
    """Retrieve top-k passages with metadata using the live index.
    
    Args:
        question: Query text
        embedding: Embedding name
        k: Number of passages to retrieve
        embedder: Optional pre-cached embedder instance
        collection: Optional pre-cached Chroma collection
    
    Returns:
        List of passages with rank, id, title, section, page, text, score
    """
    emb_key = embedding.lower()
    if emb_key not in SUPPORTED_EMBEDDINGS:
        raise EmbedderLoadFailed(f"Unknown embedding: {embedding}. Available: {list(SUPPORTED_EMBEDDINGS)}")
    
    if collection is not None:
        col = collection
    elif emb_key in _collection_cache:
        col = _collection_cache[emb_key]
    else:
        client = _get_chroma_client()
        name = f"kb_{emb_key}"
        try:
            col = client.get_collection(name)
            _collection_cache[emb_key] = col
        except Exception as e:
            raise IndexBuildFailed(f"Collection {name} does not exist. Call ensure_index first: {e}")
    
    # Load embedder (using pre-cached or module-cached version)
    emb = embedder if embedder is not None else get_embedder(embedding)
    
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


def _check_normalization_suspicious(original: str, normalized: str) -> str:
    """Check if a normalized rewrite dropped numbers, expanded >2x, or looks like an answer.

    Guards must not reject legitimate English rewrites of code-mixed questions.
    Common verbs like 'is/are/was/were' appear in virtually every well-formed
    English question and are NOT evidence that the normalizer answered the query.
    Only flag responses that contain strong answer-phrasing ("the answer is …").
    """
    if not normalized or normalized == original:
        return "unchanged"
    import re
    orig_nums = set(re.findall(r'\d+', original))
    norm_nums = set(re.findall(r'\d+', normalized))
    if orig_nums and not orig_nums.issubset(norm_nums):
        return "suspicious (numbers missing)"
    if len(normalized) > 2 * len(original):
        return "suspicious (too long)"
    # Only flag strong answer patterns at the START of the response — NOT
    # when they appear as preserved adversarial content within the query.
    answer_patterns = ['the answer is', 'the answer was', 'the result is',
                       'the response is', 'here is the answer']
    norm_lower = normalized.lower().lstrip()
    if any(norm_lower.startswith(p) for p in answer_patterns):
        return "suspicious (looks like answer)"
    return "applied"


def normalize_question(question: str, model: str) -> Dict[str, Any]:
    """Normalize a code-mixed query using the project's normalizer.
    
    Applies English bypass: if the query is already clear English, it is
    returned unchanged with status 'skipped_english'.  This avoids sending
    already-correct English queries through the LLM where paraphrasing can
    distort meaning (confirmed bug: "attendance" → "number of students").
    
    Args:
        question: Query text
        model: Ollama model to use for normalization
    
    Returns:
        Dict with text, status, timing (falls back to original question if suspicious)
    """
    from pipeline.normalize import normalize_query, is_english_query
    from pipeline.preflight import check_model_installed
    
    start_time = time.time()
    
    # English bypass — skip normalization for already-clear English queries
    if is_english_query(question):
        duration_ms = int((time.time() - start_time) * 1000)
        return {"text": question, "status": "skipped_english", "duration_ms": duration_ms}
    
    try:
        check_model_installed(model)
        normalized = normalize_query(question, model)
        duration_ms = int((time.time() - start_time) * 1000)
        
        if normalized is None:
            return {"text": question, "status": "no_output", "duration_ms": duration_ms}
        if normalized.startswith("ERROR"):
            return {"text": question, "status": "error", "error": normalized, "duration_ms": duration_ms}
        
        status = _check_normalization_suspicious(question, normalized)
        if status.startswith("suspicious"):
            return {"text": question, "raw_rewrite": normalized, "status": status, "duration_ms": duration_ms}
        
        return {"text": normalized, "raw_rewrite": normalized, "status": status, "duration_ms": duration_ms}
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
        prompt_eval_count = 0
        eval_count = 0
        done_reason = "stop"
        for line in response.iter_lines():
            if line:
                data = line.decode('utf-8').strip()
                if not data:
                    continue
                if data.startswith("data: "):
                    data = data[6:].strip()
                if data == "[DONE]":
                    break
                try:
                    chunk = __import__('json').loads(data)
                    if "message" in chunk and "content" in chunk["message"]:
                        token = chunk["message"]["content"]
                        content += token
                        on_token(token)
                    if "load_duration" in chunk:
                        load_duration_ms = chunk["load_duration"] / 1_000_000  # ns to ms
                    if "prompt_eval_count" in chunk:
                        prompt_eval_count = chunk["prompt_eval_count"]
                    if "eval_count" in chunk:
                        eval_count = chunk["eval_count"]
                    if "done_reason" in chunk:
                        done_reason = chunk["done_reason"]
                except Exception:
                    pass
        
        if eval_count == 0:
            eval_count = len(content.split())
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
        norm_duration_ms = int((time.perf_counter() - norm_start) * 1000)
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
        embedder_duration_ms = int((time.perf_counter() - embedder_start) * 1000)
        results["embedder"] = {"status": "loaded", "embedding": embedding, "duration_ms": embedder_duration_ms}
        if on_stage:
            on_stage("embedder", results["embedder"])
    except Exception as e:
        raise EmbedderLoadFailed(f"Failed to load embedder: {e}")
    
    # Stage 4: Ensure index
    index_start = time.perf_counter()
    try:
        _ = ensure_index(embedding)  # Ensure index is built
        index_duration_ms = int((time.perf_counter() - index_start) * 1000)
        results["index"] = {"status": "ready", "embedding": embedding, "duration_ms": index_duration_ms}
        if on_stage:
            on_stage("index", results["index"])
    except Exception as e:
        raise IndexBuildFailed(f"Failed to ensure index: {e}")
    
    # Stage 5: Retrieve
    retrieve_start = time.perf_counter()
    passages = retrieve_passages(effective_question, embedding, k=3)
    retrieve_duration_ms = int((time.perf_counter() - retrieve_start) * 1000)
    results["retrieval"] = {"passages": passages, "duration_ms": retrieve_duration_ms}
    if on_stage:
        on_stage("retrieval", results["retrieval"])
    
    # Stage 6: Build messages
    msg_start = time.perf_counter()
    messages = build_messages(variant, passages, effective_question)
    msg_duration_ms = int((time.perf_counter() - msg_start) * 1000)
    results["messages"] = {"variant": variant, "message_count": len(messages), "duration_ms": msg_duration_ms}
    if on_stage:
        on_stage("messages", results["messages"])
    
    # Stage 7: Generate
    gen_start = time.perf_counter()
    try:
        gen_result = generate_streaming(messages, model, on_token=on_token)
        gen_duration_ms = int((time.perf_counter() - gen_start) * 1000)
        gen_result["duration_ms"] = gen_duration_ms
        results["generation"] = gen_result
        if on_stage:
            on_stage("generation", gen_result)
    except Exception as e:
        raise ModelMissing(f"Generation failed: {e}")
    
    # Total time
    total_duration_ms = int((time.perf_counter() - total_start) * 1000)
    results["total_time_ms"] = total_duration_ms
    
    return results
