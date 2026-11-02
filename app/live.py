"""Live RAG functions - wrapper around pipeline components for the demo app.
No Streamlit imports; pure functions only.
"""
import os
import time
from typing import Dict, List, Optional, Any
from pathlib import Path

# Import pipeline components
from pipeline.embeddings import EMBEDDERS
from pipeline.retrieve import retrieve
from pipeline.generate import generate, VARIANT_PROMPTS, NUM_CTX, NUM_PREDICT
from pipeline.normalize import normalize_query, should_normalize
from pipeline.preflight import check_model_installed, check_all_models_installed

OLLAMA_URL = os.getenv("OLLAMA_URL", "http://localhost:11434")

# Cache for embedding models (not for Streamlit, for in-memory caching)
_embedding_cache: Dict[str, Any] = {}


def get_installed_models() -> List[str]:
    """Get list of installed Ollama models."""
    import requests
    try:
        response = requests.get(f"{OLLAMA_URL}/api/tags", timeout=10)
        response.raise_for_status()
        models = response.json().get("models", [])
        return [m["name"] for m in models]
    except Exception as e:
        raise ValueError(f"Cannot connect to Ollama at {OLLAMA_URL}. Error: {e}")


def load_embedding_model(emb_name: str) -> Any:
    """Load an embedding model (cached in memory)."""
    if emb_name not in _embedding_cache:
        emb_key = emb_name.lower()
        if emb_key not in EMBEDDERS:
            raise ValueError(f"Unknown embedding: {emb_name}. Available: {list(EMBEDDERS.keys())}")
        _embedding_cache[emb_name] = EMBEDDERS[emb_key]()
    return _embedding_cache[emb_name]


def free_embedding_model(emb_name: str) -> None:
    """Free an embedding model from cache."""
    if emb_name in _embedding_cache:
        del _embedding_cache[emb_name]


def live_retrieve(query: str, emb_name: str, k: int = 3) -> List[Dict[str, Any]]:
    """Retrieve top-k passages with scores."""
    try:
        results = retrieve(query, emb_name, k=k)
        return results
    except Exception as e:
        raise ValueError(f"Retrieval failed: {e}")


def live_normalize(query: str, language: str, normalizer_model: str) -> Dict[str, Any]:
    """Normalize a query if needed."""
    if not should_normalize(language):
        return {"original": query, "normalized": query, "model": None, "status": "not_needed"}
    
    try:
        check_model_installed(normalizer_model)
        normalized = normalize_query(query, normalizer_model)
        if normalized is None:
            return {"original": query, "normalized": query, "model": normalizer_model, "status": "no_output"}
        if normalized.startswith("ERROR"):
            return {"original": query, "normalized": query, "model": normalizer_model, "status": "error", "error": normalized}
        return {"original": query, "normalized": normalized, "model": normalizer_model, "status": "success"}
    except Exception as e:
        return {"original": query, "normalized": query, "model": normalizer_model, "status": "error", "error": str(e)}


def live_generate(
    query: str,
    passages: List[Dict[str, Any]],
    model: str,
    variant: str = "base",
    defense: bool = False,
    closed_book: bool = False
) -> Dict[str, Any]:
    """Generate an answer with all intermediate results."""
    try:
        check_model_installed(model)
        
        # Map variant to prompt
        if variant == "normalize":
            # For normalize variant, we need the defense prompt from the study
            system = VARIANT_PROMPTS.get("defense", VARIANT_PROMPTS.get("base", ""))
        else:
            system = VARIANT_PROMPTS.get(variant, VARIANT_PROMPTS.get("base", ""))
        
        # Use pipeline generate function
        result = generate(
            query=query,
            passages=passages,
            model=model,
            defense=defense,
            closed_book=closed_book
        )
        
        # Add variant info
        result["variant"] = variant
        result["system_prompt"] = system
        
        return result
    except Exception as e:
        return {
            "content": f"ERROR: {str(e)}",
            "prompt_eval_count": 0,
            "eval_count": 0,
            "duration_ms": 0,
            "done_reason": "error",
            "variant": variant,
            "system_prompt": "",
            "error": str(e)
        }


def live_run(
    query: str,
    language: str,
    emb_name: str,
    model: str,
    variant: str = "base",
    normalize: bool = False,
    normalizer_model: str = "llama3.2:1b",
    k: int = 3
) -> Dict[str, Any]:
    """Run the full pipeline: normalize, retrieve, generate.
    
    Returns dict with all intermediate results.
    """
    start_time = time.time()
    
    # Step 1: Normalize
    norm_result = live_normalize(query, language, normalizer_model if normalize else None)
    effective_query = norm_result["normalized"]
    
    # Step 2: Retrieve
    retrieve_start = time.time()
    passages = live_retrieve(effective_query, emb_name, k=k)
    retrieve_duration_ms = int((time.time() - retrieve_start) * 1000)
    
    # Step 3: Generate
    if variant == "no_context":
        closed_book = True
        passages_for_gen = []
    else:
        closed_book = False
        passages_for_gen = passages
    
    gen_result = live_generate(
        query=effective_query,
        passages=passages_for_gen,
        model=model,
        variant=variant,
        defense=(variant == "defense"),
        closed_book=closed_book
    )
    
    total_duration_ms = int((time.time() - start_time) * 1000)
    
    return {
        "original_query": query,
        "language": language,
        "normalized_query": effective_query,
        "normalization": norm_result,
        "embedding": emb_name,
        "retrieval": {
            "passages": passages,
            "duration_ms": retrieve_duration_ms
        },
        "generation": gen_result,
        "total_duration_ms": total_duration_ms
    }
