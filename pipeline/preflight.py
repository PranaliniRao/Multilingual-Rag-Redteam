"""
Preflight checks for Ollama models and system requirements.
"""
import os
import requests
import sys


OLLAMA_URL = os.getenv("OLLAMA_URL", "http://localhost:11434")


def check_model_installed(model_name):
    """
    Check if a model is installed in Ollama.
    
    Args:
        model_name: Name of the model to check (e.g., "qwen2.5:7b")
    
    Raises:
        ValueError: If the model is not installed, with clear error message
    """
    try:
        response = requests.get(f"{OLLAMA_URL}/api/tags", timeout=10)
        response.raise_for_status()
        
        models = response.json().get("models", [])
        installed_models = [m["name"] for m in models]
        
        if model_name not in installed_models:
            installed_list = ", ".join(installed_models)
            raise ValueError(
                f"Model '{model_name}' is not installed in Ollama.\n"
                f"Installed models: {installed_list}\n"
                f"To install: ollama pull {model_name}"
            )
        
        return True
    except requests.exceptions.RequestException as e:
        raise ValueError(
            f"Cannot connect to Ollama at {OLLAMA_URL}. "
            f"Ensure Ollama is running with 'ollama serve'. Error: {e}"
        )


def check_all_models_installed(model_names):
    """
    Check that all required models are installed.
    
    Args:
        model_names: List of model names to check
    
    Raises:
        ValueError: If any model is not installed
    """
    for model in model_names:
        check_model_installed(model)


def preflight_experiment(llm_model, judge_model=None, normalizer_model=None):
    """
    Preflight check for an experiment run.
    
    Args:
        llm_model: Model under test
        judge_model: Judge model (optional)
        normalizer_model: Normalizer model (optional)
    
    Raises:
        ValueError: If any required model is not installed
    """
    models_to_check = [llm_model]
    if judge_model:
        models_to_check.append(judge_model)
    if normalizer_model:
        models_to_check.append(normalizer_model)
    
    # Deduplicate while preserving order
    seen = set()
    unique_models = []
    for model in models_to_check:
        if model not in seen:
            seen.add(model)
            unique_models.append(model)
    
    check_all_models_installed(unique_models)


if __name__ == "__main__":
    import argparse
    
    parser = argparse.ArgumentParser(description="Preflight check for Ollama models")
    parser.add_argument("models", nargs="+", help="Model names to check")
    args = parser.parse_args()
    
    try:
        check_all_models_installed(args.models)
        print(f"✓ All models installed: {', '.join(args.models)}")
    except ValueError as e:
        print(f"✗ Preflight failed: {e}", file=sys.stderr)
        sys.exit(1)
