import requests
import os

OLLAMA_URL = os.getenv("OLLAMA_URL", "http://localhost:11434")

def check_model_installed(model_name):
    """Check if model is installed in Ollama"""
    try:
        r = requests.get(f"{OLLAMA_URL}/api/tags", timeout=5)
        r.raise_for_status()
        tags = r.json()
        model_names = [m['name'] for m in tags.get('models', [])]
        if model_name not in model_names:
            raise ValueError(f"Model '{model_name}' not installed. Run 'ollama pull {model_name}' to install it.")
    except requests.exceptions.RequestException as e:
        raise ConnectionError(f"Could not connect to Ollama at {OLLAMA_URL}: {e}")
