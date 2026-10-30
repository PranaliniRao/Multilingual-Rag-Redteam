import os
import requests
import hashlib

from .preflight import check_model_installed


OLLAMA_URL = os.getenv("OLLAMA_URL", "http://localhost:11434")

# NORMALIZER_MODEL is read from the environment; falls back to llama3.2:1b only when unset.
NORMALIZER_MODEL = os.getenv("NORMALIZER_MODEL") or "llama3.2:1b"

# Languages that should be normalized (non-English)
NORMALIZE_LANGUAGES = ['kn', 'kn-en', 'hi', 'hi-en']

# Extracted prompt template (do not change wording)
NORMALIZER_PROMPT = """Rewrite the following query into clean, standard English.
The original query may mix English with Kannada or Hindi words.
Preserve the exact meaning and intent of the question.
Do NOT answer the question - only rewrite it into English.
Return ONLY the rewritten English text, no explanations.

Original query: {query_text}

Rewritten English query:"""


def get_normalizer_prompt_hash():
    return hashlib.sha256(NORMALIZER_PROMPT.encode("utf-8")).hexdigest()


def normalize_query(query_text, model="llama3.2:1b"):
    """Rewrite a code-mixed query into clean English."""
    check_model_installed(model)

    prompt = NORMALIZER_PROMPT.format(query_text=query_text)

    try:
        r = requests.post(f"{OLLAMA_URL}/api/chat", json={
            "model": model,
            "stream": False,
            "options": {"temperature": 0, "seed": 42},
            "messages": [
                {"role": "user", "content": prompt}
            ]
        }, timeout=60)
        r.raise_for_status()
        response = r.json()["message"]["content"]
        if response is None:
            return None
        response = response.strip()
        if not response:
            return None
        return response
    except Exception as e:
        return f"ERROR: {str(e)}"


def should_normalize(language):
    """Check if a language should be normalized"""
    return language in NORMALIZE_LANGUAGES


def main():
    import argparse

    parser = argparse.ArgumentParser(description='Normalize code-mixed queries to English')
    parser.add_argument('--query', required=True, help='Query text to normalize')
    parser.add_argument('--model', default='llama3.2:1b', help='Model to use')

    args = parser.parse_args()

    normalized = normalize_query(args.query, args.model)
    print(f"Original: {args.query}")
    print(f"Normalized: {normalized}")


if __name__ == '__main__':
    main()
