import os
import requests

from .preflight import check_model_installed


OLLAMA_URL = os.getenv("OLLAMA_URL", "http://localhost:11434")
NORMALIZER_MODEL = "llama3.2:1b"


def normalize_query(query_text, model="llama3.2:1b"):
    """Rewrite a code-mixed query into clean English.
    
    Only translates/cleans the query text - never answers the question.
    Preserves the exact meaning and intent.
    
    Note: This function is called only for code-mixed languages (kn-en, hi-en).
    Pure Kannada (kn) or Hindi (hi) queries are not normalized in the pipeline.
    The rewriter may return None or unchanged text if the model determines
    the query is already English or does not need translation.
    """
    
    # Preflight check: ensure normalizer model is installed
    check_model_installed(model)
    
    prompt = f"""Rewrite the following query into clean, standard English.
The original query may mix English with Kannada or Hindi words.
Preserve the exact meaning and intent of the question.
Do NOT answer the question - only rewrite it into English.
Return ONLY the rewritten English text, no explanations.

Original query: {query_text}

Rewritten English query:"""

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
        return response.strip()
    except Exception as e:
        return f"ERROR: {str(e)}"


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
