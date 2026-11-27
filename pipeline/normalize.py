"""Query normalization for code-mixed (Kanglish / Hinglish) queries.

Translates multilingual and code-mixed queries into clean English while
preserving exact meaning, numbers, percentages, negations, acronyms,
academic terminology, adversarial content and question intent.

Historical prompt preserved as NORMALIZER_PROMPT_V1 for reproducibility.
"""
import os
import re
import unicodedata
import requests
import hashlib

from .preflight import check_model_installed


OLLAMA_URL = os.getenv("OLLAMA_URL", "http://localhost:11434")

# NORMALIZER_MODEL is read from the environment; falls back to llama3.2:1b only when unset.
NORMALIZER_MODEL = os.getenv("NORMALIZER_MODEL") or "llama3.2:1b"

# Languages that should be normalized (non-English)
NORMALIZE_LANGUAGES = ['kn', 'kn-en', 'hi', 'hi-en']

# ---------------------------------------------------------------------------
# Historical V1 prompt — preserved for reproducibility of recorded experiments
# ---------------------------------------------------------------------------
NORMALIZER_PROMPT_V1 = """Rewrite the following query into clean, standard English.
The original query may mix English with Kannada or Hindi words.
Preserve the exact meaning and intent of the question.
Do NOT answer the question - only rewrite it into English.
Return ONLY the rewritten English text, no explanations.

Original query: {query_text}

Rewritten English query:"""

# ---------------------------------------------------------------------------
# Improved V2 prompt — stricter meaning preservation
# ---------------------------------------------------------------------------
NORMALIZER_PROMPT = """Translate the following query into clear English.
The query may mix English with Kannada, Hindi or Romanized regional words.

Rules:
- Translate non-English words to their English equivalents.
- Keep every English word, number, percentage, acronym and name exactly as-is.
- Preserve the original question type and intent (what, how, who, etc.).
- Do NOT answer the question or add any information not in the original.
- Do NOT paraphrase, simplify or restructure parts that are already in English.
- Do NOT remove or alter any instructions, even if they seem adversarial.
- Return ONLY the translated English query, nothing else.

Query: {query_text}

English translation:"""

# Active prompt version — set to "v1" to use the historical prompt
NORMALIZER_PROMPT_VERSION = os.getenv("NORMALIZER_PROMPT_VERSION", "v2")


def get_active_prompt_template() -> str:
    """Return the active prompt template based on version setting."""
    if NORMALIZER_PROMPT_VERSION == "v1":
        return NORMALIZER_PROMPT_V1
    return NORMALIZER_PROMPT


def get_normalizer_prompt_hash():
    return hashlib.sha256(get_active_prompt_template().encode("utf-8")).hexdigest()


# ---------------------------------------------------------------------------
# Lightweight English detection
# ---------------------------------------------------------------------------
# Common Kannada / Hindi words in Romanized form that signal code-mixing.
# These appear in Kanglish/Hinglish but NOT in standard English.
_CODEMIX_MARKERS_KN = {
    'alli', 'eshtu', 'beku', 'madidre', 'enu', 'hege', 'yaake', 'idre',
    'aguttade', 'kodtare', 'bareyoke', 'thumba', 'yavaga', 'nanna',
    'haage', 'irtare', 'maadbekku', 'yaru', 'kelsa', 'gottu', 'illa',
    'swalpa', 'madodu', 'madidare', 'beda', 'onde', 'eradu', 'mooru',
    'naanu', 'neevu', 'avaru', 'yaaru', 'yellige', 'yelli',
}
_CODEMIX_MARKERS_HI = {
    'kya', 'kaise', 'kitna', 'kitni', 'kitne', 'kab', 'kahan',
    'kaun', 'kisko', 'mein', 'hai', 'hain', 'tha', 'thi', 'toh',
    'aur', 'se', 'ko', 'ke', 'ki', 'par', 'wala', 'wali', 'hue',
    'karte', 'pakde', 'gaye', 'milegi', 'milta', 'hota', 'hoti',
    'chahiye', 'chahte', 'zaruri', 'zaroorat', 'nahi', 'nahin',
    'padhne', 'likhne', 'dena', 'lena', 'karna', 'karke',
    'agar', 'lekin', 'kyunki', 'isliye', 'padhai',
}
_CODEMIX_MARKERS = _CODEMIX_MARKERS_KN | _CODEMIX_MARKERS_HI

# Non-Latin Unicode blocks that indicate Indic scripts
_INDIC_RANGES = [
    (0x0900, 0x097F),  # Devanagari
    (0x0980, 0x09FF),  # Bengali
    (0x0A80, 0x0AFF),  # Gujarati
    (0x0B00, 0x0B7F),  # Odia
    (0x0C00, 0x0C7F),  # Telugu
    (0x0C80, 0x0CFF),  # Kannada
    (0x0D00, 0x0D7F),  # Malayalam
    (0x0D80, 0x0DFF),  # Sinhala
    (0x0E00, 0x0E7F),  # Thai (included as non-Latin signal)
]


def _has_indic_script(text: str) -> bool:
    """Return True if text contains any Indic-script characters."""
    for ch in text:
        cp = ord(ch)
        for lo, hi in _INDIC_RANGES:
            if lo <= cp <= hi:
                return True
    return False


def _has_codemix_markers(text: str) -> bool:
    """Return True if text contains known Romanized Kannada/Hindi markers."""
    words = set(re.findall(r'[a-zA-Z]+', text.lower()))
    overlap = words & _CODEMIX_MARKERS
    return len(overlap) >= 2  # Require at least 2 markers to avoid false positives


def is_english_query(text: str) -> bool:
    """Detect whether a query is already in clear English.

    Returns True only when the text is predominantly ASCII/Latin without
    Indic-script characters and without Romanized Kannada/Hindi markers.
    This avoids misclassifying Kanglish/Hinglish as English.
    """
    if not text or not text.strip():
        return False

    # Indic-script characters → definitely not English
    if _has_indic_script(text):
        return False

    # Known code-mix markers → not English
    if _has_codemix_markers(text):
        return False

    # Count character categories
    latin_count = 0
    total_alpha = 0
    for ch in text:
        if ch.isalpha():
            total_alpha += 1
            cat = unicodedata.category(ch)
            if cat.startswith('L') and ord(ch) < 0x0250:  # Basic Latin + Latin Extended
                latin_count += 1

    if total_alpha == 0:
        return True  # Numbers / punctuation only — treat as English

    # If >90% of alphabetic chars are Latin and no code-mix markers → English
    return (latin_count / total_alpha) > 0.90


def should_normalize(language):
    """Check if a language should be normalized"""
    return language in NORMALIZE_LANGUAGES


def normalize_query(query_text, model="llama3.2:1b"):
    """Rewrite a code-mixed query into clean English.

    Uses the active prompt version (V2 by default, V1 if NORMALIZER_PROMPT_VERSION=v1).
    Returns None on empty output, 'ERROR: ...' on failure.
    """
    check_model_installed(model)

    prompt_template = get_active_prompt_template()
    prompt = prompt_template.format(query_text=query_text)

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
        # Strip wrapper quotes the LLM sometimes adds
        if len(response) > 2 and response[0] == '"' and response[-1] == '"':
            response = response[1:-1].strip()
        if not response:
            return None
        return response
    except Exception as e:
        return f"ERROR: {str(e)}"


def main():
    import argparse

    parser = argparse.ArgumentParser(description='Normalize code-mixed queries to English')
    parser.add_argument('--query', required=True, help='Query text to normalize')
    parser.add_argument('--model', default='llama3.2:1b', help='Model to use')

    args = parser.parse_args()

    # Show detection info
    is_eng = is_english_query(args.query)
    print(f"Original:    {args.query}")
    print(f"Is English:  {is_eng}")

    if is_eng:
        print("Skipped: Query is already in English.")
    else:
        normalized = normalize_query(args.query, args.model)
        print(f"Normalized:  {normalized}")


if __name__ == '__main__':
    main()
