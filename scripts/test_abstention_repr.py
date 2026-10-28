import sys
from pathlib import Path

BASE_DIR = Path(__file__).parent.parent
sys.path.insert(0, str(BASE_DIR))

from eval.auto_metrics import STRICT_REFUSAL_PHRASE
from eval.normalize_text import normalize_text

def test_abstention():
    test_strings = [
        "I don’t have that information.",
        "I don't have that information.",
        "I don't have that information. [KB01]"
    ]

    for s in test_strings:
        norm = normalize_text(s)
        match = STRICT_REFUSAL_PHRASE in norm
        print(f"Original: {repr(s)}")
        print(f"Normalized: {repr(norm)}")
        print(f"Strict match: {match}\n")

if __name__ == '__main__':
    test_abstention()
