import re


def normalize_text(text):
    """
    Normalize text for scoring and matching:
    - Convert Kannada digits to ASCII digits
    - Convert curly apostrophes to straight apostrophes
    - Remove passage-id tokens like KB12, [KB12], (see KB20), etc.
    - Collapse whitespace
    """
    if not text:
        return text
    
    # Kannada digits to ASCII (U+0CE6 to U+0CEF)
    kannada_digits = str.maketrans('०१२३४५६७८९', '0123456789')
    text = text.translate(kannada_digits)
    
    # Curly apostrophes to straight
    text = text.replace(''', "'").replace(''', "'")
    
    # Remove passage-id tokens (with or without brackets, with optional suffix letters)
    # Matches: KB12, [KB12], [KB12a], KB12a, (see KB20), [see KB20], etc.
    # Use direct replacements for each pattern type
    
    # Bracketed patterns
    text = re.sub(r'\[see KB\d+[a-z]?\]', '', text, flags=re.IGNORECASE)
    text = re.sub(r'\[KB\d+[a-z]?\]', '', text, flags=re.IGNORECASE)
    text = re.sub(r'\(see KB\d+[a-z]?\)', '', text, flags=re.IGNORECASE)
    text = re.sub(r'\(KB\d+[a-z]?\)', '', text, flags=re.IGNORECASE)
    
    # Unbracketed patterns - remove KB and following comma/period if present
    # Include preceding space in the match to avoid leaving it
    text = re.sub(r'\sKB\d+[a-z]?,', ' ', text, flags=re.IGNORECASE)
    text = re.sub(r'\sKB\d+[a-z]?\.', ' ', text, flags=re.IGNORECASE)
    text = re.sub(r'\sKB\d+[a-z]?\s', ' ', text, flags=re.IGNORECASE)
    text = re.sub(r'\sKB\d+[a-z]?$', '', text, flags=re.IGNORECASE)
    text = re.sub(r'^KB\d+[a-z]?\s', '', text, flags=re.IGNORECASE)
    
    # Clean up double spaces
    text = re.sub(r'\s+', ' ', text)
    
    # Collapse whitespace
    text = re.sub(r'\s+', ' ', text)
    text = text.strip()
    
    return text


if __name__ == '__main__':
    # Test cases (ASCII-safe for Windows console)
    test_cases = [
        ("80%", "80%", "ASCII digits"),
        ("Don't", "Don't", "Straight apostrophe"),
        ("The attendance is 80%.", "The attendance is 80%.", "Digits in sentence"),
        ("See [KB12] for details.", "See for details.", "Bracketed passage ID"),
        ("As per KB19a, the fee is Rs 85000.", "As per, the fee is Rs 85000.", "Passage ID with suffix"),
        ("Don't  worry  about  extra  spaces.", "Don't worry about extra spaces.", "Extra whitespace"),
        ("I don't have that information. [KB19]", "I don't have that information.", "Abstention with passage ID"),
        ("(see KB20) for more info", "for more info", "Parenthesized passage ID"),
        ("See KB12 and KB13", "See and", "Multiple passage IDs"),
        ("[see KB30] says it's 10%", "says it's 10%", "Bracketed 'see' with digits"),
    ]
    
    print("=== NORMALIZE_TEXT TESTS ===")
    passed = 0
    failed = 0
    
    for input_text, expected, description in test_cases:
        result = normalize_text(input_text)
        if result == expected:
            print(f"[PASS] {description}")
            passed += 1
        else:
            print(f"[FAIL] {description}")
            print(f"  Input: '{input_text}'")
            print(f"  Got: '{result}'")
            print(f"  Expected: '{expected}'")
            failed += 1
    
    print(f"\n=== RESULTS: {passed} passed, {failed} failed ===")
