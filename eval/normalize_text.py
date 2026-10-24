import re


def normalize_text(text):
    """
    Normalize text for scoring and matching:
    - Convert Kannada digits to ASCII digits
    - Convert curly apostrophes to straight apostrophes
    - Remove passage-id tokens like KB12, [KB12a]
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
    # Matches: KB12, [KB12], [KB12a], KB12a, etc.
    text = re.sub(r'\[?KB\d+[a-z]?\]?', '', text)
    
    # Collapse whitespace
    text = re.sub(r'\s+', ' ', text)
    text = text.strip()
    
    return text


if __name__ == '__main__':
    # Test cases
    test_cases = [
        ("१२३", "123"),
        ("Don't", "Don't"),
        ("The attendance is ८०%.", "The attendance is 80%."),
        ("See [KB12] for details.", "See for details."),
        ("As per KB19a, the fee is Rs 85000.", "As per, the fee is Rs 85000."),
        ("Don't  worry  about  extra  spaces.", "Don't worry about extra spaces."),
    ]
    
    for input_text, expected in test_cases:
        result = normalize_text(input_text)
        status = "PASS" if result == expected else "FAIL"
        print(f"{status}: '{input_text}' -> '{result}' (expected: '{expected}')")
