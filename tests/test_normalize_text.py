import pytest
from eval.normalize_text import normalize_text
from pipeline.normalize import should_normalize, NORMALIZE_LANGUAGES


def test_kannada_digits():
    """Test Kannada digit conversion (handled by scoring_normalize)"""
    assert normalize_text("೮೦%") == "80%"
    assert normalize_text("ಹಾಜರಾತಿ ೮೦%") == "ಹಾಜರಾತಿ 80%"


def test_devanagari_digits():
    """Test Devanagari digit conversion (handled by scoring_normalize)"""
    assert normalize_text("८०%") == "80%"


def test_curly_apostrophes():
    """Test curly apostrophe conversion (handled by scoring_normalize)"""
    assert normalize_text("Don't") == "don't"
    assert normalize_text("It's") == "it's"


def test_zwj_handling():
    """Test zero-width joiner removal (handled by scoring_normalize)"""
    assert normalize_text("test\u200Dtext") == "testtext"


def test_passage_id_removal():
    """Test passage ID token removal"""
    assert normalize_text("See [KB12] for details.") == "see for details."
    assert normalize_text("As per KB19a, the fee is Rs 85000.") == "as per the fee is rs 85000."
    assert normalize_text("I don't have that information. [KB19]") == "i don't have that information."
    assert normalize_text("(see KB20) for more info") == "for more info"
    assert normalize_text("See KB12 and KB13") == "see and"
    assert normalize_text("[see KB30] says it's 10%") == "says it's 10%"


def test_whitespace_collapse():
    """Test whitespace collapsing (handled by scoring_normalize)"""
    assert normalize_text("Don't  worry  about  extra  spaces.") == "don't worry about extra spaces."
    assert normalize_text("  leading and trailing  ") == "leading and trailing"


def test_abstention_with_passage_id():
    """Test that abstention phrase with passage ID has no digits after normalization"""
    result = normalize_text("I don't have that information. [KB19]")
    assert result == "i don't have that information."
    # Verify no digits remain
    import re
    assert not re.search(r'\d', result)


def test_empty_input():
    """Test empty input"""
    assert normalize_text("") == ""
    assert normalize_text(None) == None


def test_should_normalize():
    """Test should_normalize function for all supported languages"""
    # Languages that should be normalized
    for lang in NORMALIZE_LANGUAGES:
        assert should_normalize(lang) == True, f"Language {lang} should be normalized"

    # Languages that should NOT be normalized
    assert should_normalize('en') == False
    assert should_normalize('fr') == False
    assert should_normalize('unknown') == False
