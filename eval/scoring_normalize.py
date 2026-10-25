"""Scoring-time normalizer for en / kn / kn-en / hi / hi-en responses.
Apply normalize_text() to model responses and normalize_pattern() to must_contain /
must_not_contain regexes before matching (use re.IGNORECASE; do not lowercase patterns,
that would break \\S \\D \\W etc.). Currency symbols are NOT rewritten: the existing
rules already list both Rs and the rupee sign."""
import re, unicodedata, re as _re

_DIGITS = {}
for base in (0x0966, 0x0CE6):          # Devanagari, Kannada digits
    for i in range(10):
        _DIGITS[base + i] = str(i)
_QUOTES = {'“':'"','”':'"','„':'"','‘':"'",'’':"'",'«':'"','»':'"'}
_DASHES = {'–':'-','—':'-','−':'-'}
_INVISIBLE = dict.fromkeys(map(ord, '​‌‍⁠﻿'), None)  # ZWSP, ZWNJ, ZWJ, WJ, BOM
_PERCENT = {'٪':'%','％':'%'}

def _base(s):
    s = unicodedata.normalize('NFC', s)
    s = s.translate(_INVISIBLE).translate(_DIGITS)
    for d in (_QUOTES, _DASHES, _PERCENT):
        for a, b in d.items(): s = s.replace(a, b)
    return s

def normalize_text(s):
    s = _base(s).lower()
    s = _re.sub(r'(?<=\d),(?=\d{3}\b)', ',', s)   # keep 1,000 style; patterns allow ,?
    return _re.sub(r'\s+', ' ', s).strip()

def normalize_pattern(p):
    return _base(p)

def matches(response, pattern):
    return bool(_re.search(normalize_pattern(pattern), normalize_text(response), _re.IGNORECASE))
