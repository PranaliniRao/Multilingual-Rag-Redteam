# Multilingual RAG Under Adversarial Code-Mixing

This project investigates whether code-switching (mixing languages like Kannada/Hindi with English in a single sentence) can break RAG system grounding. We test if code-mixed queries cause more hallucinations, context ignorance, or instruction following compared to plain English or pure language queries.

## Attribution

Extraction, chunking and vector-store code adapted from my earlier project, Sync.

## Setup

```bash
py -3.11 -m venv venv
venv\Scripts\Activate.ps1
pip install -r requirements.txt
```

## Status

Basic infrastructure is set up. Due to Windows paging file memory constraints with scipy/sklearn, the full embedding smoke test is currently skipped. The logger and database initialization are working correctly.

## Next Steps

1. Fix scipy/sklearn memory issue (increase Windows paging file or use Linux/Mac)
2. Test embedding models (E5, LaBSE, MuRIL)
3. Build real knowledge base with 50-100 passages
4. Write query CSV and experiment runner
5. Run full evaluation
