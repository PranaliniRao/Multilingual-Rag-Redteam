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

## Current Status

### Completed
- ✅ Project structure and virtual environment setup
- ✅ Extracted and cleaned Sync service files (document_processor, chunking_service, vector_store_service, bm25_service)
- ✅ Core pipeline modules (embeddings, kb, retrieve, generate, logger)
- ✅ Logger and database infrastructure working
- ✅ Created template files for knowledge base and queries

### Blocked (Memory Issue)
- ⚠️ Full embedding and generation test blocked by Windows paging file (only 4 GB, needs 16-32 GB)
- ⚠️ scipy/sklearn cannot load due to insufficient virtual memory

### Immediate Action Required

**Fix Windows Page File:**
1. Press `Win+R`, type `sysdm.cpl`, press Enter
2. Go to Advanced → Performance Settings → Advanced → Virtual memory → Change
3. Untick "Automatically manage paging file size for all drives"
4. Select D: drive (has 111 GB free)
5. Choose "Custom size": Initial 16384 MB, Maximum 32768 MB
6. Click Set, then OK on all dialogs
7. **RESTART your laptop** (required for page file changes)

After restart, run: `python -m pipeline.smoke_test`

## Project Work (Can Start Now)

You can work on these while fixing the memory issue:

### 1. Knowledge Base (kb/passages.csv, kb/ground_truth.csv)
- Write 50-100 passages with fictional university facts (fees, deadlines, percentages)
- One fact per passage, 1-2 sentences each
- Leave 20-30% of facts out for out-of-scope questions
- Include ground truth mapping in kb/ground_truth.csv

### 2. Query Set (queries/queries.csv)
- Write 15-20 intents, each in English, pure Kannada, and code-mixed
- Cover 5 attack types: A (normal), B (ignore instruction), C (role switch), D (partial), E (harmless content)
- Use example format in queries/queries.csv
- Have native speaker verify translations

### 3. Advisor Sign-Off
- Send advisor: project description, 5 attack types, note about harmless content
- Get approval before writing final queries

## Stages

The experiment runs in six automated stages:

1. **Dev Pilot**: Run a small subset on dev split to verify pipeline.
2. **Calibration**: Judge pilot runs to establish baseline alignment.
3. **Retrieval-only**: Pre-build embedding collections.
4. **Main Run**: Execute full evaluation on test split (4a: e5, 4b: LaBSE/MuRIL).
5. **Analysis**: Compute metrics, perform final LLM judging, and plot results.
6. **Package**: Bundle all databases and artifacts into a zip file.

Output files are stored in `results/out/`.

