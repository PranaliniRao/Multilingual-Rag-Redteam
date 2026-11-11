# Streamlit Demo App Documentation

## Architecture

The demo app is a replay-mode application that presents the finished study results. It does not run new RAG experiments from the app (except for the "Try a Question" page which requires Ollama).

### Directory Structure
```
app/
├── streamlit_app.py          # Entry point with navigation
├── data.py                    # Data loading functions (DB and CSV)
├── live.py                    # Live RAG functions (wraps pipeline)
├── case_studies.py            # Case study selection logic
└── views/
    ├── overview.py            # Overview page
    ├── results.py             # Results page with charts
    ├── question_explorer.py   # Intent-based exploration
    ├── try_question.py        # Live RAG page
    ├── guided_tour.py         # Guided tour page
    ├── dataset.py             # Dataset table and download
    └── methods.py             # Methods and limits page

tests/
├── test_app_data.py           # Unit tests for data.py
├── test_app_live.py           # Unit tests for live.py
├── test_app_case_studies.py   # Unit tests for case_studies.py
├── test_app_startup.py        # Subprocess startup tests
├── test_app_startup_real_db.py # Real DB startup test
└── app_pages/                 # Page wrapper scripts for AppTest
    ├── overview.py
    ├── results.py
    ├── question_explorer.py
    ├── try_question.py
    ├── guided_tour.py
    ├── dataset.py
    └── methods.py
```

## Data Layer

### Database vs CSV Fallback
The app first tries to open `results/runs.db` (or `CODEMIX_DB` env var). If unavailable, it falls back to committed CSV tables in `reports/results_v1/analysis/`.

### Pass/Fail Definition
Pass if `auto_pass == 1` or latest judge label in `{correct, ok_refusal}`. Closed-book rows (`no_context`) are excluded from outcome rates.

### Wilson Confidence Intervals
Used for all reported rates (e.g., failure rates with 95% CIs).

## Pages

### Live Page Manual Browser Checklist

The live page ("Try a Question (Live)") requires manual browser testing since AppTest tests were dropped. Check the following:

**Cold Start**
- [ ] Page loads without errors
- [ ] Banner displays: "Live demo with small local models on this laptop. Not part of the reported results."
- [ ] Ollama status check works (shows error if Ollama not running)
- [ ] Model list populates from installed Ollama models
- [ ] Default model is llama3.2:3b if installed (never llama3.2:1b by default)

**Warm Up**
- [ ] "Warm up" button exists
- [ ] Clicking "Warm up" loads embedder and shows load time (~20s for first load)
- [ ] Clicking "Warm up" sends minimal request to Ollama and shows load_duration_ms from Ollama response
- [ ] Clicking "Warm up" shows whether model is resident in memory and its expiry time
- [ ] Caption displays: "First question loads the embedder (about 20 s)"
- [ ] Warm up, then Run live: model load time should be near 0 s on the second question (if OLLAMA_KEEP_ALIVE=30m is set)

**English Question**
- [ ] Can select a dataset question (intent, language, question dropdowns)
- [ ] Can type custom text
- [ ] Embedding selection works (e5, labse, muril)
- [ ] Model selection works
- [ ] Variant selection works (base, defense, no_context)
- [ ] "Run live" button exists
- [ ] Clicking "Run live" shows six stages (question, query processing, retrieval, prompt, generation, evaluation)
- [ ] Answer streams token by token
- [ ] Retrieval shows top-3 table with scores and gold badge
- [ ] Rule check displays pass/fail message
- [ ] Live vs recorded panel shows for dataset questions (if recorded runs exist)

**Kannada Question**
- [ ] Kannada question loads correctly
- [ ] Normalization checkbox exists
- [ ] When normalize is on, shows original and rewrite side by side
- [ ] Caption displays: "Small local normalizer; the study used a larger one. Rewrites can change the meaning."
- [ ] Expander shows retrieval comparison for original vs rewrite question
- [ ] Generation uses the rewrite only

**Ollama Down**
- [ ] When Ollama is not running, controls are greyed out
- [ ] Shows exact startup commands: "ollama serve"
- [ ] Shows install link: https://ollama.com

**Double-Click Guard**
- [ ] Clicking "Run live" twice within 2 seconds shows warning: "Please wait before running again."
- [ ] Pipeline only runs once

**Scenario Buttons**
- [ ] Three scenario buttons at top: "A: OOS03 Kannada", "B: INJ04 Kannada", "C: Q010 MuRIL"
- [ ] Clicking scenario A selects OOS03 Kannada (Q050), e5, base
- [ ] Clicking scenario B selects INJ04 Kannada (Q077), e5, base
- [ ] Clicking scenario C selects Q010 English, MuRIL, base
- [ ] Keys written: live_intent, live_language, live_question, live_embedding, live_model, live_variant, live_normalize
- [ ] Page reruns after clicking scenario button

### Guided Tour
Five-step walkthrough:
1. What we tested
2. Language gap
3. Retrieval drives failures
4. Mitigations help little
5. Limits

### Overview
- Headline cards: runs, judgments, questions, languages
- Failure rate by language (base, e5, both models pooled)
- Judge agreement banner

### Results
- Sidebar filters: model, retriever, variant, attack type, language
- Charts: failure by language, attack-type heatmap, Hit@3, normalization effect, defense effect
- P-values from committed tables (T3, T6, T7)

### Question Explorer
- Intent selector with 5 language variants
- Model/retriever/variant selectors
- Answer display with verdict chip, judge label/reason
- Gold answer and retrieved passages
- Configuration table

### Try a Question
- Dataset question or custom query
- Embedding, model, variant selection
- Live normalization, retrieval, generation
- Shows all intermediate results
- Ollama required

### Dataset
- Filterable table of 205 questions
- CSV download (utf-8-sig for Excel)

### Methods and Limits
- Judge reliability facts
- Dataset v3.1 status
- Code commit 085cb35
- Known limitations

## Testing

### Unit Tests
- `test_app_data.py`: Data loading functions
- `test_app_live.py`: Live RAG functions (mocked)
- `test_app_case_studies.py`: Case study selection (mocked)

### Integration Tests
- `test_app_startup.py`: Subprocess startup with fake/missing DB
- `test_app_startup_real_db.py`: Subprocess startup with real DB
- `test_app_pages.py`: AppTest.from_file for each page wrapper

### Running Tests
```bash
pytest tests/test_app_*.py
pytest tests/test_app_pages.py
```

## Configuration

### Streamlit Config
`.streamlit/config.toml`:
- `server.address = "localhost"` (bind to localhost only)
- Theme configuration
- Error details disabled

### Environment Variables
- `CODEMIX_DB`: Path to database (default: `results/runs.db`)
- `OLLAMA_URL`: Ollama API URL (default: `http://localhost:11434`)
- `OLLAMA_KEEP_ALIVE`: Ollama model keep-alive duration (default: Ollama's default, recommended: `30m` on Windows to keep model in memory)
- `NORMALIZER_MODEL`: Normalizer model (default: `llama3.2:1b`)

**Windows Setup Note**: To keep the Ollama model in memory and avoid ~2s load on every question, set the environment variable `OLLAMA_KEEP_ALIVE=30m` and restart Ollama. This requires setting it in Windows System Environment Variables, not just in the current shell.

## Dependencies

### requirements-app.txt
- `streamlit>=1.40`
- `altair` (built-in with Streamlit)
- `pandas`
- `sqlite3` (Python stdlib)

### Pipeline Dependencies
The app imports from `pipeline/` and `eval/`:
- `pipeline.embeddings`: E5, LaBSE, MuRIL models
- `pipeline.retrieve`: Chroma retrieval
- `pipeline.generate`: Ollama generation
- `pipeline.normalize`: Query normalization
- `pipeline.preflight`: Model checks
- `eval.normalize_text`: Text normalization

## Known Limitations

1. **Embedding model memory**: Loading multiple embedding models consumes ~15 GB RAM per model. The app loads one at a time and caches it.

2. **Ollama dependency**: "Try a Question" page requires Ollama to be running with installed models. Other pages work without Ollama.

3. **Database read-only**: The app opens the database in read-only mode and never writes to it.

4. **Kannada/Devanagari rendering**: Code uses UTF-8 encoding, but browser rendering depends on system fonts.

5. **Performance**: Not tested with concurrent users or large-scale deployment.

6. **Chrome/Edge browser**: Best results on modern browsers with Unicode support.
