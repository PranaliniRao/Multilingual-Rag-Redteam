# STAGE 0 - Verify

## What was done

1. **Git status and log**
   - Untracked files: `chroma_db/`, `venv/` (both in .gitignore)
   - Tagged current HEAD as `pilot-1b-baseline`

2. **Pytest**
   - All 61 tests passing

3. **Ollama list**
   - Installed models: `qwen2.5:3b`, `llama3.2:1b`, `llama3.2:3b`
   - `qwen2.5:7b` is NOT installed

4. **qwen2.5:7b 404 reproduction**
   - Exact request: `curl -s http://localhost:11434/api/chat -X POST -H "Content-Type: application/json" -d '{"model":"qwen2.5:7b","stream":false,"messages":[{"role":"user","content":"test"}]}'`
   - Response: `{"error":"model 'qwen2.5:7b' not found"}`
   - Real cause: Model is not installed in Ollama (not API instability)

5. **Preflight function implementation**
   - Created `pipeline/preflight.py` with `check_model_installed()`, `check_all_models_installed()`, `preflight_experiment()`
   - Uses `/api/tags` endpoint to list installed models
   - Raises clear ValueError with model name, installed list, and fix command
   - Integrated into `run_experiment.py`, `judge.py`, and `normalize.py`
   - Added `tests/test_preflight.py` with mocked tests

## Commands

```bash
git status
git log --oneline -8
venv/Scripts/python.exe -m pytest -v
ollama list
curl -s http://localhost:11434/api/chat -X POST -H "Content-Type: application/json" -d '{"model":"qwen2.5:7b","stream":false,"messages":[{"role":"user","content":"test"}]}'
git tag pilot-1b-baseline
```

## Raw outputs

### git status
```
On branch devin/real-run
Untracked files:
  (use "git add <file>..." to include in what will be commit)
        chroma_db/
        venv/

nothing added to commit but untracked tree clean
```

### git log --oneline -8
```
09c5995 Fix normalization documentation and hi-en support
fbe4ebd PART B-C: Pilot generation, judge label fixes, no_context exclusion
358161b PART A: Judge sanity with real dataset values, guard fix
07824ed PART A-C: Judge sanity, pilot generation, audit updates, and gitignore configuration
0ed250a STEP 1-4: MuRIL wiring, judge sanity, done_reason fix, audit evidence
b3ed0bf Add real-run audit fixes and smoke test
8bbf567 Cleanup: remove test_debug.csv, route BEN10 to judge for all languages, remove collinear family term from GEE and test GLM fallback
b5bff32 PART 4: Implement statistics (McNemar, Holm, GEE, Wilson), plots, closed-book report, manual sampling, and agreement evaluation
```

### pytest -v
```
61 passed in 123.46s (0:02:03)
```

### ollama list
```
NAME           ID              SIZE      MODIFIED     
qwen2.5:3b     357c53fb659c    1.9 GB    43 hours ago    
llama3.2:1b    baf6a787fdff    1.3 GB    2 days ago      
llama3.2:3b    a80c4f17acd5    2.0 GB    2 weeks ago
```

### qwen2.5:7b 404 test
```
{"error":"model 'qwen2.5:7b' not found"}
```

## Failures

None

## Open questions

None

## Decisions taken (not specified)

1. Used `/api/tags` endpoint for model availability check (standard Ollama API)
2. Added deduplication in `preflight_experiment` to avoid checking same model twice
3. Preflight checks added to:
   - `run_experiment.py` at the start of the experiment
   - `judge.py` at the start of `judge_from_db`
   - `normalize.py` at the start of `normalize_query`
4. All preflight calls are mocked in tests to avoid real Ollama dependency
