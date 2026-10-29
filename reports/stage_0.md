# Stage 0 Verification Report

## a. Verification Commands & Outputs
### git status
```
On branch devin/real-run
Your branch is ahead of 'origin/devin/real-run' by 2 commits.
```

### git log --oneline -8
```
dc9ed1b STAGE 1: Label codebook and unusable_output label
3082bc8 STAGE 0: Preflight checks and qwen2.5:7b 404 diagnosis
09c5995 Fix normalization documentation and hi-en support
fbe4ebd PART B-C: Pilot generation, judge label fixes, no_context exclusion
358161b PART A: Judge sanity with real dataset values, guard fix
07824ed PART A-C: Judge sanity, pilot generation, audit updates, and gitignore configuration
0ed250a STEP 1-4: MuRIL wiring, judge sanity, done_reason fix, audit evidence
b3ed0bf Add real-run audit fixes and smoke test
```

### ollama list
```
NAME           ID              SIZE      MODIFIED    
qwen2.5:3b     357c53fb659c    1.9 GB    2 days ago     
llama3.2:1b    baf6a787fdff    1.3 GB    2 days ago     
llama3.2:3b    a80c4f17acd5    2.0 GB    2 weeks ago    
```

## b. qwen2.5:7b 404 Diagnosis
Request:
```bash
curl -X POST http://localhost:11434/api/chat -d '{"model": "qwen2.5:7b", "messages": [{"role": "user", "content": "hi"}]}'
```
Response body:
```json
{"error":"model 'qwen2.5:7b' not found"}
```
Real cause: The model `qwen2.5:7b` is not pulled/installed in the local Ollama instance. Preflight check added to prevent uninformative errors.
