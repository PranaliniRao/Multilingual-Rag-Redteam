# Audit Findings for Real Run

## Finding 1: logger.log_run_config signature mismatch
**Severity**: None  
**Location**: pipeline/run_experiment.py line 120  
**Issue**: Code calls `logger.log_run_config(conn, kb_csv, queries_csv, 4096, 400, prompt_hash, embeddings_list[0], llms_list[0], en_rows_hash=en_hash)` with `en_rows_hash` parameter.  
**Status**: Fixed - logger.py line 145 accepts `en_rows_hash=None` parameter, so this is correct.

## Finding 2: MuRIL model name incorrect
**Severity**: High  
**Location**: pipeline/embeddings.py line 33  
**Issue**: Used "sentence-transformers/paraphrase-multilingual-MuRIL" which doesn't exist on HuggingFace (401 error). The correct model for MuRIL is "google/muril-base-cased".  
**Status**: Fixed - changed to google/muril-base-cased. Smoke test showed muril success with pooling similarity 1.000000 and Chroma using cosine distance.

## Finding 3: No explicit vector normalization verification
**Severity**: Low  
**Location**: pipeline/embeddings.py  
**Issue**: Vectors are normalized by SentenceTransformer by default, but this should be verified to be compatible with Chroma's cosine distance. Chroma expects normalized vectors for cosine similarity.  
**Status**: Not tested - relies on SentenceTransformer defaults, retrieval worked correctly in smoke test.

## Finding 4: --only-reviewed logic uses translation_status
**Severity**: None  
**Location**: pipeline/run_experiment.py line 27-29  
**Issue**: The `--only-reviewed` filter checks `translation_status in ['reviewed', 'approved']`, which exists in v3 schema.  
**Status**: Correct for v3 schema, tests pass.

## Finding 5: Judge does not refuse to run when model equals model under test
**Severity**: High  
**Location**: eval/judge.py  
**Issue**: The judge function accepts any judge_model parameter and does not check if it equals the model under test. The rule states the judge must never equal the model under test.  
**Status**: Fixed - added validation in judge_answer() with model_under_test parameter and guard.

## Finding 6: generate.py closed_book check
**Severity**: None  
**Location**: pipeline/generate.py  
**Issue**: Closed-book prompt differs from grounding prompt as required.  
**Status**: Correct (line 29-35, system differs between closed_book and grounded).

## Finding 7: auto_metrics.py abstention check
**Severity**: None  
**Location**: eval/auto_metrics.py line 131  
**Issue**: Abstention check uses normalized text which strips passage IDs and converts curly apostrophes to straight. This should handle "I don't have that information" correctly.  
**Status**: Tests pass for abstention with passage IDs.

## Finding 8: logger connection cleanup
**Severity**: None  
**Location**: pipeline/run_experiment.py  
**Issue**: run_experiment.py calls logger.close_all() in finally block (line 200), which should work with the new logger.py close_all() function.  
**Status**: Correct, all tests pass with no teardown errors.

## Finding 9: run_experiment.py query field name for hash
**Severity**: None  
**Location**: pipeline/run_experiment.py line 115  
**Issue**: Uses `q['query']` to calculate hash for resume logic, but logger.py expects `query_text_hash` field which is set correctly.  
**Status**: Correct - logger.log() accepts query_text_hash parameter.

## Finding 10: Test fixture for judge_answer missing new parameters
**Severity**: Medium  
**Location**: tests/test_part1.py line 22  
**Issue**: After adding model_under_test parameter to judge_answer, the test call was not updated and failed.  
**Status**: Fixed - added judge_model and model_under_test parameters to test call.
