# STAGE 5 - Retrieval Analysis and Merge Script

## What was done

1. **Merge script**: Created `scripts/merge_runs.py` to merge a remote `runs.db`
   into a local `runs.db` by `(query_id, embedding, llm, variant)`. It does not
   overwrite rows with `status='ok'`, merges `judgments`, `manual_labels` and
   `scores` with run-id remapping, and refuses to merge when dataset hashes
   (`kb_hash`, `queries_hash`, `en_rows_hash`) mismatch.

2. **Retrieval-only benchmark**: Ran 205 queries x 3 embeddings (e5, LaBSE,
   MuRIL) and computed Hit@3, distractor-in-top-3, and mean gold rank.
   Results saved to `results/retrieval_only.json` and
   `results/retrieval_only.csv`.

3. **Report**: Created `reports/retrieval_only.md` with findings and a decision
   rule check. e5 passes the gate (Hit@3 0.956); LaBSE (0.837) and MuRIL
   (0.474) fail. MuRIL is dropped pending a sentence-tuned checkpoint.

4. **Tests**: Added `tests/test_merge_runs.py` (4 tests) covering insert,
   skip-on-ok, hash mismatch refusal, and judgment remapping.

## Commands

```bash
python -m pytest tests/test_merge_runs.py -q
python scripts/retrieval_eval.py
```

## Raw outputs

### Merge tests
```
4 passed in 0.41s
```

### Retrieval benchmark (overall)
```
e5:     Hit@3=0.956 (129/135), Distractor@3=0.571, mean gold rank=1.12
LaBSE:  Hit@3=0.837 (113/135), Distractor@3=0.366, mean gold rank=1.45
MuRIL:  Hit@3=0.474 (64/135),  Distractor@3=0.377, mean gold rank=1.55
```

## Failures

None

## Open questions

- Whether to keep LaBSE as a secondary retriever in generation runs.
- Whether a sentence-tuned MuRIL checkpoint is available.

## Decisions taken

1. e5 is the primary retriever for all generation runs.
2. MuRIL is excluded from generation until a sentence-tuned checkpoint exists.
3. Merge refuses mismatched dataset hashes to prevent cross-dataset contamination.
4. Merge never overwrites `status='ok'` rows.
