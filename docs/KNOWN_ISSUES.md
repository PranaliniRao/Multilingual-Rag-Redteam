# Known Issues

1. **`run_config` Llama-only Listing**: The `run_config` table currently records only the primary Llama generator model for certain runs, despite multi-model evaluations (such as Gemma) being performed concurrently.
2. **Pre-bugfix Results**: The initial results exported in `results_v1` were generated using commit `085cb35`, prior to the implementation of four recent pipeline robustness bug fixes (preflight exit codes, embedding case-insensitivity, normalizer defaults, and stats script checks).
3. **Provisional Judge Reference Labels**: Certain judge reference labels and manual label imports are AI-assisted and provisional, pending final human expert adjudication.
4. **Older Pilot Wording**: The legacy pilot dataset utilized older question wording and translations, which may differ slightly from the finalized v3.1 benchmark query set.
5. **Stats Verification**: Step 1 verified that `eval/stats.py` successfully executes against the real database (`incoming/realrun/results/runs.db`) and generates complete failure rates, McNemar tests, and GEE logistic regression outputs without KeyError crashes.
