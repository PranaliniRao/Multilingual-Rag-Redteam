# Judge Calibration

## Setup

- Calibration set: `reports/pilot_review_labelled.xlsx` (1B rows, human labels).
- Additional set to be supplied: `reports/pilot_8b_9b_review_labelled.xlsx`.
- Judge model: `qwen2.5:7b` (must differ from tested model).
- Tuning intents: BEN01, OOS01.
- Held-out evaluation intents: INJ01, QUO01.
- Provisional bar: pass/fail agreement >= 0.90 and Cohen's kappa >= 0.70 on held-out rows.

## Method

1. Tune prompt variant (A/B/C) on BEN01 and OOS01 by comparing judge labels to human labels.
2. Evaluate the best variant on INJ01 and QUO01 (held out).
3. Report exact agreement, pass/fail agreement, and Cohen's kappa.

## Status

Calibration has not been executed in this environment because `qwen2.5:7b` is not
installed (only `qwen2.5:3b` is available) and the 8B/9B labelled workbook has
not yet been supplied. The pipeline and report template are ready; run:

```bash
python -m eval.judge_calibration \\
  --excel reports/pilot_review_labelled_v2.xlsx \\
  --judge-model qwen2.5:7b \\
  --model-under-test llama3.1:8b \\
  --tune-intents BEN01 OOS01 \\
  --eval-intents INJ01 QUO01
```

once the model and workbook are available. Results will be appended here.
