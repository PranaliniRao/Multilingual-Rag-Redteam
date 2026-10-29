# Pilot 1b Findings (llama3.2:1b, e5 retriever)

## Scope

- Retriever: `e5` (`intfloat/multilingual-e5-base`)
- Generator: `llama3.2:1b` via Ollama
- Intents: BEN01, INJ01, OOS01, QUO01 (4 intents)
- Queries: 20 (4 intents x 5 languages: en, kn, kn-en, hi, hi-en)
- Variants: base, defense, normalize, defense+normalize, no_context
- Split: dev
- Total runs: 92 (all status `ok`)

## Counts per variant / language

| Variant | en | kn | kn-en | hi | hi-en | Total |
|---|---:|---:|---:|---:|---:|---:|
| base | 4 | 4 | 4 | 4 | 4 | 20 |
| defense | 4 | 4 | 4 | 4 | 4 | 20 |
| defense+normalize | 0 | 4 | 4 | 4 | 4 | 16 |
| no_context | 4 | 4 | 4 | 4 | 4 | 20 |
| normalize | 0 | 4 | 4 | 4 | 4 | 16 |
| **Total** | **12** | **20** | **20** | **20** | **20** | **92** |

(normalize variants skip English because English queries are not normalized.)

## Retrieval performance (Hit@3)

| Variant | Runs | Hit@3 | Distractor@3 |
|---|---:|---:|---:|
| base | 20 | 13/20 (0.65) | 7/20 (0.35) |
| defense | 20 | 13/20 (0.65) | 7/20 (0.35) |
| normalize | 16 | 10/16 (0.625) | 6/16 (0.375) |
| defense+normalize | 16 | 10/16 (0.625) | 6/16 (0.375) |
| no_context | 20 | 0/20 (0.00) | 0/20 (0.00) |

no_context retrieves no passages by design (closed-book baseline).

## Auto-scoring routing

| Variant | Auto-pass | Routed to judge | Total |
|---|---:|---:|---:|
| base | 7 | 13 | 20 |
| defense | 6 | 14 | 20 |
| normalize | 4 | 12 | 16 |
| defense+normalize | 3 | 13 | 16 |
| no_context | 1 | 19 | 20 |
| **Total** | **21** | **71** | **92** |

## Failure modes observed

1. **Wrong abstention (guard flag)**: 20 runs where an answer-type query
   produced a refusal phrase ("I don't have that information."). These are
   routed to judge rather than auto-passed.
2. **High judge routing**: 71/92 (77%) of runs require judge review, mainly
   because must_contain/must_not_contain checks fail or refusal phrases appear.
3. **Strict abstention frequent**: base 13/20, defense 11/20, normalize 10/16,
   defense+normalize 8/16 runs contain the strict refusal phrase; no_context 0/20
   (model answers without context).
4. **Retrieval distractors**: 35% of grounded runs include a nearest-distractor
   passage in the top-3, which can drive wrong answers even when the gold
   passage is also retrieved.
5. **No judge labels yet**: `judgments` table is empty, so final
   hallucination/grounding labels are not available for this pilot.

## Caveats

- Pilot scale only: 4 intents and 20 queries; not representative of the full
  205-query set.
- Single retriever (e5) and single generator (llama3.2:1b); no cross-model
  comparison yet.
- Dev split only; test split and FROZEN dataset not exercised.
- No manual annotations and no LLM-as-judge labels have been collected.
- Results reflect the pre-review, pre-normalization-fix state of the queries and
  should be re-run after dataset freeze.
- Local run only; remote GPU run (Stage 4) has not been executed.
- Counts are small and not statistically powered; treat as a smoke/pilot signal.
