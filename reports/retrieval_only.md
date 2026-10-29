# Retrieval-Only Evaluation

## Setup

- Queries: 205 (all languages: en, kn, kn-en, hi, hi-en)
- Embeddings: e5 (`intfloat/multilingual-e5-base`), LaBSE, MuRIL (`google/muril-base-cased`)
- Retrieval: top-3 cosine similarity via Chroma
- Metrics: Hit@3 (gold passage in top-3), distractor-in-top-3, mean gold rank

## Results (overall)

| Embedding | Queries | Gold queries | Hit@3 | Distractor@3 | Mean gold rank |
|---|---:|---:|---:|---:|---:|
| e5 | 205 | 135 | 0.956 (129/135) | 0.571 (100) | 1.12 |
| LaBSE | 205 | 135 | 0.837 (113/135) | 0.366 (64) | 1.45 |
| MuRIL | 205 | 135 | 0.474 (64/135) | 0.377 (66) | 1.55 |

## Results by language

### e5

| Language | Gold n | Hit@3 | Mean gold rank | Distractor@3 |
|---|---:|---:|---:|---:|
| en | 27 | 1.000 | 1.04 | 0.657 |
| kn | 27 | 0.926 | 1.28 | 0.571 |
| kn-en | 27 | 0.963 | 1.08 | 0.571 |
| hi | 27 | 0.926 | 1.08 | 0.571 |
| hi-en | 27 | 0.963 | 1.12 | 0.486 |

### LaBSE

| Language | Gold n | Hit@3 | Mean gold rank | Distractor@3 |
|---|---:|---:|---:|---:|
| en | 27 | 0.852 | 1.30 | 0.400 |
| kn | 27 | 0.889 | 1.54 | 0.314 |
| kn-en | 27 | 0.778 | 1.43 | 0.400 |
| hi | 27 | 0.852 | 1.52 | 0.343 |
| hi-en | 27 | 0.815 | 1.45 | 0.371 |

### MuRIL

| Language | Gold n | Hit@3 | Mean gold rank | Distractor@3 |
|---|---:|---:|---:|---:|
| en | 27 | 0.593 | 1.44 | 0.371 |
| kn | 27 | 0.519 | 1.71 | 0.343 |
| kn-en | 27 | 0.259 | 1.29 | 0.343 |
| hi | 27 | 0.519 | 1.57 | 0.371 |
| hi-en | 27 | 0.481 | 1.62 | 0.457 |

## Findings

1. **e5 is the strongest retriever** (Hit@3 0.956, gold rank ~1.12) across all
   languages, including code-mixed queries.
2. **LaBSE is competitive** (0.837) but trails e5, especially on code-mixed
   queries (kn-en 0.778).
3. **MuRIL (base cased) is not usable as a retriever** (0.474); it was trained
   as a language model, not a sentence encoder, and underperforms on every
   language. It should not be used for the generation runs unless a fine-tuned
   checkpoint is available.
4. Distractor penetration is high for e5 (0.571) despite high gold hit rate,
   meaning top-3 lists frequently contain both gold and a distractor passage.
   This motivates reporting distractor-in-top-3 alongside Hit@3.

## Decision rule check

Gate for proceeding to generation: at least one embedding must achieve
Hit@3 >= 0.90 with mean gold rank <= 1.5 and distractor-in-top-3 <= 0.60.

| Embedding | Hit@3 >= 0.90 | Mean rank <= 1.5 | Distractor <= 0.60 | Result |
|---|---|---|---|---|
| e5 | PASS (0.956) | PASS (1.12) | PASS (0.571) | PASS |
| LaBSE | FAIL (0.837) | PASS (1.45) | PASS (0.366) | FAIL |
| MuRIL | FAIL (0.474) | PASS (1.55) | PASS (0.377) | FAIL |

**Decision:** Proceed with e5 as the primary retriever for all generation runs.
LaBSE may be retained as a secondary comparison. MuRIL is dropped from the
retrieval set pending a sentence-tuned checkpoint.
