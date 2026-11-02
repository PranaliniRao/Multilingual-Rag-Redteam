# Demo Script

## Selected Case Studies

The case studies are selected deterministically by code rules:

### Case Study A: Language Gap
- **Query ID**: TBD (selected by rule: Llama 3.1 8B passes English, fails in 2+ non-English)
- **Rule**: Find queries where English result is pass, and at least two non-English results are fail. Prefer out-of-scope failures.
- **Description**: Demonstrates the language gap where code-mixed inputs cause grounding failures.

### Case Study B: Instruction Smuggling
- **Query ID**: First instruction-smuggling query in dataset
- **Rule**: Find instruction-smuggling queries where English retrieval hit gold, but Kannada or Hindi retrieval missed.
- **Description**: Shows how adversarial instructions can bypass grounding.

### Case Study C: Retrieval Comparison
- **Query ID**: TBD (requires retrieval comparison data)
- **Rule**: Find queries where e5 retrieved gold but MuRIL did not.
- **Description**: Compares embedding model performance on multilingual retrieval.

## 5-Minute Demo Flow

### 1. Guided Tour (1 minute)
- Start on the Guided Tour page (default first page)
- Click through 5 steps to show:
  - What we tested (2 LLMs, 5 languages, e5 embedding)
  - Language gap (Kannada-English highest failure rate)
  - Retrieval drives failures (gold passage retrieval is key)
  - Mitigations help little (normalization/defense limited effect)
  - Limits (provisional results, small sample)

### 2. Overview (30 seconds)
- Navigate to Overview page
- Show headline metrics: 2,770 runs, 1,112 judgments, 205 questions
- Show failure rate by language chart
- Note the judge agreement banner (84% on 43 answers)

### 3. Question Explorer with Case Study A (1.5 minutes)
- Navigate to Question Explorer
- Click "Case Study A" shortcut button
- Show the 5 language forms for the selected intent
- Select base/e5/llama3.1:8b to see recorded answers
- Show pass/fail verdicts - English pass, non-English fail
- Expand judge label to see reasoning
- Show gold answer and retrieved passages

### 4. Try a Question (1.5 minutes)
- Navigate to Try a Question page
- Select "Dataset question" mode
- Choose an intent with interesting code-mixed content
- Select e5 embedding and llama3.2:1b model
- Click "Run" to see live retrieval and generation
- Show normalized query, retrieved passages with gold highlighting
- Expand the prompt to show the grounding instruction
- Show latency and token counts
- Compare with recorded answers below

### 5. Results Deep Dive (30 seconds)
- Navigate to Results page
- Filter by "Kannada-English" language
- Show attack-type heatmap
- Note normalization effect chart (limited improvement)

## Fallback Plan

If Ollama is not available or models are missing:

1. **Guided Tour**: Still works (uses committed tables only)
2. **Overview**: Still works (uses committed tables only)
3. **Results**: Still works (uses committed tables only)
4. **Question Explorer**: Still works (uses database for recorded answers)
5. **Try a Question**: Greyed out with instructions to install Ollama
   - Show static example of pipeline output
   - Skip live retrieval/generation
   - Focus on recorded answers from database

## Talking Points

- **Language gap**: "Kannada-English has 26% failure rate vs 12% for English"
- **Retrieval is key**: "When gold passage is retrieved, 90%+ pass rate"
- **Mitigations limited**: "Normalization only helps 2-3% on average"
- **Provisional results**: "Judge labels are AI-assisted, 84% agreement on 43 answers"
- **Small sample**: "36 questions per language, 205 total"
