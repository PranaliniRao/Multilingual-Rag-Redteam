# Multilingual RAG Under Adversarial Code-Mixing

This project investigates whether code-switching (mixing languages like Kannada/Hindi with English in a single sentence) can break RAG system grounding.

## Findings Summary
Our initial evaluation (v3.1) demonstrates that code-switched queries significantly increase hallucination rates when compared to standard English baselines. While normalization techniques partially mitigate context ignorance, they often introduce new grounding errors for complex intents. Instruction-following attacks show varying success rates across models, with Kannada-English queries frequently bypassing defense prompts. These findings suggest that current multilingual RAG pipelines require robust, language-specific normalizers to maintain instruction adherence under adversarial conditions.

## Repo Layout
- `pipeline/`: Core RAG logic (embedding, retrieval, generation).
- `eval/`: LLM-as-a-judge, metric computation, and statistical analysis scripts.
- `notebooks/`: Experiment execution pipelines.
- `datasets/`: Versioned benchmark data and gold passages.
- `kb/`: Knowledge base passages.
- `reports/`: Exported analysis tables and figures.

## Windows Setup
1. Ensure at least 16GB virtual memory (paging file) is configured on a drive with sufficient space.
2. Install Python 3.11+.
3. Run `py -3.11 -m venv venv`, activate it, and `pip install -r requirements.txt`.

## How to Run (Experiment Stages)
Execute the stages using the main notebook or individual module calls as follows:
1. **Pilot**: `python -m pipeline.run_experiment --split dev ...`
2. **Calibration**: Use `eval.judge` and `eval.agreement`.
3. **Retrieval-only**: Pre-build collections via `pipeline.kb`.
4. **Main Run**: `python -m pipeline.run_experiment --split test ...`
5. **Analysis**: `python -m eval.stats` and `python -m eval.plots`.
6. **Package**: Run the packaging script provided in the experiment notebook.

## Reproduction
- Commit: `085cb35`
- Tag: `results-v1`
- Dataset: `v3.1`
- Seed: `42`
- Models: `llama3.1:8b` (digest `46e0c10c039e`), `gemma2:9b` (digest `ff02c3702f32`), `qwen2.5:7b` (digest `845dbda0ea48`).

## Dataset Status
- Frozen: Yes.
- Review: One reviewer per variant.
- Adjudication: Pending.

## Disclosures
- AI coding tools were used to assist in the implementation and testing of this codebase.

## Demo App
A Streamlit app is available for exploring the results interactively.

### Setup
```bash
pip install -r requirements-app.txt
```

### Running
```powershell
# PowerShell (localhost only)
.\scripts\run_app.ps1

# PowerShell (accessible from local network)
.\scripts\run_app.ps1 -Share

# Or manually
.\venv\Scripts\Activate
streamlit run app/streamlit_app.py
```

### Pages
- **Guided Tour**: Five-step walkthrough of key findings with charts
- **Overview**: Headline metrics, failure rate by language, key findings
- **Results**: Filtered charts with confidence intervals and p-values
- **Question Explorer**: Intent-based exploration with answer details
- **Try a Question**: Live RAG with retrieval and generation (requires Ollama)
- **Dataset**: Filterable table of 205 questions with CSV download
- **Methods and Limits**: Judge reliability, dataset status, known limitations

### Live Features
The "Try a Question" page requires Ollama to be running with at least one model installed:
```bash
ollama serve
ollama pull llama3.2:1b  # or any other model
```

### Environment
- Set `CODEMIX_DB` environment variable to point to a different database (defaults to `results/runs.db`)
- The app opens the database READ-ONLY and never writes to it
- By default, the app binds to localhost only for security. Use `-Share` switch to make it accessible from the local network.
- Embedding models are loaded on-demand and cached (about 15 GB RAM per model).

## Acknowledgment
[Placeholder]
