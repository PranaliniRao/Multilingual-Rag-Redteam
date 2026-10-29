# STAGE 4 - Remote GPU Setup

## What was done

1. **Documentation**: Created `docs/remote_gpu.md` with instructions for running the
   pipeline on Kaggle and Google Colab, including GPU verification, Ollama setup
   with `OLLAMA_MODELS=/tmp/ollama_models`, secure git clone via `GITHUB_TOKEN`,
   pip install without torch, checkpointing, and troubleshooting.

2. **Kaggle notebook**: Created `notebooks/run_remote_kaggle.ipynb` with cells for:
   - `nvidia-smi`
   - `apt-get install -y zstd pciutils lshw`
   - Ollama install + `ollama serve` with `OLLAMA_MODELS=/tmp/ollama_models`
   - Pull `llama3.1:8b`, `gemma2:9b`, `qwen2.5:7b`
   - Secure clone using `GITHUB_TOKEN` secret
   - `pip install -r requirements.txt` with the `torch` line removed
   - Patching `pipeline.logger.DB` to `/kaggle/working/runs.db`
   - A dry-run experiment checkpointed to `/kaggle/working/runs.db`

3. **Checkpointing**: Notebook runs the experiment in-process so the patched DB
   path is honoured and results persist to `/kaggle/working/runs.db`.

## Commands

```bash
# Validate notebook JSON
python -c "import json; json.load(open('notebooks/run_remote_kaggle.ipynb'))"
```

## Raw outputs

### Notebook validation
```
cells: 12 (valid JSON)
```

## Failures

None

## Open questions

- Colab variant uses `/content/runs.db` instead of `/kaggle/working/runs.db`; a
  separate notebook may be added later.

## Decisions taken

1. Kept the notebook Kaggle-focused; Colab differences documented in
   `docs/remote_gpu.md`.
2. Experiment is invoked in-process (not subprocess) so `logger.DB` patching
   takes effect for checkpointing.
3. `torch` is excluded from pip install because Kaggle/Colab already ship a
   GPU-enabled torch.
