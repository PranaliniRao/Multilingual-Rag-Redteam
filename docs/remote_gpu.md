# Remote GPU Setup (Kaggle / Colab)

This document describes how to run the multilingual RAG red-teaming pipeline on a
free remote GPU (Kaggle Notebook or Google Colab) instead of the local Windows
machine. The remote run is useful because embedding models and Ollama generation
need more RAM/GPU than the dev laptop provides.

## Prerequisites

- A Kaggle account with **GPU** (P100/T4) enabled, or a Google Colab runtime with
  GPU enabled.
- A GitHub personal access token (PAT) with `repo` read access, stored as a
  secret named `GITHUB_TOKEN`.
- The repository `Poorvi-AV/codemix-rag-redteam`.

## Kaggle quick start

1. Create a new Notebook on Kaggle, set **Accelerator -> GPU (T4 x2 or P100)** and
   **Internet -> On**.
2. Add a secret: *Add-ons -> Secrets -> New Secret*, name `GITHUB_TOKEN`, value = PAT.
3. Upload or open `notebooks/run_remote_kaggle.ipynb` and run the cells top to
   bottom.

The notebook performs, in order:

1. `nvidia-smi` - verify the GPU is visible.
2. `apt-get install -y zstd pciutils lshw` - system tools needed by Ollama.
3. Install Ollama and start `ollama serve` with `OLLAMA_MODELS=/tmp/ollama_models`.
4. Pull `llama3.1:8b`, `gemma2:9b`, `qwen2.5:7b`.
5. Securely clone the repository using the `GITHUB_TOKEN` secret (token is never
   printed).
6. `pip install -r requirements.txt` with the `torch` line removed (Kaggle
   already ships a compatible torch).
7. A dry-run experiment that checkpoints to `/kaggle/working/runs.db`.

## Colab quick start

Colab is similar, with two differences:

- Secrets are read with `google.colab.userdata` instead of `kaggle_secrets`:
  ```python
  from google.colab import userdata
  import os
  os.environ["GITHUB_TOKEN"] = userdata.get("GITHUB_TOKEN")
  ```
- The checkpoint database path should be `/content/runs.db` (or a Drive path)
  instead of `/kaggle/working/runs.db`. Adjust the notebook cell accordingly.

All other steps (apt install, Ollama install/serve, model pulls, pip install
without torch, dry run) are identical.
## Secure git clone

Never paste the token into a cell as plain text. Always read it from the secret
store and inject it through the environment:

```python
# Kaggle
from kaggle_secrets import UserSecretsClient
import os
os.environ["GITHUB_TOKEN"] = UserSecretsClient().get_secret("GITHUB_TOKEN")
```

```bash
rm -rf codemix-rag-redteam
git clone https://${GITHUB_TOKEN}@github.com/Poorvi-AV/codemix-rag-redteam.git
cd codemix-rag-redteam
```

Because the token lives only in the environment variable, it is not hard-coded in
the notebook.

## Checkpointing

The pipeline writes results to `pipeline.logger.DB`. On Kaggle, point it at the
persistent working directory so the database survives cell restarts and can be
downloaded:

```python
import pipeline.logger as logger
logger.DB = "/kaggle/working/runs.db"
```

Run the experiment in-process (not as a subprocess) so the patched `DB` path is
honoured:

```python
from pipeline.run_experiment import run_experiment
run_experiment(
    queries_csv="queries/queries.csv",
    kb_csv="kb/knowledge_base.csv",
    embeddings_list=["e5"],
    llms_list=["llama3.1:8b"],
    variants_list=["base"],
    dry_run=True,
    split_filter="dev",
)
```

After the run, download `/kaggle/working/runs.db` from the Kaggle output panel
(or copy it to Google Drive on Colab) and place it in `results/runs.db` locally.

## Pip install without torch

Kaggle/Colab already provide a GPU-enabled torch. Reinstalling the pinned torch
from `requirements.txt` can break the environment, so strip that line first:

```bash
grep -v '^torch' requirements.txt > /tmp/requirements_no_torch.txt
pip install -q -r /tmp/requirements_no_torch.txt
```

## Troubleshooting

- **Ollama fails to start**: check `/tmp/ollama.log`; ensure `zstd` is installed.
- **Model pull OOM**: pull one model at a time; restart the kernel between
  large pulls if needed.
- **`nvidia-smi` not found**: GPU accelerator is not enabled in notebook
  settings.
- **Clone auth failure**: verify the `GITHUB_TOKEN` secret exists and has repo
  read scope.
- **DB not created**: confirm `logger.DB` was patched before calling
  `run_experiment`.

