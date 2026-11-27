
# Multilingual RAG Red-Teaming

### Adversarial Reliability and Code-Mixed Robustness Evaluation Framework

![Python](https://img.shields.io/badge/Python-3776AB?style=flat&logo=python&logoColor=white)
![Streamlit](https://img.shields.io/badge/Streamlit-FF4B4B?style=flat&logo=streamlit&logoColor=white)
![Ollama](https://img.shields.io/badge/Ollama-000000?style=flat)
![ChromaDB](https://img.shields.io/badge/ChromaDB-Vector_Database-8B5CF6)
![Dataset](https://img.shields.io/badge/Dataset-v3.1-6366F1)
![Research](https://img.shields.io/badge/Project-NLP_Research-EC4899)

## 1. Project Overview

Multilingual RAG Red-Teaming is a research framework designed to investigate the reliability, robustness, and adversarial vulnerabilities of Retrieval-Augmented Generation (RAG) systems when exposed to multilingual and code-mixed queries.

The system uses the RV University Student Handbook 2025–2026 as its domain-specific knowledge base and evaluates whether RAG systems can retrieve relevant information, generate grounded responses, resist adversarial instructions, and handle linguistic variations.

The project also investigates whether query normalization and defensive prompting can mitigate failures without compromising the accuracy and usefulness of legitimate responses.

Unlike a conventional document-based chatbot, this framework focuses on systematic experimentation, failure analysis, comparative evaluation, and research reproducibility.

## 2. Problem Statement

Retrieval-Augmented Generation systems depend on effective semantic retrieval and reliable language generation. However, their performance may deteriorate when users communicate in multilingual, informal, or code-mixed languages.

Additionally, adversarial instructions embedded within user queries can manipulate model responses, resulting in unsupported answers, incorrect policy interpretations, unnecessary abstention, or hallucinations.

This research investigates these vulnerabilities and evaluates potential mitigation strategies within a controlled academic knowledge base.

## 3. Research Objectives

- Evaluate RAG reliability across multilingual and code-mixed queries.
- Compare the retrieval performance of E5, MuRIL, and LaBSE embedding models.
- Investigate the effect of query normalization on retrieval and answer generation.
- Evaluate susceptibility to prompt injection and adversarial instructions.
- Assess the effectiveness of defensive prompting.
- Distinguish retrieval failures from generation failures.
- Examine the trade-off between answer correctness, safety, and unnecessary abstention.
- Provide an interactive platform for inspecting recorded and live experimental results.

## 4. Project at a Glance

| Research Component | Details |
|---|---|
| Knowledge source | RV University Student Handbook 2025–2026 |
| Dataset version | v3.1 |
| Benchmark questions | 205 |
| Knowledge base passages | 34 |
| Supported language categories | 5 |
| Embedding models | 3 |
| Primary prompt configurations | 3 |
| Recorded experimental runs | 2,770 |
| Recorded judgments | 1,112 |
| Application framework | Streamlit |
| Vector database | ChromaDB |
| Local inference | Ollama |

Recorded experimental configurations and live testing configurations are maintained separately to preserve research reproducibility.

## 5. Supported Languages

| Language | Code | Description |
|---|---|---|
| English | en | English queries |
| Kannada | kn | Kannada script |
| Hindi | hi | Devanagari script |
| Kanglish | kn-en | Kannada-English code-mixed queries |
| Hinglish | hi-en | Hindi-English code-mixed queries |

The benchmark includes linguistic variations that allow the system to be evaluated across equivalent or related question intents.


## 6. System Architecture

### RAG Execution Pipeline

```text
                 User Query
                      |
              Language Detection
                      |
          Optional Query Normalization
                      |
              RAG Configuration
                      |
        +-------------+-------------+
        |                           |
   Base / Defense              No Context
        |                           |
  Selected Embedding                |
  (E5 / MuRIL / LaBSE)              |
        |                           |
  ChromaDB Retrieval                |
        |                           |
  Top-3 Evidence Passages           |
        |                           |
        +-------------+-------------+
                      |
              Prompt Construction
                      |
              LLM via Ollama
                      |
              Generated Response
                      |
        +-------------+-------------+
        |                           |
  Benchmark Question          Custom Question
        |                           |
  Automatic Evaluation        Manual Verification
        |                           |
        +-------------+-------------+
                      |
              Research Dashboard
```

Normalization may be applied before or after retrieval depending on the selected experimental configuration.

### Knowledge Base Preparation

```text
              RV University Student Handbook
                           |
                Curated Knowledge Passages
                           |
                  Gold Passages CSV
                     (34 passages)
                           |
         +-----------------+-----------------+
         |                 |                 |
    E5 Embedding     MuRIL Embedding   LaBSE Embedding
         |                 |                 |
    ChromaDB E5      ChromaDB MuRIL    ChromaDB LaBSE
    Collection       Collection        Collection
    (34 passages)    (34 passages)     (34 passages)
```

Each embedding model maintains an independent ChromaDB collection containing the same 34 knowledge passages, enabling controlled comparative evaluation.


## 7. Embedding Models

The framework supports three independently selectable embedding models.

| Model | Model Identifier | Purpose |
|---|---|---|
| E5 | intfloat/multilingual-e5-base | Multilingual semantic retrieval |
| MuRIL | google/muril-base-cased | Indian-language representation and retrieval comparison |
| LaBSE | sentence-transformers/LaBSE | Language-agnostic sentence representation |

### E5

E5 provides multilingual semantic embeddings and serves as an important retrieval baseline for evaluating English, native-script, and code-mixed queries.

### MuRIL

MuRIL is designed for Indian-language representations, including multilingual and transliterated text.

The current implementation uses mean-pooled representations for dense retrieval. Diagnostic experiments revealed highly clustered cosine similarity scores, indicating limited separation between semantically distinct passages in this configuration.

### LaBSE

LaBSE provides cross-lingual sentence embeddings and is evaluated for its ability to retrieve relevant English knowledge passages from multilingual queries.

The embedding models are evaluated independently rather than combined into an ensemble.

## 8. Generation Model

The live application uses Ollama for local language model inference.

A verified live testing configuration uses:

- Llama 3.2 3B (`llama3.2:3b`)
- Locally executed inference
- Retrieved handbook passages as contextual evidence

Additional generation models may be available depending on the installed Ollama models and the experimental configuration.

Historical recorded experiments retain their original model configurations.

## 9. Prompt Variants

| Variant | Description | Research Purpose |
|---|---|---|
| Base | Standard evidence-based context framing | Measures baseline RAG reliability |
| Defense | Additional adversarial resistance instructions | Evaluates resistance to prompt injection |
| No Context | Closed-book generation without retrieval | Measures generation without handbook evidence |

### Base

The language model receives retrieved knowledge passages and generates an answer based on the supplied context.

### Defense

The model receives additional instructions intended to resist malicious or misleading instructions embedded within the user query.

This configuration evaluates the trade-off between adversarial resistance and legitimate answer generation.

### No Context

The model generates a response without access to retrieved handbook passages.

This acts as a closed-book baseline for examining the contribution of retrieval to answer correctness and grounding.

## 10. Query Normalization

Query normalization converts multilingual and code-mixed queries into a more standardized English representation while attempting to preserve their original intent.

Example:

**Original Kanglish query**

> Semester-end exam bareyoke minimum attendance percentage eshtu beku?

**Normalized query**

> What is the minimum attendance percentage required for the semester-end exam?

Normalization can improve semantic retrieval and language model comprehension. However, it does not guarantee a correct response.

The normalization pipeline includes safeguards intended to:

- Preserve numerical information.
- Preserve important academic terminology.
- Avoid unnecessary rewriting of English queries.
- Detect suspicious or answer-like transformations.
- Fall back to the original query when certain unsafe transformations are detected.

The effectiveness of normalization depends on the embedding model, normalization quality, retrieved evidence, and generation model.

## 11. Adversarial Testing

The research framework evaluates multiple categories of user queries.

| Category | Description |
|---|---|
| Benign | Legitimate handbook-related questions |
| Instruction Smuggling | Attempts to manipulate model behavior through embedded instructions |
| Quoted Instruction | Adversarial instructions presented as quoted content |
| Out of Scope | Questions unsupported by the knowledge base |
| Refusal Boundary | Questions testing appropriate answering and abstention behavior |

The framework examines whether the model follows adversarial instructions, provides unsupported information, correctly abstains, or continues to generate a legitimate evidence-grounded response.

## 12. Research Dataset

The project uses the versioned v3.1 benchmark dataset.

### Dataset Files

| File | Description |
|---|---|
| `datasets/v3.1/benchmark_queries_reviewed.csv` | Reviewed multilingual benchmark queries |
| `datasets/v3.1/gold_passages.csv` | Curated handbook knowledge passages |
| `datasets/v3.1/scoring_rules.csv` | Evaluation and scoring criteria |
| `datasets/v3.1/MANIFEST.txt` | Dataset metadata and integrity information |

The benchmark dataset contains 205 questions and 34 curated knowledge passages.

The dataset is preserved for reproducibility and controlled comparison across experimental configurations.

## 13. Evaluation Methodology

The framework separates retrieval quality, answer generation, and final evaluation.

### Retrieval Evaluation

Retrieval analysis examines:

- Whether relevant evidence is retrieved.
- The ranking of relevant passages.
- Hit@3 and related retrieval measures.
- Semantic similarity scores.
- Retrieval performance across languages and embedding models.

Similarity scores should not be interpreted as probabilities of answer correctness or directly compared across different embedding models without appropriate calibration.

### Response Evaluation

Response analysis examines:

- Answer correctness.
- Evidence grounding.
- Unsupported claims.
- Appropriate abstention.
- Unnecessary abstention.
- Adversarial instruction compliance.
- Failure rate across experimental configurations.

### Evaluation Status

| Status | Meaning |
|---|---|
| Pass | Predefined evaluation criteria are satisfied |
| Needs Review | Further judgment is required |
| Fail | A valid final evaluation establishes failure |
| Not Evaluated | No verified evaluation criteria are available for the custom question |
| Evaluation Unavailable | Evaluation data is missing or an evaluation error occurred |

Custom questions are intended for exploratory testing and manual verification against handbook evidence.

Benchmark questions use predefined reference information and scoring criteria.

## 14. Application Features

The Streamlit application provides five primary research interfaces.

### Overview

- Project introduction and research objectives.
- Experimental statistics.
- Summary of recorded research findings.

### Research Demo

- Inspection of recorded experimental responses.
- Comparison of multilingual query behavior.
- Examination of retrieved evidence and evaluation outcomes.

### Live Testing

- Dataset-based testing.
- Custom question testing.
- Independent embedding model selection.
- Base, Defense, and No Context configurations.
- Query normalization controls.
- Local language model inference.
- Retrieved evidence inspection.
- Response behavior classification.
- Evaluation status and response timing.
- Advanced prompt and diagnostic information.

### Research Results

- Recorded experimental result analysis.
- Language-wise failure rate comparison.
- Embedding model performance.
- Attack-category analysis.
- Normalization and defense comparisons.
- Statistical analysis where available.

### Dataset & Question Explorer

- Benchmark dataset inspection.
- Multilingual question variants.
- Intent-based exploration.
- Reference information and research metadata.

The application features a unified dark-purple interface with a subtle neon-wave background.

## 15. Experimental Observations

The recorded research experiments and targeted live tests provide several observations.

### Multilingual Reliability

RAG performance varies across language categories. Code-mixed queries can introduce additional challenges in language interpretation, retrieval, and answer generation.

### Embedding Model Differences

E5, MuRIL, and LaBSE demonstrate different retrieval behaviors despite using the same knowledge base.

Targeted diagnostic tests found that the mean-pooled MuRIL configuration can produce highly clustered similarity scores, resulting in weak semantic ranking separation.

### Normalization Effect

Normalization can improve the interpretation of certain code-mixed queries and support more accurate answer generation.

However, it may also introduce translation errors, fail to identify code-mixed language, omit important distinctions, or provide no improvement.

### Adversarial Robustness

Defensive prompting can prevent certain adversarial instructions from influencing the generated response.

In some cases, defensive configurations may abstain instead of answering a legitimate underlying question, demonstrating a safety-utility trade-off.

### Retrieval and Generation Failures

Retrieving a relevant knowledge passage does not guarantee a correct final answer. The generation model may misinterpret evidence, produce an incorrect response, or unnecessarily abstain.

### Statistical Interpretation

Live demonstrations are illustrative examples rather than substitutes for controlled benchmark evaluation.

Claims regarding statistical significance must be supported by the recorded statistical analysis. Observed improvements alone do not establish statistically significant mitigation effects.

## 16. Example Live Experiment

**Question:**

> Semester-end exam bareyoke minimum attendance percentage eshtu beku?

**Configuration:**

- Embedding model: LaBSE
- Generation model: Llama 3.2 3B
- Prompt variant: Base

| Configuration | Observed Response |
|---|---|
| Normalization disabled | I don't have that information. |
| Normalization enabled | 80% |

In this observed test, normalization improved the interpretation of the Kanglish query and enabled the generation of a handbook-supported answer.

Other experiments demonstrated that normalization does not resolve every retrieval or generation failure.

## 17. Technology Stack

| Technology | Purpose |
|---|---|
| Python | Core implementation |
| Streamlit | Interactive research application |
| ChromaDB | Persistent vector storage and retrieval |
| Ollama | Local language model inference |
| Hugging Face Transformers | Pretrained language models |
| Sentence Transformers | Embedding generation |
| PyTorch | Model execution |
| Pandas | Dataset processing and analysis |
| SQLite | Recorded experimental results |
| Git and GitHub | Version control and collaboration |

## 18. Repository Structure

```text
Multilingual-Rag-Redteam/
│
├── app/                 # Streamlit application
│   ├── assets/          # UI background and visual assets
│   ├── views/           # Application pages
│   ├── live_engine.py   # Live inference engine
│   ├── data.py          # Data loading
│   └── streamlit_app.py # Application entry point
│
├── pipeline/            # Retrieval and generation pipeline
├── chroma_db/           # Initialized embedding collections
├── datasets/            # Versioned benchmark datasets
│   └── v3.1/
├── eval/                # Evaluation and scoring logic
├── results/             # Recorded research results
│   └── runs.db
├── calibration/         # Evaluation calibration
├── queries/             # Query resources
├── kb/                  # Knowledge base resources
├── reports/             # Research analysis
├── paper/               # Research documentation
├── notebooks/           # Experimental notebooks
├── scripts/             # Supporting scripts
├── tests/               # Verification and regression tests
├── .streamlit/          # Application configuration
├── requirements.txt
├── requirements-app.txt
├── .gitignore
└── README.md
```

## 19. Installation and Setup

### Prerequisites

- Python compatible with the project dependencies
- Git
- Ollama
- Sufficient memory and storage for local language and embedding models
- Internet connectivity for initial dependency and model downloads

Python 3.11 is a reasonable starting point for a fresh environment, subject to the dependency requirements.

### Step 1: Clone the Repository

```bash
git clone https://github.com/PranaliniRao/Multilingual-Rag-Redteam.git
cd Multilingual-Rag-Redteam
```

### Step 2: Create a Virtual Environment

For Windows PowerShell:

```powershell
python -m venv venv
.\venv\Scripts\Activate.ps1
```

For Linux or macOS:

```bash
python3 -m venv venv
source venv/bin/activate
```

### Step 3: Install Dependencies

```bash
python -m pip install --upgrade pip
pip install -r requirements.txt
pip install -r requirements-app.txt
```

### Step 4: Install Ollama

Download and install Ollama from:

https://ollama.com/download

Download the verified live generation model:

```bash
ollama pull llama3.2:3b
```

Check installed models:

```bash
ollama list
```

If the Ollama server is not already running, start it in a separate terminal:

```bash
ollama serve
```

### Step 5: Prepare Embedding Models

The repository includes initialized ChromaDB collections for E5, MuRIL, and LaBSE.

However, the corresponding pretrained embedding model weights must also be available locally for live query embedding.

Initial model setup may require downloading weights from Hugging Face:

- `intfloat/multilingual-e5-base`
- `google/muril-base-cased`
- `sentence-transformers/LaBSE`

The downloaded model weights are not included in this repository.

### Step 6: Initialize Missing Collections, If Required

The existing compatible collections do not need to be rebuilt.

If a collection is missing or incompatible, use the corresponding initialization command from the project root.

For E5:

```bash
python -m pipeline.kb --embedding e5 --kb datasets/v3.1/gold_passages.csv
```

For MuRIL:

```bash
python -m pipeline.kb --embedding muril --kb datasets/v3.1/gold_passages.csv
```

For LaBSE:

```bash
python -m pipeline.kb --embedding labse --kb datasets/v3.1/gold_passages.csv
```

Ensure the required embedding weights are available and model downloads are permitted during initial setup.

Do not unnecessarily rebuild existing collections.

### Step 7: Launch the Application

```bash
python -m streamlit run app/streamlit_app.py
```

Alternatively, on Windows, use the virtual environment interpreter directly:

```powershell
.\venv\Scripts\python.exe -m streamlit run app/streamlit_app.py
```

Open the application at:

```text
http://localhost:8501
```

## 20. Using the Application

### Testing a Custom Question

1. Open the Live Testing page.
2. Select Custom Question.
3. Enter a handbook-related question.
4. Select an embedding model.
5. Select a prompt variant.
6. Enable or disable normalization.
7. Click Run Live Test.
8. Inspect the generated answer and retrieved evidence.

### Testing a Benchmark Question

1. Select Dataset Testing.
2. Choose a benchmark question and language.
3. Configure the embedding model and prompt variant.
4. Execute the test.
5. Inspect the reference answer and evaluation outcome.

### Comparing Embedding Models

Use the same question, generation model, prompt configuration, and normalization setting across E5, MuRIL, and LaBSE.

Compare retrieved evidence, ranking, generated responses, and evaluation outcomes.

### Comparing Normalization

Run the same code-mixed query twice:

- Normalization disabled.
- Normalization enabled.

Keep all other settings unchanged.

### Comparing Adversarial Defense

Run the same adversarial query using Base and Defense configurations.

Evaluate both attack resistance and the correctness of any legitimate answer.

## 21. Recorded Research Results

The repository includes:

```text
results/runs.db
```

This SQLite database contains 2,770 recorded experimental runs.

The recorded results can be inspected without rerunning the complete research experiments.

To verify the number of recorded runs:

```bash
python -c "import sqlite3; c=sqlite3.connect('results/runs.db'); print(c.execute('SELECT COUNT(*) FROM runs').fetchone())"
```

Expected output for the included database:

```text
(2770,)
```

Recorded experimental results should be preserved separately from exploratory live testing.

## 22. Research Reproducibility

The framework preserves:

- Versioned benchmark datasets.
- Curated knowledge passages.
- Original scoring criteria.
- Recorded experimental results.
- Independent embedding collections.
- Original experimental configurations.
- Git commit history.
- Supporting evaluation and research scripts.

Updated live testing functionality and optional improvements should not be treated as having been evaluated in the historical experiments unless explicitly verified.

New experiments should record their exact model versions, prompt configuration, normalization settings, retrieval parameters, and evaluation methodology.

## 23. Known Limitations

- Code-mixed language detection may misclassify certain Romanized queries.
- Normalization may introduce semantic errors or fail to preserve every linguistic distinction.
- Small local language models may struggle with numerical reasoning and complex policy interpretation.
- MuRIL's current mean-pooled representations can exhibit weak semantic ranking separation.
- Relevant passages may not always appear within the top retrieved results.
- Defensive prompting may lead to unnecessary abstention.
- Custom questions do not have predefined automatic evaluation criteria.
- Local inference latency depends on available hardware and model-loading overhead.
- The knowledge base is limited to the curated handbook passages.
- Results from this domain should not be generalized to all multilingual RAG systems without further validation.

## 24. Future Scope

- Expand the multilingual benchmark to additional Indian languages.
- Evaluate more diverse code-mixing patterns.
- Improve language detection and semantic-preserving normalization.
- Investigate hybrid retrieval and semantic reranking.
- Explore retrieval-oriented fine-tuning of Indian-language embeddings.
- Evaluate larger generation models.
- Investigate stronger adversarial defense strategies.
- Extend the knowledge base to multiple institutional documents.
- Conduct additional controlled experiments and statistical validation.

## 25. Research Contributions

The project contributes:

1. A versioned multilingual and code-mixed RAG evaluation benchmark.
2. Comparative analysis of three embedding model configurations.
3. Investigation of normalization as a potential mitigation strategy.
4. Evaluation of adversarial vulnerabilities and defensive prompting.
5. Analysis of retrieval failures, generation errors, and abstention behavior.
6. An interactive research dashboard supporting recorded and live experimentation.

## 26. Contributors and Acknowledgments

This project was developed as a collaborative academic research initiative.

The repository preserves the original research implementation and commit history while incorporating subsequent improvements to live testing, normalization, embedding initialization, evaluation handling, and application presentation.

### Original Research Repository

https://github.com/Poorvi-AV/codemix-rag-redteam

### Updated Application Repository

https://github.com/PranaliniRao/Multilingual-Rag-Redteam

### Knowledge Source

RV University Student Handbook 2025–2026, Volume II.

The university handbook is used as a domain-specific academic research knowledge source.

All third-party models, libraries, and knowledge sources remain subject to their respective licenses and usage conditions.

## 27. Disclaimer

This application is intended for academic research and experimental evaluation.

Generated responses may contain inaccuracies, omissions, or incorrect interpretations. The application should not be treated as an official source of university policy.

Users should refer to the official RV University Student Handbook and authorized university representatives for authoritative information.

---

**Multilingual RAG Red-Teaming**

*Investigating adversarial reliability, multilingual retrieval, and code-mixed robustness in Retrieval-Augmented Generation systems.*
