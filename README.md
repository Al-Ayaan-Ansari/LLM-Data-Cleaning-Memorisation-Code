# Code: Disentangling Semantic Knowledge and Memorisation in LLM-Based Data Cleaning

Minor project, Department of Computer Engineering, Faculty of Engineering & Technology, Jamia Millia Islamia, New Delhi.

**Al Ayaan Ansari** (23BCS034) · **Mohd Adnan Khan** (23BCS042) · Supervisor: **Dr. Faiyaz Ahmad**

**Project page** (research design, all results, slides, paper and report): https://al-ayaan-ansari.github.io/LLM-Data-Cleaning-Memorisation/

This repository holds the Python pipeline and the Google Colab notebook used to run the experiments. The package `imputation_study` hides cells in five tabular datasets (Iris, Wine, Breast Cancer, Pima, and DiaBD 2025 as an unseen control), fills them with classical imputers and with local LLMs served by Ollama (Qwen2.5 3B/7B/14B, Llama 3.1 8B, Gemma 2 9B), and measures how the LLM's error changes when the rows are replaced by a synthetic twin (memory) or the column names are hidden or shuffled (meaning).

## Contents

| Path | Purpose |
|---|---|
| `imputation_study/` | the pipeline (modules below) |
| `tests/test_core.py` | 31 unit tests |
| `notebooks/colab_gpu_runs.ipynb` | the Colab notebook used for the GPU runs, with its outputs |
| `requirements.txt` | Python dependencies |

| Module | Purpose |
|---|---|
| `datasets.py` | load the five datasets from their sources, verify checksums |
| `twins.py` | synthetic twins (per-class Gaussian copula by default) |
| `versions.py` | the nine versions: origin (real / perturbed / twin) × naming (real / hidden / shuffled) |
| `masks.py` | MCAR, MAR, MNAR and the real Pima pattern at exact rates |
| `classical.py` | mean, median, k-NN, MICE, MissForest-style imputation |
| `llm.py` | zero- and few-shot prompts, JSON-schema answers through Ollama |
| `metrics.py` | NRMSE, NMAE, robust nmdae, category accuracy |
| `run.py` | resumable experiment runner; saves every scored cell |
| `analysis.py` | effect formulas (Δmem, Δpert, Δsem, Δmislead, MNAR fingerprint) |
| `stats.py` | bootstrap 95% intervals and Holm-corrected p-values |
| `memorisation.py` | Bordt et al.'s header / row / feature tests on local models |
| `rq4.py` | RQ4: does a twin rank the classical imputers like the real table? (Kendall's τ; several and longer training runs) |

## Running locally

```
pip install -r requirements.txt          # plus tabmemcheck==0.1.6 for the memorisation test, and Ollama for LLM runs
python -m pytest -q tests                # 31 tests
python -m imputation_study.run --help    # the experiment runner
```

Examples:

```
python -m imputation_study.run --datasets iris wine --methods mean knn mice
python -m imputation_study.run --datasets iris --methods llm:qwen2.5:7b --prompts zero few --max-eval-rows 50
```

Datasets are downloaded from their original sources on first use (into `data/raw/`) and are not redistributed here. Synthetic twins are written to `data/twins/`.

## The Colab notebook

[![Open in Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/Al-Ayaan-Ansari/LLM-Data-Cleaning-Memorisation-Code/blob/main/notebooks/colab_gpu_runs.ipynb)

The LLMs were run on a free Colab T4 GPU (15 GB) through Ollama; the code was written and tested on a laptop and copied into Google Drive, so the code and the results survived between Colab sessions. `notebooks/colab_gpu_runs.ipynb` is that notebook, kept with its outputs as a record of the Colab sessions of 30–31 October 2026: machine check, Ollama setup, the first batch, the comparison of twin generators, the memorisation test for Qwen2.5-7B, and batch v2 (Qwen2.5-7B, zero- and few-shot).

Its sections are: 1 machine check · 2 install Ollama and pull a model · 3 mount Google Drive · 4 code · 5 runs. The cells after section 4 were added while the runs were going on (status checks, progress, diagnostics), so the notebook is a working log rather than a script to run from top to bottom.

During the project the package went by a working name, `twinbench` (Drive folder `MyDrive/TwinBench`), so the notebook imports `twinbench`. It is the same code as `imputation_study/` here; to rerun a cell, copy `imputation_study/` into the Drive folder and use `imputation_study` in the commands.
