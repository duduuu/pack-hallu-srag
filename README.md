# Package Hallucination in LLM-Generated Code

Reference implementation for measuring and mitigating **package hallucination**
— LLMs recommending or importing software packages that do not exist on the
public registry (PyPI / npm).

> This repository accompanies the paper *"[PAPER TITLE]"* ([authors], [venue/year]).
> See [Citation](#citation). It contains the core experiment pipeline; one-off
> analysis scripts and raw experiment outputs are not included.

## Overview

The pipeline runs in four stages:

1. **Code generation** — an LLM generates code for each prompt.
2. **Package recommendation** — the LLM is asked which packages the code needs.
3. **Detection** — recommended package names are checked against a registry
   snapshot; names not found are flagged as hallucinations.
4. **Aggregation** — per-model / per-dataset hallucination rates are computed.

Four package-recommendation strategies are compared:

| Method | Entry point | Description |
|--------|-------------|-------------|
| **Baseline**    | `run_test.py`        | Direct package recommendation |
| **RAG**         | `run_model_RAG.py`   | Retrieval-augmented recommendation |
| **Self-Refine** | `run_model_SD.py`    | Self-refinement of recommendations |
| **SRAG**        | `run_model_SRAG.py`  | Sufficient-context RAG with an autorater |

## Repository structure

```
config.py                  Centralized configuration (paths, model params, datasets)
utils.py                    Logging / console helpers
aggregate_results.py        Merges code, prompts, and detection results
RAG_setup.py                Vector database setup CLI

generation/                 Code & package-name generation
  generate_code.py
  generate_package_names.py        (baseline)
  generate_packages_rag.py         (RAG)
  generate_packages_self_refine.py (Self-Refine)
  generate_packages_srag.py        (SRAG)
  precompute_autorater.py          (SRAG autorater cache)
  models/                          Unified LLM interface (Claude, GPT, Gemini, GGUF)

detection/package_detection.py     Registry-based hallucination detection
parsing/                           Import extraction for Python / JavaScript

run_test.py                 Run one model (baseline)
run_model_{RAG,SD,SRAG}.py  Run one model with a mitigation method
run_multiple_models*.py     Batch runners over a list of models
precompute_all_autorater.py Batch autorater precomputation for SRAG

RAG/                        Scripts to build the retrieval vector database
Data/                       Evaluation datasets (see Data/README.md)
```

## Installation

```bash
python -m venv venv && source venv/bin/activate
pip install -r requirements.txt
```

Optional extras (only if you use those model types):

```bash
pip install google-genai        # Google Gemini models
pip install llama-cpp-python     # local GGUF models
```

Set up API keys:

```bash
cp .env.example .env
# edit .env and fill in the keys for the providers you use
```

## Data setup

The evaluation prompt sets (`SO_BASE`, `SO_ADV`, `VUL_PACK`) are included under
`Data/`. Hallucination detection additionally requires full registry snapshots
(`pypi_package_names.csv`, `npm_package_names.csv`) which are **not** bundled
because of their size — see [`Data/README.md`](Data/README.md) for how to
obtain them.

## Usage

Models are referenced by short name (`claude_sonnet_4.5`, `gpt5`,
`gemini_2.5_pro`, ...) — see `Config.API_MODEL_MAPPING` in `config.py` — or by a
local `.gguf` filename placed in `Models/`.

```bash
# Baseline
python run_test.py claude_sonnet_4.5 --language Python

# RAG
python run_model_RAG.py claude_sonnet_4.5 --language Python

# Self-Refine
python run_model_SD.py claude_sonnet_4.5 --language Python

# SRAG (mode 1: filtering + sufficiency, 2: filtering only, 3: no filtering)
python run_model_SRAG.py claude_sonnet_4.5 --language Python --srag-mode 2
```

Batch runners (`run_multiple_models*.py`) iterate over a model list defined at
the top of each file.

### SRAG prerequisites

SRAG additionally requires:

1. A retrieval vector database — build it with the scripts in `RAG/`
   (see [`RAG/README_RAG.md`](RAG/README_RAG.md)).
2. For modes 1 and 2, a precomputed autorater cache:
   ```bash
   python precompute_all_autorater.py --language Python
   ```

## Outputs

Results are written under `Tests/{model}_{language}/` (and
`Tests_SRAG/{model}_{language}/` for SRAG), with logs under `LOGS/`. These
directories are git-ignored.

## Configuration

All paths, model parameters, dataset definitions, and model-name mappings live
in `config.py`. Adjust them there rather than editing individual scripts.

## Citation

```bibtex
@inproceedings{[CITATION KEY],
  title     = {[PAPER TITLE]},
  author    = {[AUTHORS]},
  booktitle = {[VENUE]},
  year      = {[YEAR]}
}
```

## License

Released under the MIT License — see [LICENSE](LICENSE).
