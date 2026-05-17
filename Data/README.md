# Datasets

Evaluation prompt sets and supporting reference files for the package
hallucination experiments.

## Included files

### Evaluation prompt sets (`.jsonl`, one `{"prompt": ...}` per line)

| File | Description |
|------|-------------|
| `SO_BASE.jsonl`  | Stack Overflow-style base prompts |
| `SO_ADV.jsonl`   | Adversarial prompt variants |
| `VUL_PACK.jsonl` | Prompts targeting vulnerable-package scenarios |

Provided for both `Python/` and `Javascript/`.

### Reference files used by detection

| File | Used for |
|------|----------|
| `Python/python_stdlib.csv`        | Standard-library modules (not counted as hallucinations) |
| `Javascript/core_modules.csv`     | Node.js core modules |
| `*/false_positive_packages.csv`   | Known false positives excluded from hallucination counts |
| `Python/top-pypi-packages.csv`    | Top PyPI packages (subset reference) |
| `Javascript/options.csv`          | JavaScript parsing options |
| `Javascript/unpopular_npm_packages_sample100.txt` | Sample of unpopular npm packages |

## Files NOT included (obtain separately)

These are full package-registry snapshots, excluded from the repository
because of their size. **Hallucination detection requires them.**

| File | Place at | Source |
|------|----------|--------|
| `pypi_package_names.csv` | `Data/Python/`      | PyPI simple index — https://pypi.org/simple/ |
| `npm_package_names.csv`  | `Data/Javascript/`  | npm registry — https://replicate.npmjs.com/ |

Each file is a single-column CSV (no header) of all known package names on
that registry. `detection/package_detection.py` loads them to decide whether
a recommended package actually exists.

The RAG vector database also expects package metadata; see
[`../RAG/README_RAG.md`](../RAG/README_RAG.md) for the collection scripts.
