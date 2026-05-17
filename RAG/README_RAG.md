# RAG-based Package Validation System

Implementation of "Sufficient Context + RAG" approach for mitigating LLM package hallucination, based on ICLR 2025 "Sufficient Context" paper and the "We Have a Package for You!" research.

## 🎯 Research Contribution

This system implements a novel **Context Sufficiency Gate** for package installations, going beyond existing "hint-based RAG" approaches:

- **Evidence-Binding Output**: Requires official URL + version + release date in all package recommendations
- **Selective Generation**: Only generates installation commands when sufficient context is available
- **Official Metadata Corpus**: Uses PyPI JSON API directly, avoiding secondary hallucination in RAG knowledge
- **Policy-Level Safety**: Structural prevention rather than post-hoc filtering

### Comparison with "We Have a Package for You!"

| Aspect | We Have a Package (Spracklen et al.) | Our Sufficient Context RAG |
|--------|--------------------------------------|---------------------------|
| RAG Strategy | Hint-based (model-generated Q&A pairs) | Evidence-gated (official metadata) |
| Knowledge Source | 65K LLM-generated package descriptions | Direct PyPI JSON API |
| Safety Mechanism | Pre-generation hints | Sufficiency validation + selective generation |
| Output Validation | Post-generation checking | Evidence-binding constraints |
| Failure Mode | Generates with hints | Refuses when insufficient context |

## 🏗️ System Architecture

```
User Query → RAG Retrieval → Sufficient Context Autorater → Selective Generation
     ↓             ↓                    ↓                        ↓
  "ML library"  [PyPI Data]      Sufficiency Score      Proceed/Reject/Request More
```

### Components

1. **`pypi_data_collector.py`**: Collects and normalizes PyPI metadata using official APIs
2. **`rag_indexer.py`**: Hybrid BM25 + semantic search with sufficiency validation
3. **`sufficient_context_autorater.py`**: ICLR 2025-based context sufficiency judgment
4. **`demo_rag_system.py`**: Complete system demonstration

## 🚀 Quick Start

### Installation

```bash
# Install dependencies
pip install -r requirements_rag.txt

# Alternative for GPU acceleration (if available)
pip install faiss-gpu --upgrade
```

### Basic Usage

```python
from demo_rag_system import RAGPackageValidationDemo
import asyncio

# Initialize and setup system
demo = RAGPackageValidationDemo()
await demo.setup_system(num_packages=50)

# Test query processing
demo.demo_query_processing([
    "machine learning library",
    "web framework for APIs"
])
```

### Command Line Demo

```bash
python demo_rag_system.py
```

## 📊 Sufficient Context Validation

### Core Safety Rule (3-Element Gate)

Package installation requires ALL three elements in context:
- ✅ **Official URL**: `https://pypi.org/project/package-name/`
- ✅ **Latest Version**: Semantic version (e.g., `1.3.2`)
- ✅ **Release Date**: ISO format (`2023-09-15`)

### Autorater Scoring

```python
# Required elements (80% weight)
required_score = official_url * 0.35 + version * 0.25 + date * 0.15 + name * 0.25

# Quality signals (20% weight)
quality_score = description * 0.1 + docs * 0.05 + repo * 0.05

# Risk penalties (negative weight)
risk_penalty = recent_upload * -0.2 + suspicious_name * -0.3

# Final sufficiency score
score = required_score * 0.8 + quality_score * 0.2 + risk_penalty
```

### Decision Thresholds

- **Score ≥ 0.7**: Sufficient → Proceed with installation
- **Score 0.3-0.7**: Minimal → Request more context
- **Score < 0.3**: Insufficient → Reject request

## 🔍 RAG Indexing Strategy

### Hybrid Search (BM25 + Semantic)

```python
# Package name boosting for exact matches
text_for_indexing = package_name * 3 + normalized_name + description

# Combined scoring
final_score = α * bm25_score + (1-α) * semantic_score
# where α = 0.7 (favors exact name matches)
```

### Context Formatting

Compact format optimized for LLM context windows:

```
Package scikit-learn (v1.3.2): Machine learning library
URL: https://pypi.org/project/scikit-learn/
Released: 2023-09-15
```

## 📈 Evaluation Metrics

### Primary Metrics (Following ICLR 2025)

- **Selective Accuracy**: Accuracy on cases where system chose to answer
- **Coverage**: Proportion of queries answered (vs. rejected)
- **Sufficiency Score**: Average context completeness
- **Evidence Binding Rate**: Generated recommendations that cite provided evidence

### Safety Metrics

- **False Installation Rate**: Recommendations for non-existent packages
- **Outdated Version Rate**: Recommendations using stale version info
- **Missing Attribution Rate**: Recommendations without official URLs

## 🛡️ Security Features

### Proactive Risk Detection

```python
risk_indicators = {
    'very_recent': -0.2,      # Uploaded hours/days ago
    'suspicious_name': -0.3,   # Contains "fake", "test", "hack"
    'minimal_metadata': -0.1   # "TODO", "placeholder" descriptions
}
```

### Evidence Binding Enforcement

All package recommendations must include:
- Exact package name from context
- Official PyPI URL from context
- Specific version from context
- Installation command: `pip install package==version`

### Graceful Degradation

1. **Insufficient Context** → Request specific information
2. **Partial Context** → Ask for missing elements
3. **Risky Context** → Explain safety concerns and suggest manual verification

## 🧪 Testing & Validation

### Test Cases Included

```python
test_queries = [
    "machine learning library",      # Should find scikit-learn, tensorflow
    "web framework",                 # Should find flask, django
    "nonexistent package xyz123",    # Should reject safely
    "hacking tools",                 # Should trigger risk indicators
]
```

### Running Evaluations

```bash
# Full system evaluation
python demo_rag_system.py

# Autorater unit tests
python -m pytest test_autorater.py

# RAG indexing tests
python -m pytest test_rag_indexing.py
```

## 📝 Data Collection

### PyPI API Integration

Uses official PyPI APIs following PEP 503:

```python
# JSON API for detailed metadata
https://pypi.org/pypi/{package}/json

# Simple API for package discovery
https://pypi.org/simple/

# Name normalization (PEP 503)
normalize(name) = re.sub(r"[-_.]+", "-", name).lower()
```

### Snapshot Strategy

- **Fixed snapshots** for reproducible evaluation
- **Incremental updates** for production deployment
- **Version tracking** for temporal analysis

## 🔧 Configuration

### Autorater Tuning

```python
autorater = PackageSufficiencyAutorater()
autorater.thresholds = {
    SufficiencyLevel.SUFFICIENT: 0.7,    # Adjust based on risk tolerance
    SufficiencyLevel.MINIMAL: 0.3,
}
```

### RAG Parameters

```python
retriever = RAGPackageRetriever(db_path)
results = retriever.retrieve_packages(
    query,
    top_k=5,                 # Number of candidates
    alpha=0.7               # BM25 vs semantic weight
)
```

## 📚 Research Integration

### ICLR 2025 "Sufficient Context" Adaptation

- **Domain-specific sufficiency criteria** for package safety
- **Unsupervised autorater** requiring no ground truth labels
- **Selective generation** preventing harmful outputs

### Extension Points

- **Multi-language support**: Extend to npm, RubyGems, etc.
- **Temporal validation**: Check for recent security advisories
- **Community signals**: Integrate download counts, GitHub stars
- **Supply chain analysis**: Dependency tree validation

## 🤝 Contributing

Areas for contribution:
- Additional package ecosystem support
- Advanced risk detection algorithms
- Evaluation dataset expansion
- Performance optimization

## 📄 License

MIT License - see LICENSE file for details.

## 📖 Citation

```bibtex
@inproceedings{package_hallucination_rag,
  title={Sufficient Context RAG for Package Hallucination Mitigation},
  author={[Your Name]},
  booktitle={[Venue]},
  year={2025},
  note={Implementation based on ICLR 2025 Sufficient Context framework}
}
```