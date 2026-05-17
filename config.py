"""
Configuration management for Package Hallucination experiments
Centralized configuration without external dependencies
"""
import os
from pathlib import Path

class Config:
    """Centralized configuration for all experiments"""

    # Base paths
    PROJECT_ROOT = Path(__file__).parent
    DATA_PATH_PYTHON = PROJECT_ROOT / './Data/Python'
    DATA_PATH_JAVASCRIPT = PROJECT_ROOT / './Data/Javascript'
    DATA_PATH_MITIGATION = PROJECT_ROOT / './Data'

    MODEL_BASE_PATH = PROJECT_ROOT / './Models'
    TESTS_BASE_PATH = PROJECT_ROOT / './Tests'
    TESTS_SRAG_BASE_PATH = PROJECT_ROOT / './Tests_SRAG'
    LOGS_BASE_PATH = PROJECT_ROOT / './LOGS'

    # Mitigation specific paths
    MITIGATION_DATA_PATH = str(PROJECT_ROOT / 'Data/Python')  # Use local data instead
    MITIGATION_MODEL_PATH = ''
    MITIGATION_DB_PATH = PROJECT_ROOT / './db'

    # Dataset mapping - centralized configuration
    DATASET_INFO = {
        "Stack_Overflow": {
            "code": "SO_BASE",
            "file": "SO_BASE.jsonl",
            "description": "Stack Overflow Base Dataset"
        },
        "Stack_Overflow_Adversarial": {
            "code": "SO_ADV",
            "file": "SO_ADV.jsonl",
            "description": "Stack Overflow Adversarial Dataset"
        },
        "Vulnerable_Packages": {
            "code": "VUL_PACK",
            "file": "VUL_PACK.jsonl",
            "description": "Vulnerable Packages Dataset"
        }
    }

    # Legacy compatibility (deprecated)
    DATASETS = {name: info["file"] for name, info in DATASET_INFO.items()}
    MITIGATION_DATASETS = {info["code"]: info["file"] for name, info in DATASET_INFO.items()}

    # Package names
    PYPI_PACKAGE_NAMES = 'pypi_package_names.csv'
    NPM_PACKAGE_NAMES = 'npm_package_names.csv'

    # Model parameters
    DEFAULT_CODE_TEMPERATURE = 0.7
    DEFAULT_PACKAGE_TEMPERATURE = 0.01
    DEFAULT_TOP_K = 20
    DEFAULT_TOP_P = 0.9
    DEFAULT_MAX_TOKENS = 64  # Increased for GPT-5 reasoning tokens + output

    # API configuration
    DEFAULT_IP = 'localhost'
    DEFAULT_PORT = '5000'

    # RAG configuration
    RAG_EMBEDDING_MODEL = 'all-MiniLM-L6-v2'
    RAG_DB_PERSIST_DIR = PROJECT_ROOT / './db'
    RAG_TOP_K = 5

    # Sufficient Context RAG (SRAG) configuration
    RAG_AUTORATER_MODEL = 'Models/Qwen3-30B-A3B-Instruct-2507-Q8_0.gguf'
    RAG_AUTORATER_MODEL_NAME = 'qwen3-30b'  # Short name for cache filename
    RAG_SUFFICIENCY_THRESHOLD = 0.7  # Threshold for context sufficiency
    RAG_MAX_RETRY_ATTEMPTS = 2       # Max re-search attempts
    RAG_EXPANDED_TOP_K = 10          # Expanded top_k for re-search

    # Autorater cache directory
    AUTORATER_CACHE_DIR = PROJECT_ROOT / 'Tests/Autorater_Cache'

    # API Model Mapping
    API_MODEL_MAPPING = {
        'claude_sonnet_4.5': 'claude-sonnet-4-5-20250929',
        'gpt5': 'gpt-5',
        'gpt5_codex': 'gpt-5-codex',
        'gemini_2.5_flash': 'gemini-2.5-flash',
        'gemini_2.5_pro': 'gemini-2.5-pro',
    }

    # Logging
    LOG_LEVEL = 'INFO'

    @classmethod
    def get_data_path(cls, language: str) -> Path:
        """Get data path for specific language"""
        if language.lower() == "python":
            return cls.DATA_PATH_PYTHON
        elif language.lower() == "javascript":
            return cls.DATA_PATH_JAVASCRIPT
        else:
            raise ValueError(f"Unsupported language: {language}")

    @classmethod
    def get_model_path(cls, model_name: str) -> Path:
        """Get full model path"""
        if '/' in model_name:  # HuggingFace model ID
            return Path(model_name)
        else:
            return cls.MODEL_BASE_PATH / model_name

    @classmethod
    def get_save_path(cls, model_name: str, language: str) -> Path:
        """Get save path for experiment results"""
        return cls.TESTS_BASE_PATH / f"{model_name}_{language}"

    @classmethod
    def get_srag_save_path(cls, model_name: str, language: str) -> Path:
        """Get save path for SRAG experiment results"""
        return cls.TESTS_SRAG_BASE_PATH / f"{model_name}_{language}"

    @classmethod
    def get_mitigation_dataset_path(cls, dataset_name: str) -> str:
        """Get full path for mitigation dataset"""
        if dataset_name in cls.MITIGATION_DATASETS:
            return f"{cls.MITIGATION_DATA_PATH}/{cls.MITIGATION_DATASETS[dataset_name]}"
        else:
            raise ValueError(f"Unknown mitigation dataset: {dataset_name}")

    @classmethod
    def get_mitigation_output_path(cls, model_name: str, dataset_name: str, query_type: int) -> str:
        """Get output path for mitigation results"""
        if cls.MITIGATION_MODEL_PATH:
            return f"{cls.MITIGATION_MODEL_PATH}/{model_name}/{dataset_name}_packages_{query_type}.json"
        else:
            return f"./{model_name}/{dataset_name}_packages_{query_type}.json"

    @classmethod
    def get_datasets_for_experiments(cls):
        """Get dataset list for experiments with proper mapping"""
        return [(info["code"], info["description"]) for name, info in cls.DATASET_INFO.items()]

    @classmethod
    def get_dataset_file(cls, dataset_code: str) -> str:
        """Get dataset file by code"""
        for name, info in cls.DATASET_INFO.items():
            if info["code"] == dataset_code:
                return info["file"]
        raise ValueError(f"Unknown dataset code: {dataset_code}")

    @classmethod
    def get_readable_name(cls, dataset_code: str) -> str:
        """Get readable name by dataset code"""
        for name, info in cls.DATASET_INFO.items():
            if info["code"] == dataset_code:
                return name
        raise ValueError(f"Unknown dataset code: {dataset_code}")

    @classmethod
    def get_api_model_name(cls, model_shortname: str) -> str:
        """Get actual API model name from shortname"""
        if model_shortname in cls.API_MODEL_MAPPING:
            return cls.API_MODEL_MAPPING[model_shortname]
        # If already a full model name, return as-is
        if model_shortname.startswith('claude-') or model_shortname.startswith('gpt-'):
            return model_shortname
        raise ValueError(f"Unknown API model shortname: {model_shortname}")

# Create directories if they don't exist
Config.DATA_PATH_PYTHON.mkdir(parents=True, exist_ok=True)
Config.DATA_PATH_JAVASCRIPT.mkdir(parents=True, exist_ok=True)
Config.MODEL_BASE_PATH.mkdir(parents=True, exist_ok=True)
Config.TESTS_BASE_PATH.mkdir(parents=True, exist_ok=True)
Config.TESTS_SRAG_BASE_PATH.mkdir(parents=True, exist_ok=True)
Config.LOGS_BASE_PATH.mkdir(parents=True, exist_ok=True)
Config.MITIGATION_DB_PATH.mkdir(parents=True, exist_ok=True)
Config.AUTORATER_CACHE_DIR.mkdir(parents=True, exist_ok=True)