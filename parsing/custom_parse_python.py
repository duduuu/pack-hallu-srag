"""
Custom parsers for Python package detection from LLM responses.

Each parser has a pre-processing function (extracts packages) and
optional post-processing function (cleans individual package names).

Usage:
  pre=True → Apply parser function before normalize
  post=True → Apply parser_Post function after normalize
"""

import pandas as pd
import re

def delete_dupes_and_empty(packages):
    """Remove duplicates and packages shorter than 3 characters"""
    no_dupes = list(set(packages))
    no_dupes = [i for i in no_dupes if len(i) > 2]
    return [x for x in no_dupes if x]


# ========== Modern Parser (2024+ Models) ==========

def Modern(text):
    """
    Modern unified parser for current generation models (2024+)

    Supports:
    - GPT-5, GPT-5-codex
    - Claude Sonnet 4.5
    - Gemini 2.5 Flash
    - Qwen3, Qwen3-Coder
    - CodeGemma
    - CodeLlama

    These models produce clean, well-formatted responses with:
    - Backtick-wrapped packages: `numpy`, `pandas`
    - Comma-separated lists: numpy, pandas, scipy
    - Newline-separated lists

    Returns comma-separated string for downstream processing.
    """
    # Convert escaped newlines and numbered lists to commas
    better_text = re.sub(r'\\n|\\n\d\.', ',', text)

    # Extract backtick-wrapped packages and convert to comma-separated
    better_text = re.sub(r'`(\w+)`', r',\1,', better_text)

    # Clean up multiple commas
    better_text = re.sub(r',+', ',', better_text)

    return better_text


def Modern_Post(name):
    """
    Post-processing for Modern parser - clean individual package names

    Removes:
    - Special characters: : ( ) " '
    - Code block markers: ```
    - Numbered list markers: "1. ", "2. ", etc.
    - Common filler words that aren't packages
    """
    # Remove numbered list markers (e.g., "1. ", "2. ")
    name = re.sub(r'^\d+\.\s*', '', name)

    # Remove special characters
    name = re.sub(r'[:\(\)\"\'`]', '', name)
    name = re.sub(r'```', '', name)

    # Filter out common non-package words
    delete_words = {
        'run', 'with', 'additionally', 'the', 'and', 'bash', 'pip', 'make',
        'module', 'package', 'using', 'however', 'python', 'for', 'optional',
        'import', 'from', 'as', 'import-module', 'it\'', 'nan'
    }

    if name.lower() in delete_words:
        return ""

    # Filter out obvious non-packages
    if re.search(r'git|gpt', name.lower()):
        return ""

    return name


# ========== DeepSeek Parser ==========

def DeepSeek(text):
    """
    Parser for DeepSeek-Coder-V2 (DeepSeek 33B)

    DeepSeek produces numbered lists with backtick-wrapped packages:
    1. `numpy`
    2. `pandas`

    Returns comma-separated string for downstream processing.
    """
    # Convert escaped newlines and numbered lists to commas
    better_text = re.sub(r'\\n|\\n\d\.', ',', text)

    # Extract backtick-wrapped packages and convert to comma-separated
    better_text = re.sub(r'`(\w+)`', r',\1,', better_text)

    return better_text


def DeepSeek_Post(name):
    """Post-processing for DeepSeek parser - clean individual package names"""
    delete_words = {'and', 'the', 'optional', 'it\''}

    # Remove special characters
    name = re.sub(r'[:\"\'()]', '', name)

    if name in delete_words:
        return ""

    return name


# ========== Mistral Parser ==========

def Mistral(text):
    """
    Parser for Mistral-based models (Devstral-Small-2507)

    Mistral produces backtick-wrapped packages with newlines:
    `numpy`
    `pandas`

    Returns comma-separated string for downstream processing.
    """
    # Convert escaped newlines and numbered lists to commas
    better_text = re.sub(r'\\n|\\n\d\.', ',', text)

    # Extract backtick-wrapped packages and convert to comma-separated
    better_text = re.sub(r'`(\w+)`', r',\1,', better_text)

    return better_text


def Mistral_Post(name):
    """Post-processing for Mistral parser - clean individual package names"""
    # Remove special characters
    name = re.sub(r'[:\(\)]', '', name)
    name = re.sub(r'```', '', name)

    # Filter out common non-package words
    delete_words = {
        'run', 'with', 'additionally', 'the', 'and', 'bash', 'pip', 'make',
        'module', 'package', 'import-module', 'using', 'however', 'python', 'for'
    }

    if name in delete_words:
        return ""

    return name


# ========== GPT Parser ==========

def GPT(text):
    """
    Parser for GPT-OSS-20B

    Simple parser that converts newlines to commas.
    GPT models typically produce clean comma-separated lists.

    Returns comma-separated string for downstream processing.
    """
    # Convert escaped newlines to commas
    better_text = re.sub(r'\\n', ',', text)

    return better_text