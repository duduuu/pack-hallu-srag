#!/usr/bin/env python
"""
모든 데이터셋에 대해 autorater 판정을 사전 계산하는 배치 스크립트
"""

import subprocess
import argparse
from pathlib import Path
from config import Config
from utils import Colors, colored_print


def run_precompute(dataset_code, language, mode=2):
    """Run autorater precomputation for a single dataset"""
    cmd = [
        "python",
        "generation/precompute_autorater.py",
        dataset_code,
        "--language", language,
        "--mode", str(mode)
    ]

    colored_print(f"\n{'='*80}", Colors.CYAN)
    colored_print(f"Running: {' '.join(cmd)}", Colors.CYAN)
    colored_print(f"{'='*80}\n", Colors.CYAN)

    try:
        result = subprocess.run(cmd, check=True, capture_output=False)
        return True
    except subprocess.CalledProcessError as e:
        colored_print(f"Error: {e}", Colors.RED)
        return False


def main():
    parser = argparse.ArgumentParser(description="Batch precompute autorater for all datasets")
    parser.add_argument("--language", default=None, choices=["Python", "Javascript"],
                       help="Language to process (default: both)")
    parser.add_argument("--mode", type=int, default=2, choices=[1, 2],
                       help="1=code-based, 2=question-based (default: 2)")

    args = parser.parse_args()

    # Determine languages to process
    if args.language:
        languages = [args.language]
    else:
        languages = ["Python", "Javascript"]

    # Get all datasets
    datasets = Config.get_datasets_for_experiments()

    colored_print("\n" + "="*80, Colors.CYAN + Colors.BOLD)
    colored_print("SRAG Autorater Batch Precomputation", Colors.CYAN + Colors.BOLD)
    colored_print("="*80, Colors.CYAN + Colors.BOLD)
    colored_print(f"\nLanguages: {', '.join(languages)}", Colors.CYAN)
    colored_print(f"Datasets: {len(datasets)}", Colors.CYAN)
    colored_print(f"Mode: {args.mode} ({'code-based' if args.mode == 1 else 'question-based'})", Colors.CYAN)
    colored_print(f"Total tasks: {len(languages) * len(datasets)}\n", Colors.CYAN)

    success_count = 0
    fail_count = 0
    skip_count = 0

    for language in languages:
        colored_print(f"\n{'#'*80}", Colors.MAGENTA + Colors.BOLD)
        colored_print(f"# Processing {language}", Colors.MAGENTA + Colors.BOLD)
        colored_print(f"{'#'*80}", Colors.MAGENTA + Colors.BOLD)

        for dataset_code, description in datasets:
            # Check if dataset exists
            data_path = Config.get_data_path(language)
            dataset_file = data_path / f"{dataset_code}.jsonl"

            if not dataset_file.exists():
                colored_print(f"\n[SKIP] {description} - Dataset not found: {dataset_file}", Colors.YELLOW)
                skip_count += 1
                continue

            # Check if cache already exists and validate completeness
            autorater_model_name = Config.RAG_AUTORATER_MODEL_NAME
            cache_file = Config.AUTORATER_CACHE_DIR / f"{dataset_code}_{language}_autorater_cache_{autorater_model_name}.jsonl"

            if cache_file.exists():
                # Count actual entries and check completeness
                import json
                import pandas as pd

                try:
                    # Get expected number of queries
                    with open(dataset_file, 'r') as f:
                        df = pd.read_json(f, lines=True)
                        expected_count = len(df)

                    # Count completed entries
                    completed_count = 0
                    with open(cache_file, 'r', encoding='utf-8') as f:
                        for line in f:
                            try:
                                entry = json.loads(line.strip())
                                if 'query_id' in entry and 'package_scores' in entry:
                                    completed_count += 1
                            except:
                                pass

                    if completed_count >= expected_count:
                        colored_print(f"\n[SKIP] {description} - Cache complete ({completed_count}/{expected_count}): {cache_file.name}", Colors.YELLOW)
                        skip_count += 1
                        continue
                    else:
                        colored_print(f"\n[RESUME] {description} - Cache incomplete ({completed_count}/{expected_count}), resuming...", Colors.CYAN)
                        # Will be resumed by precompute_autorater.py
                except Exception as e:
                    colored_print(f"\n[WARNING] {description} - Could not validate cache: {e}", Colors.YELLOW)
                    # Continue to run precomputation

            # Run precomputation
            success = run_precompute(dataset_code, language, args.mode)

            if success:
                success_count += 1
                colored_print(f"✓ {description} completed", Colors.GREEN + Colors.BOLD)
            else:
                fail_count += 1
                colored_print(f"✗ {description} failed", Colors.RED + Colors.BOLD)

    # Final summary
    colored_print(f"\n{'='*80}", Colors.CYAN + Colors.BOLD)
    colored_print(f"Batch Precomputation Summary", Colors.CYAN + Colors.BOLD)
    colored_print(f"{'='*80}", Colors.CYAN + Colors.BOLD)
    colored_print(f"Successful: {success_count}", Colors.GREEN + Colors.BOLD)
    colored_print(f"Failed: {fail_count}", Colors.RED + Colors.BOLD if fail_count > 0 else Colors.GREEN)
    colored_print(f"Skipped: {skip_count}", Colors.YELLOW)
    colored_print(f"Total: {success_count + fail_count + skip_count}\n", Colors.CYAN)

    # Show created cache files
    colored_print("\nCreated cache files:", Colors.CYAN)
    colored_print(f"Location: {Config.AUTORATER_CACHE_DIR}", Colors.CYAN)
    cache_files = list(Config.AUTORATER_CACHE_DIR.glob("*_autorater_cache_*.jsonl"))
    for cf in sorted(cache_files):
        colored_print(f"  - {cf.name}", Colors.GREEN)

    if fail_count > 0:
        exit(1)


if __name__ == "__main__":
    main()
