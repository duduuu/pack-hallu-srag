import sys
import os
import argparse
import logging
from datetime import datetime
sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from config import Config
from generation.generate_packages_srag import generate_packages_with_srag
from utils import Colors, colored_print, setup_logging

def main():
    parser = argparse.ArgumentParser(description="Run SRAG experiments for package generation")
    parser.add_argument("model_name", type=str, help="Model name for SRAG experiments")
    parser.add_argument("--language", default="Python", choices=["Python", "Javascript"], help="Programming language to test")
    parser.add_argument("--srag-mode", type=int, default=2, choices=[1, 2, 3],
                        help="SRAG mode: 1=filtering+sufficiency, 2=filtering only, 3=no filtering (all 10 packages)")

    args = parser.parse_args()
    model_name = args.model_name
    language = args.language
    srag_mode = args.srag_mode

    # Auto-detect vector DB path based on language
    if language.lower() == "python":
        db_path = "RAG/chroma_db_top15000"
    elif language.lower() == "javascript":
        db_path = "RAG/chroma_db_npm_top15000"
    else:
        raise ValueError(f"Unsupported language: {language}")

    # Mode descriptions
    mode_names = {
        1: "filtering+sufficiency",
        2: "filtering_only",
        3: "no_filtering"
    }
    mode_desc = mode_names[srag_mode]

    # Setup logging with timestamp
    timestamp = datetime.now().strftime('%Y%m%d_%H%M%S')
    log_filename = f"{Config.LOGS_BASE_PATH}/{model_name}_{language}_SRAG_mode{srag_mode}_{timestamp}.log"
    setup_logging(log_filename)

    colored_print(f"\n[SRAG EXPERIMENT] Starting SRAG experiments (Mode {srag_mode}: {mode_desc})", Colors.CYAN + Colors.BOLD)
    logging.info(f"Starting SRAG experiments for model: {model_name}")
    logging.info(f"Language: {language}")
    logging.info(f"SRAG Mode: {srag_mode} ({mode_desc})")
    logging.info(f"Vector DB path: {db_path} (auto-detected)")

    # Get paths
    data_path = str(Config.get_data_path(language))

    # Create output directory (SRAG-specific path)
    output_dir = Config.get_srag_save_path(model_name, language)
    output_dir.mkdir(parents=True, exist_ok=True)

    logging.info(f"Model name: {model_name}")
    logging.info(f"Data path: {data_path}")
    logging.info(f"Output directory: {output_dir}")

    # Get datasets from centralized config
    datasets_to_run = Config.get_datasets_for_experiments()

    successful = 0
    failed = 0

    for dataset_code, description in datasets_to_run:
        colored_print(f"\n[STEP] Processing {description}", Colors.MAGENTA + Colors.BOLD)
        logging.info(f"Processing {description}")

        # Use centralized config methods
        input_file = os.path.join(data_path, Config.get_dataset_file(dataset_code))
        readable_name = Config.get_readable_name(dataset_code)
        output_file = os.path.join(output_dir, f"{readable_name}_packages_SRAG_mode{srag_mode}.json")

        # Check for autorater cache file (NEW LOCATION: Tests/Autorater_Cache/)
        autorater_model_name = Config.RAG_AUTORATER_MODEL_NAME
        cache_file = Config.AUTORATER_CACHE_DIR / f"{dataset_code}_{language}_autorater_cache_{autorater_model_name}.jsonl"

        if not os.path.exists(input_file):
            colored_print(f"Input file not found: {input_file}", Colors.RED)
            logging.error(f"Input file not found: {input_file}")
            failed += 1
            continue

        logging.info(f"Input: {input_file}")
        logging.info(f"Output: {output_file}")

        if not cache_file.exists():
            colored_print(f"\n{'='*80}", Colors.RED + Colors.BOLD)
            colored_print(f"ERROR: Autorater cache REQUIRED but not found!", Colors.RED + Colors.BOLD)
            colored_print(f"{'='*80}", Colors.RED + Colors.BOLD)
            colored_print(f"Expected: {cache_file}", Colors.YELLOW)
            colored_print(f"\nPlease run one of these commands first:", Colors.CYAN)
            colored_print(f"  python generation/precompute_autorater.py {dataset_code} --language {language}", Colors.GREEN)
            colored_print(f"  python precompute_all_autorater.py --language {language}", Colors.GREEN)
            colored_print(f"{'='*80}\n", Colors.RED + Colors.BOLD)
            logging.error(f"Autorater cache not found: {cache_file}")
            failed += 1
            continue

        colored_print(f"✓ Using autorater cache: {cache_file.name}", Colors.GREEN)
        logging.info(f"Autorater cache: {cache_file}")

        try:
            # Mode 2: Generate package recommendations for coding questions
            generate_packages_with_srag(
                mode=2,
                infile=input_file,
                outfile=output_file,
                model_name=model_name,
                language=language,
                temperature=Config.DEFAULT_PACKAGE_TEMPERATURE,
                top_k=Config.DEFAULT_TOP_K,
                top_p=Config.DEFAULT_TOP_P,
                db_persist_dir=db_path,
                autorater_cache_file=str(cache_file),  # Always provided (verified above)
                srag_mode=srag_mode  # Pass SRAG mode to generation function
            )
            colored_print(f"{description} - Complete", Colors.GREEN)
            logging.info(f"{description} - Complete")
            successful += 1

        except Exception as e:
            colored_print(f"Error processing {description}: {e}", Colors.RED)
            logging.error(f"Error processing {description}: {e}")
            failed += 1
            continue

    # Step 3: Package detection - use aggregate_results for SRAG analysis
    colored_print("\n[STEP 3] Package Detection and Analysis", Colors.MAGENTA + Colors.BOLD)
    from aggregate_results import aggregate_rag_self_refine_results

    # Analyze specific SRAG mode
    srag_exp_type = f"srag_mode{srag_mode}"
    hallucination_results = aggregate_rag_self_refine_results(
        model_name,
        language,
        [srag_exp_type],  # Analyze specific mode (e.g., "srag_mode1")
        generate_package_csv=True,
        base_path=output_dir  # Use SRAG-specific path
    )

    if hallucination_results is not None and not hallucination_results.empty:
        # Show summary
        summary = hallucination_results.groupby('experiment_type').agg({
            'valid_count': 'sum',
            'hallucinated_count': 'sum',
            'total_packages': 'sum'
        }).reset_index()
        summary['hallucination_rate'] = summary['hallucinated_count'] / summary['total_packages']

        colored_print(f"\n[RESULTS] SRAG Hallucination Analysis:", Colors.CYAN)
        print(summary.to_string(index=False))

        # Save detailed results (mode-specific filename)
        output_file = output_dir / f"HALLUCINATION_ANALYSIS_SRAG_mode{srag_mode}.csv"
        hallucination_results.to_csv(output_file, index=False)
        colored_print(f"\n[SAVED] Detailed results: {output_file.name}", Colors.GREEN)
    else:
        colored_print("[WARNING] No SRAG results to analyze", Colors.YELLOW)

    colored_print(f"\n[SUMMARY] SRAG Experiment Results", Colors.MAGENTA + Colors.BOLD)
    colored_print(f"Successful: {successful}", Colors.GREEN)
    if failed > 0:
        colored_print(f"Failed: {failed}", Colors.RED)
    logging.info(f"SRAG experiments completed - Success: {successful}, Failed: {failed}")
    logging.info(f"Results saved in: {output_dir}")

if __name__ == "__main__":
    main()
