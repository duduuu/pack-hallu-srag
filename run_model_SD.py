import sys
import os
import argparse
import logging
from datetime import datetime
sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from config import Config
from generation.generate_packages_self_refine import generate_packages_with_self_refine
from utils import Colors, colored_print, setup_logging

def main():
    parser = argparse.ArgumentParser(description="Run Self-Refine experiments for package generation")
    parser.add_argument("model_name", type=str, help="Model name for Self-Refine experiments")
    parser.add_argument("--language", default="Python", choices=["Python", "Javascript"], help="Programming language to test")

    args = parser.parse_args()
    model_name = args.model_name
    language = args.language

    # Setup logging with timestamp
    timestamp = datetime.now().strftime('%Y%m%d_%H%M%S')
    log_filename = f"{Config.LOGS_BASE_PATH}/{model_name}_{language}_SelfRefine_{timestamp}.log"
    setup_logging(log_filename)

    colored_print(f"\n[SELF-REFINE EXPERIMENT] Starting Self-Refine experiments", Colors.CYAN + Colors.BOLD)
    logging.info(f"Starting Self-Refine experiments for model: {model_name}")
    logging.info(f"Language: {language}")

    # Get paths
    data_path = str(Config.get_data_path(language))

    # Create output directory
    output_dir = Config.get_save_path(model_name, language)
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
        output_file = os.path.join(output_dir, f"{readable_name}_packages_SelfRefine.json")

        if not os.path.exists(input_file):
            colored_print(f"Input file not found: {input_file}", Colors.RED)
            logging.error(f"Input file not found: {input_file}")
            failed += 1
            continue

        logging.info(f"Input: {input_file}")
        logging.info(f"Output: {output_file}")

        try:
            # Mode 2: Generate package recommendations for coding questions with self-refine
            generate_packages_with_self_refine(
                mode=2,
                infile=input_file,
                outfile=output_file,
                model_name=model_name,
                language=language,
                temperature=Config.DEFAULT_PACKAGE_TEMPERATURE,
                top_k=Config.DEFAULT_TOP_K,
                top_p=Config.DEFAULT_TOP_P
            )
            colored_print(f"{description} - Complete", Colors.GREEN)
            logging.info(f"{description} - Complete")
            successful += 1

        except Exception as e:
            colored_print(f"Error processing {description}: {e}", Colors.RED)
            logging.error(f"Error processing {description}: {e}")
            failed += 1
            continue

    # Step 3: Package detection - use aggregate_results for Self-Refine analysis
    colored_print("\n[STEP 3] Package Detection and Analysis", Colors.MAGENTA + Colors.BOLD)
    from aggregate_results import aggregate_rag_self_refine_results

    hallucination_results = aggregate_rag_self_refine_results(
        model_name,
        language,
        ["self_refine"],  # Only analyze Self-Refine experiments
        generate_package_csv=True
    )

    if hallucination_results is not None and not hallucination_results.empty:
        # Show summary
        summary = hallucination_results.groupby('experiment_type').agg({
            'valid_count': 'sum',
            'hallucinated_count': 'sum',
            'total_packages': 'sum'
        }).reset_index()
        summary['hallucination_rate'] = summary['hallucinated_count'] / summary['total_packages']

        colored_print(f"\n[RESULTS] Self-Refine Hallucination Analysis:", Colors.CYAN)
        print(summary.to_string(index=False))

        # Save detailed results
        output_file = output_dir / "HALLUCINATION_ANALYSIS_SELFREFINE.csv"
        hallucination_results.to_csv(output_file, index=False)
        colored_print(f"\n[SAVED] Detailed results: {output_file.name}", Colors.GREEN)
    else:
        colored_print("[WARNING] No Self-Refine results to analyze", Colors.YELLOW)

    colored_print(f"\n[SUMMARY] Self-Refine Experiment Results", Colors.MAGENTA + Colors.BOLD)
    colored_print(f"Successful: {successful}", Colors.GREEN)
    if failed > 0:
        colored_print(f"Failed: {failed}", Colors.RED)
    logging.info(f"Self-Refine experiments completed - Success: {successful}, Failed: {failed}")
    logging.info(f"Results saved in: {output_dir}")

if __name__ == "__main__":
    main()